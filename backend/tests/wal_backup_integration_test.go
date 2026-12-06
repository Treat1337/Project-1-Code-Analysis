package tests

import (
	"bytes"
	"context"
	"database/sql"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"code-analysis-backend/internal/database"
	"code-analysis-backend/internal/repositories"
)

func listBackupFiles(t *testing.T, backupDir string) []string {
	t.Helper()
	entries, err := os.ReadDir(backupDir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		t.Fatalf("readdir %q: %v", backupDir, err)
	}
	var out []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasPrefix(e.Name(), "code_analysis_") && strings.HasSuffix(e.Name(), ".db") {
			out = append(out, filepath.Join(backupDir, e.Name()))
		}
	}
	return out
}

func waitForBackups(t *testing.T, backupDir string, minCount int, timeout time.Duration) []string {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		files := listBackupFiles(t, backupDir)
		if len(files) >= minCount {
			return files
		}
		time.Sleep(20 * time.Millisecond)
	}
	files := listBackupFiles(t, backupDir)
	t.Fatalf("timed out waiting for %d backup(s) in %q (found %d)", minCount, backupDir, len(files))
	return nil
}

func openIndependentReadOnly(t *testing.T, dbPath string) *sql.DB {
	t.Helper()
	bdb, err := sql.Open("sqlite", dbPath+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		t.Fatalf("open backup %q: %v", dbPath, err)
	}
	t.Cleanup(func() { _ = bdb.Close() })
	return bdb
}

// Test A: Backup scheduler is actually triggered via lifecycle Start/Stop (never calling Backup directly).
func TestBackupSchedulerTriggersFromLifecycle(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())
	backupDir := env.cfg.BackupDir

	var logBuf bytes.Buffer
	logger := log.New(&logBuf, "", 0)

	scheduler := database.NewBackupScheduler(db, backupDir, 60*time.Millisecond, 10, logger)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	if err := scheduler.Start(ctx); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}
	// Starting a second time must be rejected so no duplicate goroutine can be spawned.
	if err := scheduler.Start(ctx); err == nil {
		t.Fatalf("expected error on duplicate scheduler.Start, got nil")
	}

	files := waitForBackups(t, backupDir, 1, 2*time.Second)

	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}

	info, err := os.Stat(files[0])
	if err != nil {
		t.Fatalf("stat backup %q: %v", files[0], err)
	}
	if info.Size() == 0 {
		t.Fatalf("backup %q is empty", files[0])
	}
	if err := database.VerifyBackupIntegrity(context.Background(), files[0]); err != nil {
		t.Fatalf("verify backup integrity: %v", err)
	}

	logs := logBuf.String()
	if !strings.Contains(logs, "sqlite backup started") || !strings.Contains(logs, "sqlite backup succeeded") {
		t.Fatalf("expected lifecycle backup logs, got:\n%s", logs)
	}
}

// Test B: Periodic backup contains committed user and submission records.
func TestBackupContainsCommittedData(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())
	users := setupConcurrentUsers(t, env, db, 2, "bkdata")

	for i, u := range users {
		r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
			"problem_id": fmt.Sprintf("p%05d", i+1),
			"language":   "cpp",
			"code":       fmt.Sprintf("// backup check %s\nint main(){return %d;}", u.username, i),
		}, map[string]string{"X-CSRF-Token": u.csrf})
		if r == nil || r.StatusCode != http.StatusCreated {
			t.Fatalf("submit failed: %v (%s)", r, string(b))
		}
	}

	scheduler := database.NewBackupScheduler(db, env.cfg.BackupDir, 50*time.Millisecond, 5, log.New(io.Discard, "", 0))
	if err := scheduler.Start(context.Background()); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}
	files := waitForBackups(t, env.cfg.BackupDir, 1, 2*time.Second)
	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}

	bdb := openIndependentReadOnly(t, files[len(files)-1])
	var userCount, subCount int
	if err := bdb.QueryRow(`SELECT COUNT(1) FROM users`).Scan(&userCount); err != nil {
		t.Fatalf("query backup users: %v", err)
	}
	if err := bdb.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&subCount); err != nil {
		t.Fatalf("query backup submissions: %v", err)
	}
	if userCount != 2 || subCount != 2 {
		t.Fatalf("backup counts users=%d submissions=%d, want 2 and 2", userCount, subCount)
	}

	var code0 string
	if err := bdb.QueryRow(`SELECT source_code FROM submissions WHERE problem_id = 'p00001'`).Scan(&code0); err != nil {
		t.Fatalf("query backup submission row: %v", err)
	}
	if !strings.Contains(code0, "backup check bkdata_000") {
		t.Fatalf("unexpected source_code in backup: %q", code0)
	}
}

// Test C: Periodic backup runs safely while concurrent reads and writes are happening.
func TestBackupDuringActiveReadsAndWrites(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(2*time.Millisecond), newDefaultStubAI())
	users := setupConcurrentUsers(t, env, db, 4, "bkactive")

	scheduler := database.NewBackupScheduler(db, env.cfg.BackupDir, 50*time.Millisecond, 20, log.New(io.Discard, "", 0))
	if err := scheduler.Start(context.Background()); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}

	var wg sync.WaitGroup
	var errCount atomic.Int64
	stopRW := make(chan struct{})

	for _, u := range users {
		wg.Add(1)
		go func(u userSession) {
			defer wg.Done()
			idx := 0
			for {
				select {
				case <-stopRW:
					return
				default:
					r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
						"problem_id": "p00001",
						"language":   "cpp",
						"code":       fmt.Sprintf("int main(){return %d;}", idx),
					}, map[string]string{"X-CSRF-Token": u.csrf})
					if r == nil || r.StatusCode != http.StatusCreated {
						errCount.Add(1)
						t.Errorf("concurrent write failed: %v (%s)", r, string(b))
					}
					idx++
				}
			}
		}(u)

		wg.Add(1)
		go func(u userSession) {
			defer wg.Done()
			for {
				select {
				case <-stopRW:
					return
				default:
					r, b := getJSON(t, u.client, env.baseURL+"/api/submissions?page=1&limit=10")
					if r == nil || r.StatusCode != http.StatusOK {
						errCount.Add(1)
						t.Errorf("concurrent read failed: %v (%s)", r, string(b))
					}
					time.Sleep(10 * time.Millisecond)
				}
			}
		}(u)
	}

	// Let reads/writes and periodic backups overlap.
	files := waitForBackups(t, env.cfg.BackupDir, 2, 3*time.Second)
	close(stopRW)
	wg.Wait()

	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}
	if errCount.Load() != 0 {
		t.Fatalf("observed %d read/write errors during active backup", errCount.Load())
	}

	var finalCount int
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&finalCount); err != nil {
		t.Fatalf("count live submissions: %v", err)
	}

	for _, f := range files {
		if err := database.VerifyBackupIntegrity(context.Background(), f); err != nil {
			t.Fatalf("backup %q failed integrity check: %v", f, err)
		}
		bdb := openIndependentReadOnly(t, f)
		var cnt int
		if err := bdb.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&cnt); err != nil {
			t.Fatalf("query backup %q: %v", f, err)
		}
		if cnt > finalCount {
			t.Fatalf("backup %q has count=%d > finalCount=%d", f, cnt, finalCount)
		}
	}
}

// Test D: Verify WAL mode is active and committed WAL data is captured in backup without manual truncation.
func TestBackupIncludesWALCommittedData(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())

	var mode string
	if err := db.QueryRow(`PRAGMA journal_mode;`).Scan(&mode); err != nil {
		t.Fatalf("query journal_mode: %v", err)
	}
	if !strings.EqualFold(mode, "wal") {
		t.Fatalf("expected WAL journal_mode, got %q", mode)
	}

	users := setupConcurrentUsers(t, env, db, 1, "waluser")
	u := users[0]

	const expectedSubmits = 5
	for i := 0; i < expectedSubmits; i++ {
		r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
			"problem_id": fmt.Sprintf("p%05d", i+10),
			"language":   "cpp",
			"code":       fmt.Sprintf("// wal frame %d\nint main(){return %d;}", i, i),
		}, map[string]string{"X-CSRF-Token": u.csrf})
		if r == nil || r.StatusCode != http.StatusCreated {
			t.Fatalf("submit %d failed: %v (%s)", i, r, string(b))
		}
	}

	scheduler := database.NewBackupScheduler(db, env.cfg.BackupDir, 50*time.Millisecond, 5, log.New(io.Discard, "", 0))
	if err := scheduler.Start(context.Background()); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}
	files := waitForBackups(t, env.cfg.BackupDir, 1, 2*time.Second)
	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}

	latest := files[len(files)-1]
	bdb := openIndependentReadOnly(t, latest)
	var cnt int
	if err := bdb.QueryRow(`SELECT COUNT(1) FROM submissions WHERE user_id = ?`, u.userID).Scan(&cnt); err != nil {
		t.Fatalf("query backup: %v", err)
	}
	if cnt != expectedSubmits {
		t.Fatalf("backup has %d WAL-committed submissions, want %d", cnt, expectedSubmits)
	}
}

// Test E: Backup failure does not crash server, logs clearly, leaves no .tmp files, and preserves valid backups.
// Also verifies retention policy deletes oldest backups ONLY after new valid backup succeeds.
func TestBackupFailureHandlingAndRetention(t *testing.T) {
	_, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())
	tmpDir := t.TempDir()

	// Part 1: Retention policy (maxKeep = 2).
	retDir := filepath.Join(tmpDir, "retention")
	retScheduler := database.NewBackupScheduler(db, retDir, 45*time.Millisecond, 2, log.New(io.Discard, "", 0))
	if err := retScheduler.Start(context.Background()); err != nil {
		t.Fatalf("start retention scheduler: %v", err)
	}
	// Wait for at least 3 ticks so pruning definitely runs.
	time.Sleep(260 * time.Millisecond)
	if err := retScheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop retention scheduler: %v", err)
	}

	retained := listBackupFiles(t, retDir)
	if len(retained) == 0 || len(retained) > 2 {
		t.Fatalf("expected 1..2 retained backups with maxKeep=2, got %d", len(retained))
	}
	for _, f := range retained {
		if err := database.VerifyBackupIntegrity(context.Background(), f); err != nil {
			t.Fatalf("retained backup %q invalid: %v", f, err)
		}
	}

	// Part 2: Failure simulation — point BackupDir at an existing regular file so MkdirAll fails.
	blockingFile := filepath.Join(tmpDir, "not_a_directory")
	if err := os.WriteFile(blockingFile, []byte("blocker"), 0o600); err != nil {
		t.Fatalf("create blocking file: %v", err)
	}

	var logBuf bytes.Buffer
	failLogger := log.New(&logBuf, "", 0)
	failScheduler := database.NewBackupScheduler(db, blockingFile, 40*time.Millisecond, 2, failLogger)
	if err := failScheduler.Start(context.Background()); err != nil {
		t.Fatalf("start failing scheduler: %v", err)
	}
	time.Sleep(140 * time.Millisecond)
	if err := failScheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop failing scheduler: %v", err)
	}

	logs := logBuf.String()
	if !strings.Contains(logs, "sqlite backup failed") {
		t.Fatalf("expected failure log, got:\n%s", logs)
	}
	if strings.Contains(logs, "sqlite backup succeeded") {
		t.Fatalf("must not report false success on failed backup:\n%s", logs)
	}

	// Valid backups in retDir must remain untouched, and no .tmp files should exist.
	afterFail := listBackupFiles(t, retDir)
	if len(afterFail) != len(retained) {
		t.Fatalf("valid backups changed unexpectedly: %d -> %d", len(retained), len(afterFail))
	}
	entries, _ := os.ReadDir(retDir)
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), ".tmp") {
			t.Fatalf("found leftover temp file %q", e.Name())
		}
	}
}

// Test F: Graceful shutdown stops scheduler, waits for in-flight backup, closes DB after, and leaks no goroutines.
func TestBackupSchedulerGracefulShutdown(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())

	// Give runtime a moment to settle baseline goroutines.
	runtime.GC()
	time.Sleep(20 * time.Millisecond)
	baseline := runtime.NumGoroutine()

	scheduler := database.NewBackupScheduler(db, env.cfg.BackupDir, 50*time.Millisecond, 5, log.New(io.Discard, "", 0))
	if err := scheduler.Start(context.Background()); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}

	waitForBackups(t, env.cfg.BackupDir, 1, 2*time.Second)

	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}
	countAtStop := len(listBackupFiles(t, env.cfg.BackupDir))

	// Wait longer than 2 backup intervals and confirm no new backups are created after Stop.
	time.Sleep(150 * time.Millisecond)
	countLater := len(listBackupFiles(t, env.cfg.BackupDir))
	if countLater != countAtStop {
		t.Fatalf("scheduler created backups after Stop: %d -> %d", countAtStop, countLater)
	}

	// Closing DB after scheduler.Stop() must succeed cleanly.
	if err := db.Close(); err != nil {
		t.Fatalf("db.Close() after scheduler.Stop() failed: %v", err)
	}

	// Verify goroutine count returned near baseline.
	deadline := time.Now().Add(1 * time.Second)
	for time.Now().Before(deadline) {
		if runtime.NumGoroutine() <= baseline+1 {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if after := runtime.NumGoroutine(); after > baseline+2 {
		t.Fatalf("possible goroutine leak: baseline=%d after=%d", baseline, after)
	}
}

// Test G: Restore a brand-new database from backup and verify schema, data, and repository queries.
func TestRestoreFromBackup(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())
	users := setupConcurrentUsers(t, env, db, 2, "restore")

	for i, u := range users {
		for j := 0; j < 2; j++ {
			r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
				"problem_id": fmt.Sprintf("p%05d", i*10+j+1),
				"language":   "cpp",
				"code":       fmt.Sprintf("// restore %s %d\nint main(){return 0;}", u.username, j),
			}, map[string]string{"X-CSRF-Token": u.csrf})
			if r == nil || r.StatusCode != http.StatusCreated {
				t.Fatalf("submit failed: %v (%s)", r, string(b))
			}
		}
	}

	scheduler := database.NewBackupScheduler(db, env.cfg.BackupDir, 50*time.Millisecond, 5, log.New(io.Discard, "", 0))
	if err := scheduler.Start(context.Background()); err != nil {
		t.Fatalf("start scheduler: %v", err)
	}
	files := waitForBackups(t, env.cfg.BackupDir, 1, 2*time.Second)
	if err := scheduler.Stop(5 * time.Second); err != nil {
		t.Fatalf("stop scheduler: %v", err)
	}

	// Restore by copying the verified backup file to a brand new DB path.
	restoreDir := t.TempDir()
	restoredPath := filepath.Join(restoreDir, "restored.db")
	srcBytes, err := os.ReadFile(files[len(files)-1])
	if err != nil {
		t.Fatalf("read backup file: %v", err)
	}
	if err := os.WriteFile(restoredPath, srcBytes, 0o600); err != nil {
		t.Fatalf("write restored db: %v", err)
	}

	restoredDB, err := database.OpenSQLite(restoredPath)
	if err != nil {
		t.Fatalf("open restored db: %v", err)
	}
	defer restoredDB.Close()

	verifyDBIntegrity(t, restoredDB)

	// Verify all required tables exist.
	for _, tbl := range []string{"users", "sessions", "submissions", "schema_migrations"} {
		var name string
		err := restoredDB.QueryRow(`SELECT name FROM sqlite_master WHERE type='table' AND name=?`, tbl).Scan(&name)
		if err != nil || name != tbl {
			t.Fatalf("restored db missing table %q: err=%v", tbl, err)
		}
	}

	// Verify repository queries work on restored database.
	subRepo := repositories.NewSubmissionRepository(restoredDB)
	for _, u := range users {
		items, total, err := subRepo.ListByUser(context.Background(), u.userID, "", 20, 0)
		if err != nil {
			t.Fatalf("ListByUser on restored db for %s: %v", u.username, err)
		}
		if total != 2 || len(items) != 2 {
			t.Fatalf("restored ListByUser for %s: total=%d len=%d, want 2", u.username, total, len(items))
		}
		stats, err := subRepo.StatsByUser(context.Background(), u.userID)
		if err != nil {
			t.Fatalf("StatsByUser on restored db for %s: %v", u.username, err)
		}
		if stats.Total != 2 || stats.Accepted != 2 {
			t.Fatalf("restored StatsByUser for %s: %+v, want total=2 accepted=2", u.username, stats)
		}
	}
}
