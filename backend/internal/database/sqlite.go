package database

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	_ "modernc.org/sqlite"
)

var backupSeq atomic.Uint64

// OpenSQLite initializes a SQLite database connection with WAL mode, foreign keys,
// synchronous=NORMAL, and busy_timeout=5000 enabled for every pooled connection.
func OpenSQLite(dbPath string) (*sql.DB, error) {
	if dbPath != ":memory:" && !strings.HasPrefix(dbPath, "file:") {
		dir := filepath.Dir(dbPath)
		if err := os.MkdirAll(dir, 0o750); err != nil {
			return nil, fmt.Errorf("create sqlite directory %q: %w", dir, err)
		}
	}

	dsn := dbPath
	if dbPath != ":memory:" && !strings.Contains(dbPath, "?") {
		dsn = dbPath + "?_pragma=busy_timeout(5000)&_pragma=foreign_keys(ON)&_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)"
	}

	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}

	// WAL mode allows concurrent readers alongside a single writer and online
	// VACUUM INTO backups. Keep a small bounded pool so reads/backups do not
	// stall behind writes, while DSN busy_timeout + WithTx retry handle lock contention.
	db.SetMaxOpenConns(4)
	db.SetMaxIdleConns(4)
	db.SetConnMaxLifetime(0)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return nil, fmt.Errorf("ping sqlite: %w", err)
	}

	pragmas := []string{
		"PRAGMA foreign_keys = ON;",
		"PRAGMA journal_mode = WAL;",
		"PRAGMA synchronous = NORMAL;",
		"PRAGMA busy_timeout = 5000;",
	}
	for _, p := range pragmas {
		if _, err := db.ExecContext(ctx, p); err != nil {
			_ = db.Close()
			return nil, fmt.Errorf("apply pragma %q: %w", p, err)
		}
	}

	return db, nil
}

// IsBusyError reports whether err is a transient SQLite lock/busy error.
func IsBusyError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "sqlite_busy") ||
		strings.Contains(msg, "database is locked") ||
		strings.Contains(msg, "database table is locked")
}

// WithTx executes fn inside a database transaction, rolling back on error or panic.
// Transient SQLITE_BUSY / database-is-locked errors are retried with bounded backoff.
func WithTx(ctx context.Context, db *sql.DB, fn func(*sql.Tx) error) error {
	backoffs := []time.Duration{
		10 * time.Millisecond,
		25 * time.Millisecond,
		60 * time.Millisecond,
	}

	var lastErr error
	for attempt := 0; attempt <= len(backoffs); attempt++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}

		err := runSingleTx(ctx, db, fn)
		if err == nil {
			return nil
		}
		lastErr = err

		if !IsBusyError(err) || attempt == len(backoffs) {
			return err
		}

		timer := time.NewTimer(backoffs[attempt])
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}
	return lastErr
}

func runSingleTx(ctx context.Context, db *sql.DB, fn func(*sql.Tx) error) (err error) {
	tx, err := db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin tx: %w", err)
	}

	defer func() {
		if p := recover(); p != nil {
			_ = tx.Rollback()
			panic(p)
		} else if err != nil && !errors.Is(err, sql.ErrTxDone) {
			_ = tx.Rollback()
		}
	}()

	if err = fn(tx); err != nil {
		return err
	}
	if err = tx.Commit(); err != nil {
		return fmt.Errorf("commit tx: %w", err)
	}
	return nil
}

// Backup creates a consistent online snapshot of the SQLite database using VACUUM INTO.
// It writes to a temporary file first, verifies non-empty output, and atomically renames
// to the final backup path so partial/corrupt files are never left behind on failure.
func Backup(ctx context.Context, db *sql.DB, backupDir string) (string, error) {
	if strings.TrimSpace(backupDir) == "" {
		return "", errors.New("backup directory must not be empty")
	}
	if err := os.MkdirAll(backupDir, 0o750); err != nil {
		return "", fmt.Errorf("create backup directory %q: %w", backupDir, err)
	}

	seq := backupSeq.Add(1)
	filename := fmt.Sprintf("code_analysis_%s_%04d.db", time.Now().UTC().Format("20060102_150405.000000000"), seq)
	destPath := filepath.Join(backupDir, filename)
	tmpPath := destPath + ".tmp"

	// Ensure no stale temp file exists and remove temp file if anything fails before rename.
	_ = os.Remove(tmpPath)
	renamed := false
	defer func() {
		if !renamed {
			_ = os.Remove(tmpPath)
		}
	}()

	// VACUUM INTO creates a clean, consistent, standalone snapshot including all committed
	// WAL frames without blocking concurrent readers or requiring manual WAL truncation.
	if _, err := db.ExecContext(ctx, "VACUUM INTO ?", tmpPath); err != nil {
		return "", fmt.Errorf("vacuum into %q: %w", tmpPath, err)
	}

	info, err := os.Stat(tmpPath)
	if err != nil {
		return "", fmt.Errorf("stat backup temp file %q: %w", tmpPath, err)
	}
	if info.Size() == 0 {
		return "", fmt.Errorf("backup temp file %q is empty", tmpPath)
	}

	if err := os.Chmod(tmpPath, 0o600); err != nil {
		// Best-effort on platforms where POSIX modes are partially mapped (e.g., Windows).
		_ = err
	}

	if err := os.Rename(tmpPath, destPath); err != nil {
		return "", fmt.Errorf("finalize backup %q: %w", destPath, err)
	}
	renamed = true

	return destPath, nil
}

// VerifyBackupIntegrity opens a backup file independently in read-only mode and
// runs PRAGMA integrity_check to confirm the snapshot is valid and uncorrupted.
func VerifyBackupIntegrity(ctx context.Context, backupPath string) error {
	dsn := backupPath + "?mode=ro&_pragma=busy_timeout(5000)"
	bdb, err := sql.Open("sqlite", dsn)
	if err != nil {
		return fmt.Errorf("open backup %q: %w", backupPath, err)
	}
	defer bdb.Close()

	var result string
	if err := bdb.QueryRowContext(ctx, "PRAGMA integrity_check;").Scan(&result); err != nil {
		return fmt.Errorf("integrity check %q: %w", backupPath, err)
	}
	if !strings.EqualFold(strings.TrimSpace(result), "ok") {
		return fmt.Errorf("integrity check %q returned %q", backupPath, result)
	}
	return nil
}
