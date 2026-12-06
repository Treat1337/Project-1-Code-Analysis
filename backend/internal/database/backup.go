package database

import (
	"context"
	"database/sql"
	"errors"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const defaultBackupTimeout = 30 * time.Second

// BackupScheduler manages periodic online SQLite WAL backups in a single
// lifecycle-controlled background goroutine.
type BackupScheduler struct {
	db            *sql.DB
	backupDir     string
	interval      time.Duration
	maxKeep       int
	backupTimeout time.Duration
	logger        *log.Logger

	mu      sync.Mutex
	started bool
	stopped bool
	cancel  context.CancelFunc
	wg      sync.WaitGroup
}

// NewBackupScheduler creates a scheduler that runs online SQLite backups every interval.
// If logger is nil, log.Default() is used. If maxKeep <= 0, old backups are retained.
func NewBackupScheduler(
	db *sql.DB,
	backupDir string,
	interval time.Duration,
	maxKeep int,
	logger *log.Logger,
) *BackupScheduler {
	if logger == nil {
		logger = log.Default()
	}
	if interval <= 0 {
		interval = time.Hour
	}
	return &BackupScheduler{
		db:            db,
		backupDir:     backupDir,
		interval:      interval,
		maxKeep:       maxKeep,
		backupTimeout: defaultBackupTimeout,
		logger:        logger,
	}
}

// Start launches the background backup goroutine. Calling Start multiple times
// is safe and will not spawn duplicate goroutines.
func (s *BackupScheduler) Start(parentCtx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.started {
		return errors.New("backup scheduler already started")
	}
	if s.stopped {
		return errors.New("backup scheduler already stopped")
	}
	if s.db == nil {
		return errors.New("backup scheduler requires non-nil db")
	}

	ctx, cancel := context.WithCancel(parentCtx)
	s.cancel = cancel
	s.started = true

	s.wg.Add(1)
	go s.loop(ctx)
	return nil
}

func (s *BackupScheduler) loop(ctx context.Context) {
	defer s.wg.Done()

	ticker := time.NewTicker(s.interval)
	defer ticker.Stop()

	s.logger.Printf("sqlite backup scheduler started: dir=%s interval=%s max_keep=%d", s.backupDir, s.interval, s.maxKeep)

	for {
		select {
		case <-ctx.Done():
			s.logger.Printf("sqlite backup scheduler stopping")
			return
		case <-ticker.C:
			if ctx.Err() != nil {
				return
			}
			s.runOnce()
		}
	}
}

func (s *BackupScheduler) runOnce() {
	started := time.Now()
	s.logger.Printf("sqlite backup started: dir=%s", s.backupDir)

	// Use context.Background() with bounded timeout so an in-flight backup finishes
	// cleanly rather than aborting mid-snapshot on shutdown, while Stop() waits for it.
	ctx, cancel := context.WithTimeout(context.Background(), s.backupTimeout)
	defer cancel()

	path, err := Backup(ctx, s.db, s.backupDir)
	elapsed := time.Since(started)
	if err != nil {
		s.logger.Printf("sqlite backup failed: dir=%s duration_ms=%d err=%v", s.backupDir, elapsed.Milliseconds(), err)
		return
	}

	var sizeBytes int64
	if info, statErr := os.Stat(path); statErr == nil {
		sizeBytes = info.Size()
	}
	s.logger.Printf("sqlite backup succeeded: path=%s size_bytes=%d duration_ms=%d", path, sizeBytes, elapsed.Milliseconds())

	// Prune old backups ONLY after the new backup has succeeded.
	if s.maxKeep > 0 {
		s.pruneOldBackups()
	}
}

func (s *BackupScheduler) pruneOldBackups() {
	entries, err := os.ReadDir(s.backupDir)
	if err != nil {
		s.logger.Printf("sqlite backup retention scan error: dir=%s err=%v", s.backupDir, err)
		return
	}

	type backupFile struct {
		path string
		name string
	}
	backups := make([]backupFile, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasPrefix(name, "code_analysis_") && strings.HasSuffix(name, ".db") {
			backups = append(backups, backupFile{
				path: filepath.Join(s.backupDir, name),
				name: name,
			})
		}
	}

	if len(backups) <= s.maxKeep {
		return
	}

	// Filenames include UTC timestamp YYYYMMDD_HHMMSS.nnnnnnnnn_seq, so lexicographical
	// sort orders oldest -> newest reliably.
	sort.Slice(backups, func(i, j int) bool {
		return backups[i].name < backups[j].name
	})

	toDelete := len(backups) - s.maxKeep
	for i := 0; i < toDelete; i++ {
		if rmErr := os.Remove(backups[i].path); rmErr != nil {
			s.logger.Printf("sqlite backup retention delete error: path=%s err=%v", backups[i].path, rmErr)
		} else {
			s.logger.Printf("sqlite backup retention removed old backup: path=%s", backups[i].path)
		}
	}
}

// Stop signals the scheduler to stop creating new backups and waits up to timeout
// for any in-flight backup to finish before returning.
func (s *BackupScheduler) Stop(timeout time.Duration) error {
	s.mu.Lock()
	if !s.started {
		s.stopped = true
		s.mu.Unlock()
		return nil
	}
	if s.stopped {
		s.mu.Unlock()
		return nil
	}
	s.stopped = true
	cancel := s.cancel
	s.mu.Unlock()

	if cancel != nil {
		cancel()
	}

	done := make(chan struct{})
	go func() {
		s.wg.Wait()
		close(done)
	}()

	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-done:
		return nil
	case <-timer.C:
		return context.DeadlineExceeded
	}
}
