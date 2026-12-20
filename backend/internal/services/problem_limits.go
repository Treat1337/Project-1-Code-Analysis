package services

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

const (
	// DefaultTimeLimitMs is the safe fallback execution timeout when metadata is missing or invalid (2s).
	DefaultTimeLimitMs = 2000
	// DefaultMemoryLimitKB is the safe fallback memory limit when metadata is missing or invalid (256 MiB).
	DefaultMemoryLimitKB = 262144
)

// ProblemLimits describes the resolved execution limits for a single problem.
// Always returned by value so concurrent requests never share mutable state.
type ProblemLimits struct {
	ProblemID       string   `json:"problem_id"`
	TimeLimitMs     int      `json:"time_limit_ms"`
	MemoryLimitKB   int      `json:"memory_limit_kb"`
	TimeLimitUnit   string   `json:"time_limit_unit"`
	MemoryLimitUnit string   `json:"memory_limit_unit"`
	Source          string   `json:"source"` // "metadata" | "partial_fallback" | "fallback"
	MissingFields   []string `json:"missing_fields,omitempty"`
}

type problemLimitEntry struct {
	timeLimitMs   int
	memoryLimitKB int
	hasTime       bool
	hasMemory     bool
}

// ProblemLimitStore caches Project CodeNet problem_list.csv limits in memory.
// It is safe for concurrent reads and reloads.
type ProblemLimitStore struct {
	mu      sync.RWMutex
	csvPath string
	entries map[string]problemLimitEntry
	loaded  bool
	loadErr string
}

// NewProblemLimitStore loads problem_list.csv from csvPath (or configured fallback relative paths).
// Missing CSV or malformed rows never crash startup; safe defaults are used instead.
func NewProblemLimitStore(csvPath string) *ProblemLimitStore {
	resolved := strings.TrimSpace(csvPath)
	if resolved == "" {
		resolved = strings.TrimSpace(os.Getenv("PROBLEM_LIST_CSV"))
	}
	if resolved == "" {
		candidates := []string{
			filepath.Join("Dataset", "Project_CodeNet", "metadata", "problem_list.csv"),
			filepath.Join("..", "Dataset", "Project_CodeNet", "metadata", "problem_list.csv"),
		}
		for _, c := range candidates {
			if info, err := os.Stat(c); err == nil && !info.IsDir() {
				resolved = c
				break
			}
		}
	}
	store := &ProblemLimitStore{
		csvPath: resolved,
		entries: make(map[string]problemLimitEntry),
	}
	if err := store.Reload(); err != nil {
		log.Printf("event=problem_limits_load_warning path=%q err=%q fallback_time_ms=%d fallback_mem_kb=%d",
			resolved, err.Error(), DefaultTimeLimitMs, DefaultMemoryLimitKB)
	}
	return store
}

// Reload parses the configured CSV into a fresh map and swaps it atomically under write lock.
func (s *ProblemLimitStore) Reload() error {
	if s.csvPath == "" {
		s.mu.Lock()
		s.entries = make(map[string]problemLimitEntry)
		s.loaded = false
		s.loadErr = "problem_list.csv path not configured or not found"
		s.mu.Unlock()
		return errors.New(s.loadErr)
	}

	f, err := os.Open(s.csvPath)
	if err != nil {
		s.mu.Lock()
		s.entries = make(map[string]problemLimitEntry)
		s.loaded = false
		s.loadErr = err.Error()
		s.mu.Unlock()
		return fmt.Errorf("open problem_list.csv: %w", err)
	}
	defer f.Close()

	reader := csv.NewReader(f)
	header, err := reader.Read()
	if err != nil {
		s.mu.Lock()
		s.loadErr = err.Error()
		s.mu.Unlock()
		return fmt.Errorf("read problem_list.csv header: %w", err)
	}

	idxID, idxTL, idxML := -1, -1, -1
	for i, col := range header {
		name := strings.ToLower(strings.TrimSpace(strings.TrimPrefix(col, "\ufeff")))
		switch name {
		case "id":
			idxID = i
		case "time_limit":
			idxTL = i
		case "memory_limit":
			idxML = i
		}
	}
	if idxID < 0 || idxTL < 0 || idxML < 0 {
		err := fmt.Errorf("problem_list.csv missing required columns (id, time_limit, memory_limit)")
		s.mu.Lock()
		s.loadErr = err.Error()
		s.mu.Unlock()
		return err
	}

	next := make(map[string]problemLimitEntry, 4096)
	malformed := 0
	duplicates := 0

	for {
		rec, err := reader.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			malformed++
			continue
		}
		if idxID >= len(rec) {
			malformed++
			continue
		}
		pid := strings.TrimSpace(rec[idxID])
		if pid == "" {
			malformed++
			continue
		}
		if _, exists := next[pid]; exists {
			duplicates++
			continue
		}

		var entry problemLimitEntry
		if idxTL < len(rec) {
			raw := strings.TrimSpace(rec[idxTL])
			if val, parseErr := strconv.Atoi(raw); parseErr == nil && val > 0 {
				entry.timeLimitMs = val
				entry.hasTime = true
			} else if raw != "" {
				malformed++
			}
		}
		if idxML < len(rec) {
			raw := strings.TrimSpace(rec[idxML])
			if val, parseErr := strconv.Atoi(raw); parseErr == nil && val > 0 {
				entry.memoryLimitKB = val
				entry.hasMemory = true
			} else if raw != "" {
				malformed++
			}
		}
		next[pid] = entry
	}

	s.mu.Lock()
	s.entries = next
	s.loaded = true
	s.loadErr = ""
	s.mu.Unlock()

	log.Printf("event=problem_limits_loaded path=%q count=%d malformed=%d duplicates=%d",
		s.csvPath, len(next), malformed, duplicates)
	return nil
}

// Count returns the number of cached problem limit records.
func (s *ProblemLimitStore) Count() int {
	if s == nil {
		return 0
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.entries)
}

// Resolve returns an isolated copy of execution limits for problemID.
// Never returns 0 or unbounded limits.
func (s *ProblemLimitStore) Resolve(problemID string) ProblemLimits {
	pid := strings.TrimSpace(problemID)
	out := ProblemLimits{
		ProblemID:       pid,
		TimeLimitMs:     DefaultTimeLimitMs,
		MemoryLimitKB:   DefaultMemoryLimitKB,
		TimeLimitUnit:   "ms",
		MemoryLimitUnit: "KB",
		Source:          "fallback",
	}
	if s == nil || pid == "" {
		out.MissingFields = []string{"time_limit", "memory_limit"}
		return out
	}

	s.mu.RLock()
	entry, ok := s.entries[pid]
	s.mu.RUnlock()
	if !ok {
		out.MissingFields = []string{"problem_not_found"}
		log.Printf("event=problem_limits_fallback problem_id=%q reason=not_found time_ms=%d mem_kb=%d",
			pid, out.TimeLimitMs, out.MemoryLimitKB)
		return out
	}

	var missing []string
	if entry.hasTime && entry.timeLimitMs > 0 {
		out.TimeLimitMs = entry.timeLimitMs
	} else {
		missing = append(missing, "time_limit")
	}
	if entry.hasMemory && entry.memoryLimitKB > 0 {
		out.MemoryLimitKB = entry.memoryLimitKB
	} else {
		missing = append(missing, "memory_limit")
	}

	switch len(missing) {
	case 0:
		out.Source = "metadata"
	case 1:
		out.Source = "partial_fallback"
		out.MissingFields = missing
		log.Printf("event=problem_limits_partial_fallback problem_id=%q missing=%v time_ms=%d mem_kb=%d",
			pid, missing, out.TimeLimitMs, out.MemoryLimitKB)
	default:
		out.Source = "fallback"
		out.MissingFields = missing
		log.Printf("event=problem_limits_fallback problem_id=%q missing=%v time_ms=%d mem_kb=%d",
			pid, missing, out.TimeLimitMs, out.MemoryLimitKB)
	}
	return out
}
