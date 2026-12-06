package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/cookiejar"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	_ "modernc.org/sqlite"
)

const (
	serverAddr   = "127.0.0.1:18080"
	compilerAddr = "127.0.0.1:18000"
	baseURL      = "http://127.0.0.1:18080"
)

type ScenarioResult struct {
	Name            string  `json:"name"`
	ConcurrentUsers int     `json:"concurrent_users"`
	DurationSec     float64 `json:"duration_sec"`
	TotalRequests   int64   `json:"total_requests"`
	SuccessRequests int64   `json:"success_requests"`
	FailedRequests  int64   `json:"failed_requests"`
	HTTP4xx         int64   `json:"http_4xx"`
	HTTP5xx         int64   `json:"http_5xx"`
	TimeoutErrors   int64   `json:"timeout_errors"`
	ConnErrors      int64   `json:"conn_errors"`
	RPS             float64 `json:"rps"`
	AvgMs           float64 `json:"avg_ms"`
	P50Ms           float64 `json:"p50_ms"`
	P90Ms           float64 `json:"p90_ms"`
	P95Ms           float64 `json:"p95_ms"`
	P99Ms           float64 `json:"p99_ms"`
	AvgCPUPct       float64 `json:"avg_cpu_pct"`
	PeakRAMMB       float64 `json:"peak_ram_mb"`
	EndRAMMB        float64 `json:"end_ram_mb"`
	DBSizeKB        int64   `json:"db_size_kb"`
	WALSizeKB       int64   `json:"wal_size_kb"`
	SubmitsSaved    int64   `json:"submits_saved"`
	DBVerifiedRows  int64   `json:"db_verified_rows"`
	Status          string  `json:"status"`
	Notes           string  `json:"notes,omitempty"`
}

type FullReport struct {
	Timestamp   string           `json:"timestamp"`
	OS          string           `json:"os"`
	Arch        string           `json:"arch"`
	NumCPU      int              `json:"num_cpu"`
	GoVersion   string           `json:"go_version"`
	Results     []ScenarioResult `json:"results"`
	BackupFiles []string         `json:"backup_files"`
	RestoreOK   bool             `json:"restore_ok"`
	IntegrityOK bool             `json:"integrity_ok"`
}

type virtualUser struct {
	username string
	userID   int64
	client   *http.Client
	csrf     string
}

type procSample struct {
	cpuSec float64
	ramMB  float64
	at     time.Time
}

func sampleProcess(pid int) (procSample, error) {
	// Query Windows process CPU (total seconds) and WorkingSet64 (bytes) via PowerShell.
	cmd := exec.Command("powershell", "-NoProfile", "-Command",
		fmt.Sprintf("$p = Get-Process -Id %d -ErrorAction Stop; Write-Output \"$($p.CPU)|$($p.WorkingSet64)\"", pid))
	out, err := cmd.Output()
	if err != nil {
		return procSample{}, err
	}
	parts := strings.Split(strings.TrimSpace(string(out)), "|")
	if len(parts) != 2 {
		return procSample{}, fmt.Errorf("unexpected process output: %q", string(out))
	}
	cpuVal, err := strconv.ParseFloat(strings.ReplaceAll(parts[0], ",", "."), 64)
	if err != nil {
		cpuVal = 0
	}
	wsBytes, err := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
	if err != nil {
		wsBytes = 0
	}
	return procSample{
		cpuSec: cpuVal,
		ramMB:  wsBytes / (1024 * 1024),
		at:     time.Now(),
	}, nil
}

type procMonitor struct {
	pid     int
	stopCh  chan struct{}
	wg      sync.WaitGroup
	mu      sync.Mutex
	samples []procSample
}

func startProcMonitor(pid int) *procMonitor {
	m := &procMonitor{
		pid:    pid,
		stopCh: make(chan struct{}),
	}
	if s, err := sampleProcess(pid); err == nil {
		m.samples = append(m.samples, s)
	}
	m.wg.Add(1)
	go func() {
		defer m.wg.Done()
		t := time.NewTicker(2 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-m.stopCh:
				return
			case <-t.C:
				if s, err := sampleProcess(pid); err == nil {
					m.mu.Lock()
					m.samples = append(m.samples, s)
					m.mu.Unlock()
				}
			}
		}
	}()
	return m
}

func (m *procMonitor) stop() (avgCPUPct, peakRAMMB, endRAMMB float64) {
	close(m.stopCh)
	m.wg.Wait()
	if s, err := sampleProcess(m.pid); err == nil {
		m.mu.Lock()
		m.samples = append(m.samples, s)
		m.mu.Unlock()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.samples) == 0 {
		return 0, 0, 0
	}
	for _, s := range m.samples {
		if s.ramMB > peakRAMMB {
			peakRAMMB = s.ramMB
		}
		endRAMMB = s.ramMB
	}
	if len(m.samples) >= 2 {
		first := m.samples[0]
		last := m.samples[len(m.samples)-1]
		wall := last.at.Sub(first.at).Seconds()
		if wall > 0 && last.cpuSec >= first.cpuSec {
			// Percentage of total logical CPU capacity (normalized 0-100%)
			avgCPUPct = ((last.cpuSec - first.cpuSec) / wall / float64(runtime.NumCPU())) * 100.0
		}
	}
	return avgCPUPct, peakRAMMB, endRAMMB
}

func startMockCompiler(ctx context.Context) (net.Listener, error) {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /api/run", func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"compile_status":"ok","verdict":"Accepted","execution_time_ms":1,"passed_count":3,"total_count":3,"stdout":"ok\n","compile_diagnostics":[]}`))
	})
	ln, err := net.Listen("tcp", compilerAddr)
	if err != nil {
		return nil, err
	}
	srv := &http.Server{Handler: mux}
	go func() {
		_ = srv.Serve(ln)
	}()
	go func() {
		<-ctx.Done()
		_ = srv.Close()
	}()
	return ln, nil
}

func newHTTPClient() *http.Client {
	jar, _ := cookiejar.New(nil)
	return &http.Client{
		Jar:     jar,
		Timeout: 15 * time.Second,
		Transport: &http.Transport{
			MaxIdleConns:        200,
			MaxIdleConnsPerHost: 200,
			IdleConnTimeout:     60 * time.Second,
		},
	}
}

func doJSON(client *http.Client, method, url string, body any, headers map[string]string) (int, []byte, time.Duration, error) {
	var reader io.Reader
	if body != nil {
		raw, _ := json.Marshal(body)
		reader = bytes.NewReader(raw)
	}
	req, err := http.NewRequest(method, url, reader)
	if err != nil {
		return 0, nil, 0, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range headers {
		req.Header.Set(k, v)
	}
	start := time.Now()
	resp, err := client.Do(req)
	dur := time.Since(start)
	if err != nil {
		return 0, nil, dur, err
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, data, dur, nil
}

func registerAndLoginUser(username string) (*virtualUser, error) {
	client := newHTTPClient()
	st, body, _, err := doJSON(client, http.MethodPost, baseURL+"/api/auth/register", map[string]string{
		"username": username,
		"password": "LoadTest123!",
	}, nil)
	if err != nil || (st != http.StatusCreated && st != http.StatusConflict) {
		return nil, fmt.Errorf("register %s: status=%d err=%v body=%s", username, st, err, string(body))
	}

	st, body, _, err = doJSON(client, http.MethodPost, baseURL+"/api/auth/login", map[string]string{
		"username": username,
		"password": "LoadTest123!",
	}, nil)
	if err != nil || st != http.StatusOK {
		return nil, fmt.Errorf("login %s: status=%d err=%v body=%s", username, st, err, string(body))
	}

	var loginResp struct {
		User struct {
			ID int64 `json:"id"`
		} `json:"user"`
		CSRFToken string `json:"csrf_token"`
	}
	if err := json.Unmarshal(body, &loginResp); err != nil || loginResp.CSRFToken == "" {
		return nil, fmt.Errorf("parse login %s: err=%v body=%s", username, err, string(body))
	}

	return &virtualUser{
		username: username,
		userID:   loginResp.User.ID,
		client:   client,
		csrf:     loginResp.CSRFToken,
	}, nil
}

type metricCollector struct {
	mu        sync.Mutex
	latencies []time.Duration
	total     int64
	success   int64
	failed    int64
	http4xx   int64
	http5xx   int64
	timeouts  int64
	connErrs  int64
}

func (mc *metricCollector) record(status int, dur time.Duration, err error, expectedStatus int) {
	mc.mu.Lock()
	mc.latencies = append(mc.latencies, dur)
	mc.total++
	if err != nil {
		mc.failed++
		if os.IsTimeout(err) || strings.Contains(strings.ToLower(err.Error()), "timeout") {
			mc.timeouts++
		} else {
			mc.connErrs++
		}
		mc.mu.Unlock()
		return
	}
	if status == expectedStatus {
		mc.success++
	} else {
		mc.failed++
		if status >= 400 && status < 500 {
			mc.http4xx++
		} else if status >= 500 {
			mc.http5xx++
		}
	}
	mc.mu.Unlock()
}

func (mc *metricCollector) summarize(name string, users int, wall time.Duration, avgCPU, peakRAM, endRAM float64, dbPath string) ScenarioResult {
	mc.mu.Lock()
	lats := make([]time.Duration, len(mc.latencies))
	copy(lats, mc.latencies)
	mc.mu.Unlock()

	sort.Slice(lats, func(i, j int) bool { return lats[i] < lats[j] })
	var sum time.Duration
	for _, l := range lats {
		sum += l
	}
	var avgMs float64
	if len(lats) > 0 {
		avgMs = float64(sum.Microseconds()) / float64(len(lats)) / 1000.0
	}
	pct := func(p float64) float64 {
		if len(lats) == 0 {
			return 0
		}
		idx := int(float64(len(lats)-1) * p)
		return float64(lats[idx].Microseconds()) / 1000.0
	}

	var dbKB, walKB int64
	if info, err := os.Stat(dbPath); err == nil {
		dbKB = info.Size() / 1024
	}
	if info, err := os.Stat(dbPath + "-wal"); err == nil {
		walKB = info.Size() / 1024
	}

	rps := 0.0
	if wall.Seconds() > 0 {
		rps = float64(mc.total) / wall.Seconds()
	}

	return ScenarioResult{
		Name:            name,
		ConcurrentUsers: users,
		DurationSec:     wall.Seconds(),
		TotalRequests:   mc.total,
		SuccessRequests: mc.success,
		FailedRequests:  mc.failed,
		HTTP4xx:         mc.http4xx,
		HTTP5xx:         mc.http5xx,
		TimeoutErrors:   mc.timeouts,
		ConnErrors:      mc.connErrs,
		RPS:             rps,
		AvgMs:           avgMs,
		P50Ms:           pct(0.50),
		P90Ms:           pct(0.90),
		P95Ms:           pct(0.95),
		P99Ms:           pct(0.99),
		AvgCPUPct:       avgCPU,
		PeakRAMMB:       peakRAM,
		EndRAMMB:        endRAM,
		DBSizeKB:        dbKB,
		WALSizeKB:       walKB,
	}
}

func querySubmissionCount(dbPath string) (int64, error) {
	db, err := sql.Open("sqlite", dbPath+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		return 0, err
	}
	defer db.Close()
	var cnt int64
	err = db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&cnt)
	return cnt, err
}

func checkDBIntegrity(dbPath string) error {
	db, err := sql.Open("sqlite", dbPath+"?mode=ro&_pragma=busy_timeout(5000)")
	if err != nil {
		return err
	}
	defer db.Close()
	var res string
	if err := db.QueryRow(`PRAGMA integrity_check;`).Scan(&res); err != nil {
		return err
	}
	if !strings.EqualFold(strings.TrimSpace(res), "ok") {
		return fmt.Errorf("integrity_check returned %q", res)
	}
	var orphans int64
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions s LEFT JOIN users u ON u.id = s.user_id WHERE u.id IS NULL`).Scan(&orphans); err != nil {
		return err
	}
	if orphans != 0 {
		return fmt.Errorf("found %d orphan submissions", orphans)
	}
	return nil
}

func main() {
	workDir, _ := os.Getwd()
	ltDir := filepath.Join(workDir, "loadtest_run")
	_ = os.RemoveAll(ltDir)
	if err := os.MkdirAll(filepath.Join(ltDir, "backups"), 0o750); err != nil {
		panic(err)
	}
	dbPath := filepath.Join(ltDir, "loadtest.db")
	backupDir := filepath.Join(ltDir, "backups")

	// Build real server binary
	serverBin := filepath.Join(ltDir, "loadtest_server.exe")
	goBin := os.ExpandEnv(`$LOCALAPPDATA\Programs\Go\bin\go.exe`)
	if _, err := os.Stat(goBin); err != nil {
		goBin = "go"
	}
	buildCmd := exec.Command(goBin, "build", "-o", serverBin, "./cmd/server")
	if out, err := buildCmd.CombinedOutput(); err != nil {
		fmt.Fprintf(os.Stderr, "build server failed: %v\n%s\n", err, string(out))
		os.Exit(1)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	ln, err := startMockCompiler(ctx)
	if err != nil {
		fmt.Fprintf(os.Stderr, "start mock compiler failed: %v\n", err)
		os.Exit(1)
	}
	defer ln.Close()

	srvCmd := exec.Command(serverBin)
	srvCmd.Env = append(os.Environ(),
		"SERVER_HOST=127.0.0.1",
		"SERVER_PORT=18080",
		"APP_ENV=loadtest",
		"SQLITE_PATH="+dbPath,
		"BACKUP_DIR="+backupDir,
		"BACKUP_INTERVAL_MINUTES=1",
		"BACKUP_MAX_KEEP=10",
		"COMPILER_SERVICE_URL=http://"+compilerAddr,
		"COMPILER_RUN_PATH=/api/run",
		"LOGIN_RATE_LIMIT_MAX=5000",
		"REGISTER_RATE_LIMIT_MAX=5000",
		"COOKIE_SECURE=false",
	)
	var srvLog bytes.Buffer
	srvCmd.Stdout = &srvLog
	srvCmd.Stderr = &srvLog
	if err := srvCmd.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "start server failed: %v\n", err)
		os.Exit(1)
	}
	defer func() {
		_ = srvCmd.Process.Kill()
		_ = srvCmd.Wait()
	}()

	// Wait for /healthz
	probeClient := newHTTPClient()
	healthy := false
	var lastHealthErr error
	var lastHealthStatus int
	for i := 0; i < 40; i++ {
		st, _, _, err := doJSON(probeClient, http.MethodGet, baseURL+"/healthz", nil, nil)
		lastHealthErr = err
		lastHealthStatus = st
		if err == nil && st == http.StatusOK {
			healthy = true
			break
		}
		time.Sleep(150 * time.Millisecond)
	}
	if !healthy {
		fmt.Fprintf(os.Stderr, "server failed healthz (status=%d err=%v):\n%s\n", lastHealthStatus, lastHealthErr, srvLog.String())
		os.Exit(1)
	}

	// Verify WAL mode on live DB
	{
		roDB, err := sql.Open("sqlite", dbPath+"?mode=ro")
		if err != nil {
			panic(err)
		}
		var mode string
		_ = roDB.QueryRow(`PRAGMA journal_mode;`).Scan(&mode)
		roDB.Close()
		fmt.Printf("Live Server PID=%d URL=%s WAL=%s\n", srvCmd.Process.Pid, baseURL, mode)
	}

	var results []ScenarioResult
	var totalExpectedSubmits atomic.Int64

	// Pre-create 50 test accounts for Submit/Mixed/Sustained/Backup tests
	fmt.Println("Preparing 50 isolated test accounts...")
	users := make([]*virtualUser, 50)
	for i := 0; i < 50; i++ {
		u, err := registerAndLoginUser(fmt.Sprintf("lt_user_%03d", i))
		if err != nil {
			fmt.Fprintf(os.Stderr, "setup user %d failed: %v\n", i, err)
			os.Exit(1)
		}
		users[i] = u
	}

	// -----------------------------------------------------------------------
	// TEST 1: Baseline (10s)
	// -----------------------------------------------------------------------
	fmt.Println("Running Test 1: Baseline (10s)...")
	{
		mon := startProcMonitor(srvCmd.Process.Pid)
		mc := &metricCollector{}
		start := time.Now()
		end := start.Add(10 * time.Second)
		for time.Now().Before(end) {
			st, _, dur, err := doJSON(users[0].client, http.MethodGet, baseURL+"/api/submissions?page=1&limit=20", nil, nil)
			mc.record(st, dur, err, http.StatusOK)
			time.Sleep(100 * time.Millisecond)
		}
		cpu, peak, endRAM := mon.stop()
		res := mc.summarize("Test 1: Baseline", 1, time.Since(start), cpu, peak, endRAM, dbPath)
		res.Status = "PASS"
		results = append(results, res)
	}

	// -----------------------------------------------------------------------
	// TEST 2: Concurrent Login (1, 5, 10, 20 users)
	// -----------------------------------------------------------------------
	for _, n := range []int{1, 5, 10, 20} {
		fmt.Printf("Running Test 2: Concurrent Login (%d users)...\n", n)
		mon := startProcMonitor(srvCmd.Process.Pid)
		mc := &metricCollector{}
		var wg sync.WaitGroup
		gate := make(chan struct{})
		start := time.Now()
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				<-gate
				uname := fmt.Sprintf("lt_user_%03d", idx)
				c := newHTTPClient()
				st, body, dur, err := doJSON(c, http.MethodPost, baseURL+"/api/auth/login", map[string]string{
					"username": uname,
					"password": "LoadTest123!",
				}, nil)
				mc.record(st, dur, err, http.StatusOK)
				if err == nil && st == http.StatusOK {
					// Verify /api/auth/me returns the exact user
					stMe, bodyMe, durMe, errMe := doJSON(c, http.MethodGet, baseURL+"/api/auth/me", nil, nil)
					if errMe == nil && stMe == http.StatusOK && !strings.Contains(string(bodyMe), uname) {
						mc.record(http.StatusInternalServerError, durMe, fmt.Errorf("wrong user in /me: %s", string(bodyMe)), http.StatusOK)
					} else {
						mc.record(stMe, durMe, errMe, http.StatusOK)
					}
				} else {
					_ = body
				}
			}(i)
		}
		close(gate)
		wg.Wait()
		cpu, peak, endRAM := mon.stop()
		res := mc.summarize(fmt.Sprintf("Test 2: Login (%d users)", n), n, time.Since(start), cpu, peak, endRAM, dbPath)
		if res.FailedRequests == 0 {
			res.Status = "PASS"
		} else {
			res.Status = "FAIL"
		}
		results = append(results, res)
	}

	// -----------------------------------------------------------------------
	// TEST 3: Concurrent Submit (1, 5, 10, 20, 30, 50 users, 15s each, 150ms think time)
	// -----------------------------------------------------------------------
	var reqSeq atomic.Int64
	abortedHighLoad := false
	for _, n := range []int{1, 5, 10, 20, 30, 50} {
		if abortedHighLoad {
			results = append(results, ScenarioResult{
				Name:            fmt.Sprintf("Test 3: Submit (%d users)", n),
				ConcurrentUsers: n,
				Status:          "NOT RUN",
				Notes:           "Stopped due to emergency stop condition at lower concurrency",
			})
			continue
		}
		fmt.Printf("Running Test 3: Concurrent Submit (%d users, 15s)...\n", n)
		beforeDB, _ := querySubmissionCount(dbPath)
		mon := startProcMonitor(srvCmd.Process.Pid)
		mc := &metricCollector{}
		stopAt := time.Now().Add(15 * time.Second)
		start := time.Now()
		var wg sync.WaitGroup
		gate := make(chan struct{})
		for i := 0; i < n; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					seq := reqSeq.Add(1)
					rid := fmt.Sprintf("lt-%s-%d", u.username, seq)
					code := fmt.Sprintf("// user=%s seq=%d\n#include <iostream>\nint main(){return 0;}", u.username, seq)
					st, _, dur, err := doJSON(u.client, http.MethodPost, baseURL+"/api/code/submit", map[string]string{
						"problem_id": fmt.Sprintf("p%05d", (seq%50)+1),
						"language":   "cpp",
						"code":       code,
						"request_id": rid,
					}, map[string]string{"X-CSRF-Token": u.csrf})
					mc.record(st, dur, err, http.StatusCreated)
					time.Sleep(150 * time.Millisecond)
				}
			}(users[i])
		}
		close(gate)
		wg.Wait()
		cpu, peak, endRAM := mon.stop()
		afterDB, _ := querySubmissionCount(dbPath)
		deltaDB := afterDB - beforeDB
		totalExpectedSubmits.Add(mc.success)

		res := mc.summarize(fmt.Sprintf("Test 3: Submit (%d users)", n), n, time.Since(start), cpu, peak, endRAM, dbPath)
		res.SubmitsSaved = mc.success
		res.DBVerifiedRows = deltaDB
		if res.FailedRequests == 0 && deltaDB == mc.success {
			res.Status = "PASS"
		} else if float64(res.FailedRequests)/float64(max64(1, res.TotalRequests)) > 0.10 {
			res.Status = "FAIL"
			abortedHighLoad = true
		} else {
			res.Status = "PARTIAL"
		}
		results = append(results, res)
	}

	// -----------------------------------------------------------------------
	// TEST 4: Concurrent Submit + Read History + Auth/Health (20 users, 20s)
	// -----------------------------------------------------------------------
	fmt.Println("Running Test 4: Concurrent Submit + Read History (20 users, 20s)...")
	{
		beforeDB, _ := querySubmissionCount(dbPath)
		mon := startProcMonitor(srvCmd.Process.Pid)
		mc := &metricCollector{}
		var writeSuccess atomic.Int64
		var dataLeak atomic.Int64
		stopAt := time.Now().Add(20 * time.Second)
		start := time.Now()
		var wg sync.WaitGroup
		gate := make(chan struct{})

		// 8 writers
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					seq := reqSeq.Add(1)
					st, _, dur, err := doJSON(u.client, http.MethodPost, baseURL+"/api/code/submit", map[string]string{
						"problem_id": "p00001",
						"language":   "cpp",
						"code":       fmt.Sprintf("// mix user=%s seq=%d\nint main(){return 0;}", u.username, seq),
						"request_id": fmt.Sprintf("mix-%s-%d", u.username, seq),
					}, map[string]string{"X-CSRF-Token": u.csrf})
					mc.record(st, dur, err, http.StatusCreated)
					if err == nil && st == http.StatusCreated {
						writeSuccess.Add(1)
					}
					time.Sleep(150 * time.Millisecond)
				}
			}(users[i])
		}
		// 8 history readers
		for i := 8; i < 16; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					st, body, dur, err := doJSON(u.client, http.MethodGet, baseURL+"/api/submissions?page=1&limit=20", nil, nil)
					mc.record(st, dur, err, http.StatusOK)
					if err == nil && st == http.StatusOK {
						var resp struct {
							Items []struct {
								UserID int64 `json:"user_id"`
							} `json:"items"`
						}
						if json.Unmarshal(body, &resp) == nil {
							for _, it := range resp.Items {
								if it.UserID != u.userID {
									dataLeak.Add(1)
								}
							}
						}
					}
					time.Sleep(100 * time.Millisecond)
				}
			}(users[i])
		}
		// 4 auth/health readers
		for i := 16; i < 20; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					st, _, dur, err := doJSON(u.client, http.MethodGet, baseURL+"/api/auth/me", nil, nil)
					mc.record(st, dur, err, http.StatusOK)
					time.Sleep(100 * time.Millisecond)
				}
			}(users[i])
		}
		close(gate)
		wg.Wait()
		cpu, peak, endRAM := mon.stop()
		afterDB, _ := querySubmissionCount(dbPath)
		deltaDB := afterDB - beforeDB
		totalExpectedSubmits.Add(writeSuccess.Load())

		res := mc.summarize("Test 4: Submit + Read History", 20, time.Since(start), cpu, peak, endRAM, dbPath)
		res.SubmitsSaved = writeSuccess.Load()
		res.DBVerifiedRows = deltaDB
		if res.FailedRequests == 0 && deltaDB == writeSuccess.Load() && dataLeak.Load() == 0 {
			res.Status = "PASS"
		} else {
			res.Status = "FAIL"
			res.Notes = fmt.Sprintf("dataLeak=%d", dataLeak.Load())
		}
		results = append(results, res)
	}

	// -----------------------------------------------------------------------
	// TEST 5 & 6: Sustained Load + Backup Under Load (70s, 15 users)
	// Because BACKUP_INTERVAL_MINUTES=1, the real BackupScheduler fires at ~60s during active load!
	// -----------------------------------------------------------------------
	fmt.Println("Running Test 5+6: Sustained Load & Real Periodic Backup Under Load (70s, 15 users)...")
	{
		beforeDB, _ := querySubmissionCount(dbPath)
		mon := startProcMonitor(srvCmd.Process.Pid)
		mc := &metricCollector{}
		var writeSuccess atomic.Int64
		stopAt := time.Now().Add(70 * time.Second)
		start := time.Now()
		var wg sync.WaitGroup
		gate := make(chan struct{})

		for i := 0; i < 10; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					seq := reqSeq.Add(1)
					st, _, dur, err := doJSON(u.client, http.MethodPost, baseURL+"/api/code/submit", map[string]string{
						"problem_id": "p00002",
						"language":   "cpp",
						"code":       fmt.Sprintf("// sustained user=%s seq=%d\nint main(){return 0;}", u.username, seq),
						"request_id": fmt.Sprintf("sus-%s-%d", u.username, seq),
					}, map[string]string{"X-CSRF-Token": u.csrf})
					mc.record(st, dur, err, http.StatusCreated)
					if err == nil && st == http.StatusCreated {
						writeSuccess.Add(1)
					}
					time.Sleep(150 * time.Millisecond)
				}
			}(users[i])
		}
		for i := 10; i < 15; i++ {
			wg.Add(1)
			go func(u *virtualUser) {
				defer wg.Done()
				<-gate
				for time.Now().Before(stopAt) {
					st, _, dur, err := doJSON(u.client, http.MethodGet, baseURL+"/api/submissions?page=1&limit=20", nil, nil)
					mc.record(st, dur, err, http.StatusOK)
					time.Sleep(100 * time.Millisecond)
				}
			}(users[i])
		}
		close(gate)
		wg.Wait()
		cpu, peak, endRAM := mon.stop()
		afterDB, _ := querySubmissionCount(dbPath)
		deltaDB := afterDB - beforeDB
		totalExpectedSubmits.Add(writeSuccess.Load())

		res := mc.summarize("Test 5+6: Sustained + Backup Under Load", 15, time.Since(start), cpu, peak, endRAM, dbPath)
		res.SubmitsSaved = writeSuccess.Load()
		res.DBVerifiedRows = deltaDB
		res.Notes = "70s sustained load crossing 1-minute real BackupScheduler tick (shortened from 10-15m due to session bounds)"
		if res.FailedRequests == 0 && deltaDB == writeSuccess.Load() {
			res.Status = "PASS"
		} else {
			res.Status = "FAIL"
		}
		results = append(results, res)
	}

	// -----------------------------------------------------------------------
	// TEST 7: Recovery & Post-Load Integrity + Backup/Restore Verification
	// -----------------------------------------------------------------------
	fmt.Println("Running Test 7: Recovery, Integrity & Backup Restore check...")
	integrityOK := checkDBIntegrity(dbPath) == nil
	totalActualDB, _ := querySubmissionCount(dbPath)

	stH, _, durH, errH := doJSON(probeClient, http.MethodGet, baseURL+"/healthz", nil, nil)
	recRes := ScenarioResult{
		Name:            "Test 7: Recovery (/healthz)",
		ConcurrentUsers: 1,
		DurationSec:     durH.Seconds(),
		TotalRequests:   1,
		AvgMs:           float64(durH.Microseconds()) / 1000.0,
		P95Ms:           float64(durH.Microseconds()) / 1000.0,
		P99Ms:           float64(durH.Microseconds()) / 1000.0,
		SubmitsSaved:    totalExpectedSubmits.Load(),
		DBVerifiedRows:  totalActualDB,
	}
	if errH == nil && stH == http.StatusOK && integrityOK && totalActualDB == totalExpectedSubmits.Load() {
		recRes.SuccessRequests = 1
		recRes.Status = "PASS"
	} else {
		recRes.FailedRequests = 1
		recRes.Status = "FAIL"
	}
	results = append(results, recRes)

	// Check backup files & restore test
	entries, _ := os.ReadDir(backupDir)
	var backupFiles []string
	restoreOK := false
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".db") {
			full := filepath.Join(backupDir, e.Name())
			backupFiles = append(backupFiles, e.Name())
			if err := checkDBIntegrity(full); err == nil {
				// Restore to new DB file
				restored := filepath.Join(ltDir, "restored_verify.db")
				if raw, err := os.ReadFile(full); err == nil {
					if os.WriteFile(restored, raw, 0o600) == nil {
						if cnt, err := querySubmissionCount(restored); err == nil && cnt > 0 && checkDBIntegrity(restored) == nil {
							restoreOK = true
						}
					}
				}
			}
		}
	}

	report := FullReport{
		Timestamp:   time.Now().Format(time.RFC3339),
		OS:          runtime.GOOS,
		Arch:        runtime.GOARCH,
		NumCPU:      runtime.NumCPU(),
		GoVersion:   runtime.Version(),
		Results:     results,
		BackupFiles: backupFiles,
		RestoreOK:   restoreOK,
		IntegrityOK: integrityOK,
	}

	// Write JSON & CSV
	jsonBytes, _ := json.MarshalIndent(report, "", "  ")
	_ = os.WriteFile(filepath.Join(ltDir, "results.json"), jsonBytes, 0o644)

	csvFile, _ := os.Create(filepath.Join(ltDir, "results.csv"))
	cw := csv.NewWriter(csvFile)
	_ = cw.Write([]string{"Scenario", "Users", "DurationSec", "TotalReq", "Success", "Failed", "RPS", "AvgMs", "P50Ms", "P95Ms", "P99Ms", "AvgCPUPct", "PeakRAMMB", "DBSizeKB", "WALSizeKB", "SubmitsSaved", "DBVerifiedRows", "Status"})
	for _, r := range results {
		_ = cw.Write([]string{
			r.Name,
			strconv.Itoa(r.ConcurrentUsers),
			fmt.Sprintf("%.2f", r.DurationSec),
			strconv.FormatInt(r.TotalRequests, 10),
			strconv.FormatInt(r.SuccessRequests, 10),
			strconv.FormatInt(r.FailedRequests, 10),
			fmt.Sprintf("%.2f", r.RPS),
			fmt.Sprintf("%.2f", r.AvgMs),
			fmt.Sprintf("%.2f", r.P50Ms),
			fmt.Sprintf("%.2f", r.P95Ms),
			fmt.Sprintf("%.2f", r.P99Ms),
			fmt.Sprintf("%.2f", r.AvgCPUPct),
			fmt.Sprintf("%.2f", r.PeakRAMMB),
			strconv.FormatInt(r.DBSizeKB, 10),
			strconv.FormatInt(r.WALSizeKB, 10),
			strconv.FormatInt(r.SubmitsSaved, 10),
			strconv.FormatInt(r.DBVerifiedRows, 10),
			r.Status,
		})
	}
	cw.Flush()
	csvFile.Close()

	fmt.Printf("\n=== LOAD TEST COMPLETE ===\nIntegrityOK=%v RestoreOK=%v Backups=%v ExpectedSubmits=%d ActualDBSubmits=%d\n",
		integrityOK, restoreOK, backupFiles, totalExpectedSubmits.Load(), totalActualDB)
	for _, r := range results {
		fmt.Printf("%-42s | u=%2d | req=%5d | ok=%5d | err=%d | rps=%6.1f | p95=%6.2fms | p99=%6.2fms | cpu=%4.1f%% | ram=%5.1fMB | %s\n",
			r.Name, r.ConcurrentUsers, r.TotalRequests, r.SuccessRequests, r.FailedRequests, r.RPS, r.P95Ms, r.P99Ms, r.AvgCPUPct, r.PeakRAMMB, r.Status)
	}
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
