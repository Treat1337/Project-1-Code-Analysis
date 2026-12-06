package tests

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"code-analysis-backend/internal/services"
)

func getJSON(t *testing.T, client *http.Client, url string) (*http.Response, []byte) {
	t.Helper()
	resp, err := client.Get(url)
	if err != nil {
		return nil, []byte(err.Error())
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)
	return resp, data
}

func newThreadSafeStubCompiler(delay time.Duration) services.CompilerClient {
	return stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			if delay > 0 {
				t := time.NewTimer(delay)
				select {
				case <-ctx.Done():
					t.Stop()
					return services.CompilerResult{}, ctx.Err()
				case <-t.C:
				}
			}
			return services.CompilerResult{
				CompileStatus:   "ok",
				Verdict:         "Accepted",
				ExecutionTimeMs: 4,
				PassedCount:     3,
				TotalCount:      3,
				Stdout:          "ok\n",
			}, nil
		},
	}
}

func newDefaultStubAI() services.AIClient {
	return stubAIClient{
		fn: func(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			return services.AIPredictResult{PipelineVersion: "v1"}, nil
		},
	}
}

type userSession struct {
	username string
	userID   int64
	client   *http.Client
	csrf     string
}

func setupConcurrentUsers(t *testing.T, env *testEnv, db *sql.DB, count int, prefix string) []userSession {
	t.Helper()
	users := make([]userSession, 0, count)
	for i := 0; i < count; i++ {
		uname := fmt.Sprintf("%s_%03d", prefix, i)
		client, csrf := registerAndLogin(t, env, uname)
		var uid int64
		if err := db.QueryRow(`SELECT id FROM users WHERE username = ?`, uname).Scan(&uid); err != nil {
			t.Fatalf("query user id for %s: %v", uname, err)
		}
		users = append(users, userSession{
			username: uname,
			userID:   uid,
			client:   client,
			csrf:     csrf,
		})
	}
	return users
}

func verifyDBIntegrity(t *testing.T, db *sql.DB) {
	t.Helper()
	var res string
	if err := db.QueryRow(`PRAGMA integrity_check;`).Scan(&res); err != nil {
		t.Fatalf("PRAGMA integrity_check failed: %v", err)
	}
	if !strings.EqualFold(strings.TrimSpace(res), "ok") {
		t.Fatalf("PRAGMA integrity_check returned %q, want ok", res)
	}

	var orphanCount int
	if err := db.QueryRow(`
		SELECT COUNT(1) FROM submissions s
		LEFT JOIN users u ON u.id = s.user_id
		WHERE u.id IS NULL
	`).Scan(&orphanCount); err != nil {
		t.Fatalf("check orphan submissions: %v", err)
	}
	if orphanCount != 0 {
		t.Fatalf("found %d orphan submissions", orphanCount)
	}
}

// Test A: Multiple independent users submit concurrently.
func TestConcurrentMultiUserSubmit(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(2*time.Millisecond), newDefaultStubAI())

	const numUsers = 12
	const submitsPerUser = 3
	users := setupConcurrentUsers(t, env, db, numUsers, "multiuser")

	type submitRecord struct {
		userID    int64
		problemID string
		code      string
		subID     int64
	}

	var mu sync.Mutex
	expected := make([]submitRecord, 0, numUsers*submitsPerUser)
	var errCount atomic.Int64

	startGate := make(chan struct{})
	var wg sync.WaitGroup

	for uIdx, u := range users {
		for j := 0; j < submitsPerUser; j++ {
			wg.Add(1)
			go func(u userSession, uIdx, j int) {
				defer wg.Done()
				<-startGate

				problemID := fmt.Sprintf("p%05d", (uIdx*submitsPerUser+j)%50+1)
				code := fmt.Sprintf("// user=%s idx=%d\n#include <iostream>\nint main(){return 0;}", u.username, j)

				r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
					"problem_id": problemID,
					"language":   "cpp",
					"code":       code,
					"request_id": fmt.Sprintf("req-%s-%d", u.username, j),
				}, map[string]string{"X-CSRF-Token": u.csrf})

				if r == nil || r.StatusCode != http.StatusCreated {
					errCount.Add(1)
					t.Errorf("user %s submit %d failed: status=%v body=%s", u.username, j, r, string(b))
					return
				}

				var resp struct {
					Submission struct {
						ID int64 `json:"id"`
					} `json:"submission"`
				}
				if err := json.Unmarshal(b, &resp); err != nil || resp.Submission.ID == 0 {
					errCount.Add(1)
					t.Errorf("user %s invalid response: %v (%s)", u.username, err, string(b))
					return
				}

				mu.Lock()
				expected = append(expected, submitRecord{
					userID:    u.userID,
					problemID: problemID,
					code:      code,
					subID:     resp.Submission.ID,
				})
				mu.Unlock()
			}(u, uIdx, j)
		}
	}

	close(startGate)
	wg.Wait()

	if errCount.Load() != 0 {
		t.Fatalf("expected 0 errors, got %d", errCount.Load())
	}

	var totalInDB int
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&totalInDB); err != nil {
		t.Fatalf("count submissions: %v", err)
	}
	if totalInDB != numUsers*submitsPerUser {
		t.Fatalf("db submission count=%d, want %d", totalInDB, numUsers*submitsPerUser)
	}

	// Cross-check every single submission row directly in SQLite.
	for _, exp := range expected {
		var dbUserID int64
		var dbProblemID, dbCode, dbStatus, dbCreatedAt string
		err := db.QueryRow(`
			SELECT user_id, problem_id, source_code, status, created_at
			FROM submissions WHERE id = ?
		`, exp.subID).Scan(&dbUserID, &dbProblemID, &dbCode, &dbStatus, &dbCreatedAt)
		if err != nil {
			t.Fatalf("query submission %d: %v", exp.subID, err)
		}
		if dbUserID != exp.userID {
			t.Fatalf("submission %d belongs to user %d, want %d", exp.subID, dbUserID, exp.userID)
		}
		if dbProblemID != exp.problemID {
			t.Fatalf("submission %d problem_id=%q, want %q", exp.subID, dbProblemID, exp.problemID)
		}
		if dbCode != exp.code {
			t.Fatalf("submission %d source_code mismatch", exp.subID)
		}
		if dbStatus != "completed" || dbCreatedAt == "" {
			t.Fatalf("submission %d unexpected status=%q created_at=%q", exp.subID, dbStatus, dbCreatedAt)
		}
	}

	verifyDBIntegrity(t, db)
}

// Test B: Single user submits multiple times concurrently (both distinct submits and concurrent retry with same request_id).
func TestConcurrentSingleUserMultipleSubmits(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(2*time.Millisecond), newDefaultStubAI())
	users := setupConcurrentUsers(t, env, db, 1, "singleuser")
	u := users[0]

	const distinctCount = 8
	const retryCount = 3 // 3 concurrent requests sharing the same request_id should yield 1 DB row.
	startGate := make(chan struct{})
	var wg sync.WaitGroup

	retryIDs := make([]int64, retryCount)
	for i := 0; i < distinctCount; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-startGate
			r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
				"problem_id": "p00001",
				"language":   "cpp",
				"code":       fmt.Sprintf("int main(){return %d;}", idx),
			}, map[string]string{"X-CSRF-Token": u.csrf})
			if r == nil || r.StatusCode != http.StatusCreated {
				t.Errorf("distinct submit %d failed: %v (%s)", idx, r, string(b))
			}
		}(i)
	}

	for i := 0; i < retryCount; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-startGate
			r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
				"problem_id": "p00002",
				"language":   "cpp",
				"code":       "int main(){return 42;}",
				"request_id": "concurrent-retry-key-1",
			}, map[string]string{"X-CSRF-Token": u.csrf})
			if r == nil || r.StatusCode != http.StatusCreated {
				t.Errorf("retry submit %d failed: %v (%s)", idx, r, string(b))
				return
			}
			var resp struct {
				Submission struct {
					ID int64 `json:"id"`
				} `json:"submission"`
			}
			_ = json.Unmarshal(b, &resp)
			retryIDs[idx] = resp.Submission.ID
		}(i)
	}

	close(startGate)
	wg.Wait()

	var total int
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions WHERE user_id = ?`, u.userID).Scan(&total); err != nil {
		t.Fatalf("count user submissions: %v", err)
	}
	// 8 distinct submits + 1 deduplicated retry = 9 rows.
	if total != distinctCount+1 {
		t.Fatalf("expected %d submissions for user, got %d", distinctCount+1, total)
	}

	for i := 1; i < retryCount; i++ {
		if retryIDs[i] == 0 || retryIDs[i] != retryIDs[0] {
			t.Fatalf("concurrent retries produced different or zero IDs: %v", retryIDs)
		}
	}
	verifyDBIntegrity(t, db)
}

// Test C: Multiple users submit to the exact same Problem ID concurrently.
func TestConcurrentMultipleUsersSameProblem(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(1*time.Millisecond), newDefaultStubAI())

	const numUsers = 10
	users := setupConcurrentUsers(t, env, db, numUsers, "sameprob")
	const sharedProblem = "p00123"

	startGate := make(chan struct{})
	var wg sync.WaitGroup

	for i, u := range users {
		wg.Add(1)
		go func(idx int, u userSession) {
			defer wg.Done()
			<-startGate
			code := "int main(){return 0;}" // identical code for half, distinct for half
			if idx%2 == 1 {
				code = fmt.Sprintf("// variant %d\nint main(){return %d;}", idx, idx)
			}
			r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
				"problem_id": sharedProblem,
				"language":   "cpp",
				"code":       code,
			}, map[string]string{"X-CSRF-Token": u.csrf})
			if r == nil || r.StatusCode != http.StatusCreated {
				t.Errorf("user %s submit failed: %v (%s)", u.username, r, string(b))
			}
		}(i, u)
	}

	close(startGate)
	wg.Wait()

	for _, u := range users {
		var count int
		if err := db.QueryRow(`
			SELECT COUNT(1) FROM submissions WHERE user_id = ? AND problem_id = ?
		`, u.userID, sharedProblem).Scan(&count); err != nil {
			t.Fatalf("query user %s: %v", u.username, err)
		}
		if count != 1 {
			t.Fatalf("user %s expected 1 submission for %s, got %d", u.username, sharedProblem, count)
		}
	}
	verifyDBIntegrity(t, db)
}

// Test D: Concurrent submits alongside concurrent history reads and stats queries.
func TestConcurrentSubmitAndReadHistory(t *testing.T) {
	env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(1*time.Millisecond), newDefaultStubAI())

	const numUsers = 6
	const writesPerUser = 5
	const readsPerUser = 8
	users := setupConcurrentUsers(t, env, db, numUsers, "rwmix")

	startGate := make(chan struct{})
	var wg sync.WaitGroup
	var writeErrors, readErrors atomic.Int64

	for _, u := range users {
		wg.Add(1)
		go func(u userSession) {
			defer wg.Done()
			<-startGate
			for j := 0; j < writesPerUser; j++ {
				r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
					"problem_id": "p00010",
					"language":   "cpp",
					"code":       fmt.Sprintf("int main(){return %d;}", j),
				}, map[string]string{"X-CSRF-Token": u.csrf})
				if r == nil || r.StatusCode != http.StatusCreated {
					writeErrors.Add(1)
					t.Errorf("write error for %s: %v (%s)", u.username, r, string(b))
				}
			}
		}(u)

		wg.Add(1)
		go func(u userSession) {
			defer wg.Done()
			<-startGate
			lastTotal := 0
			for j := 0; j < readsPerUser; j++ {
				r, b := getJSON(t, u.client, env.baseURL+"/api/submissions?page=1&limit=20")
				if r == nil || r.StatusCode != http.StatusOK {
					readErrors.Add(1)
					t.Errorf("list read error for %s: %v (%s)", u.username, r, string(b))
					continue
				}
				var listResp struct {
					Total int `json:"total"`
					Items []struct {
						UserID int64 `json:"user_id"`
					} `json:"items"`
				}
				if err := json.Unmarshal(b, &listResp); err != nil {
					readErrors.Add(1)
					t.Errorf("unmarshal list: %v", err)
					continue
				}
				if listResp.Total < lastTotal {
					readErrors.Add(1)
					t.Errorf("non-monotonic total for %s: %d < %d", u.username, listResp.Total, lastTotal)
				}
				lastTotal = listResp.Total
				for _, item := range listResp.Items {
					if item.UserID != u.userID {
						readErrors.Add(1)
						t.Errorf("data leak: user %d saw submission of user %d", u.userID, item.UserID)
					}
				}

				rs, bs := getJSON(t, u.client, env.baseURL+"/api/submissions/stats")
				if rs == nil || rs.StatusCode != http.StatusOK {
					readErrors.Add(1)
					t.Errorf("stats read error for %s: %v (%s)", u.username, rs, string(bs))
				}
			}
		}(u)
	}

	close(startGate)
	wg.Wait()

	if writeErrors.Load() != 0 || readErrors.Load() != 0 {
		t.Fatalf("writeErrors=%d readErrors=%d", writeErrors.Load(), readErrors.Load())
	}

	var total int
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&total); err != nil {
		t.Fatalf("count submissions: %v", err)
	}
	if total != numUsers*writesPerUser {
		t.Fatalf("expected %d total submissions, got %d", numUsers*writesPerUser, total)
	}
	verifyDBIntegrity(t, db)
}

// Test E: Scaling test across concurrency levels (1, 5, 10, 20, 50 users) with latency & throughput metrics.
func TestConcurrentSubmitScalingBenchmark(t *testing.T) {
	levels := []int{1, 5, 10, 20, 50}

	for _, n := range levels {
		t.Run(fmt.Sprintf("users_%d", n), func(t *testing.T) {
			env, db := setupCodeTestEnv(t, newThreadSafeStubCompiler(0), newDefaultStubAI())
			users := setupConcurrentUsers(t, env, db, n, fmt.Sprintf("bench%d", n))

			latencies := make([]time.Duration, n)
			var successCount, lockErrCount, timeoutErrCount, otherErrCount atomic.Int64

			startGate := make(chan struct{})
			var wg sync.WaitGroup
			wallStart := time.Now()

			for i, u := range users {
				wg.Add(1)
				go func(idx int, u userSession) {
					defer wg.Done()
					<-startGate

					reqStart := time.Now()
					r, b := postJSON(t, u.client, env.baseURL+"/api/code/submit", map[string]string{
						"problem_id": "p00001",
						"language":   "cpp",
						"code":       fmt.Sprintf("int main(){return %d;}", idx),
					}, map[string]string{"X-CSRF-Token": u.csrf})
					latencies[idx] = time.Since(reqStart)

					if r != nil && r.StatusCode == http.StatusCreated {
						successCount.Add(1)
						return
					}
					bodyStr := strings.ToLower(string(b))
					switch {
					case strings.Contains(bodyStr, "locked") || strings.Contains(bodyStr, "busy"):
						lockErrCount.Add(1)
					case strings.Contains(bodyStr, "timeout"):
						timeoutErrCount.Add(1)
					default:
						otherErrCount.Add(1)
					}
					t.Errorf("user %s failed: status=%v body=%s", u.username, r, string(b))
				}(i, u)
			}

			close(startGate)
			wg.Wait()
			wallElapsed := time.Since(wallStart)

			var dbRows int
			if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&dbRows); err != nil {
				t.Fatalf("count db rows: %v", err)
			}

			sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
			var sum time.Duration
			for _, l := range latencies {
				sum += l
			}
			avg := sum / time.Duration(len(latencies))
			p50 := percentileDuration(latencies, 0.50)
			p95 := percentileDuration(latencies, 0.95)
			p99 := percentileDuration(latencies, 0.99)
			throughput := float64(successCount.Load()) / wallElapsed.Seconds()

			t.Logf("BENCHMARK concurrency=%d total=%d success=%d failed=%d db_rows=%d throughput_rps=%.2f avg=%s p50=%s p95=%s p99=%s lock_err=%d timeout_err=%d other_err=%d",
				n, n, successCount.Load(), lockErrCount.Load()+timeoutErrCount.Load()+otherErrCount.Load(),
				dbRows, throughput, avg, p50, p95, p99,
				lockErrCount.Load(), timeoutErrCount.Load(), otherErrCount.Load(),
			)

			if int(successCount.Load()) != n || dbRows != n {
				t.Fatalf("concurrency=%d: success=%d db_rows=%d want=%d", n, successCount.Load(), dbRows, n)
			}
			verifyDBIntegrity(t, db)
		})
	}
}

func percentileDuration(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}
