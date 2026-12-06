package tests

import (
	"context"
	"encoding/json"
	"net/http"
	"sync"
	"testing"

	"code-analysis-backend/internal/services"
)

type problemStatusResp struct {
	Statuses        map[string]string `json:"statuses"`
	CompletedCount  int               `json:"completed_count"`
	InProgressCount int               `json:"in_progress_count"`
}

func fetchProblemStatuses(t *testing.T, client *http.Client, baseURL string) (*http.Response, problemStatusResp) {
	t.Helper()
	r, b := getJSON(t, client, baseURL+"/api/submissions/problem-statuses")
	var out problemStatusResp
	if r != nil && r.StatusCode == http.StatusOK {
		if err := json.Unmarshal(b, &out); err != nil {
			t.Fatalf("unmarshal problem statuses: %v (%s)", err, string(b))
		}
	}
	return r, out
}

func TestProblemStatusesLifecycleAndIsolation(t *testing.T) {
	var mu sync.Mutex
	verdictByProblem := map[string]string{}

	comp := stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			mu.Lock()
			v := verdictByProblem[req.ProblemID]
			mu.Unlock()
			if v == "" {
				v = "Wrong Answer"
			}
			cs := "ok"
			passed := 3
			if v == "Compilation Error" {
				cs = "compile_error"
				passed = 0
			} else if v != "Accepted" {
				passed = 1
			}
			return services.CompilerResult{
				CompileStatus:   cs,
				Verdict:         v,
				ExecutionTimeMs: 5,
				PassedCount:     passed,
				TotalCount:      3,
			}, nil
		},
	}

	env, _ := setupCodeTestEnv(t, comp, newDefaultStubAI())

	// Unauthenticated request must return 401.
	anon := newCookieClient(t, env.handler)
	rAnon, _ := fetchProblemStatuses(t, anon, env.baseURL)
	if rAnon == nil || rAnon.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 for unauthenticated problem-statuses, got %v", rAnon)
	}

	// Test A: New user with no submissions -> empty statuses (all not_started).
	userA, csrfA := registerAndLogin(t, env, "pstat_userA")
	r, stA := fetchProblemStatuses(t, userA, env.baseURL)
	if r.StatusCode != http.StatusOK || len(stA.Statuses) != 0 || stA.CompletedCount != 0 || stA.InProgressCount != 0 {
		t.Fatalf("Test A failed: status=%d resp=%+v", r.StatusCode, stA)
	}

	// Passing Run must NOT mark problem as completed or in_progress.
	mu.Lock()
	verdictByProblem["p00001"] = "Accepted"
	mu.Unlock()
	rRun, _ := postJSON(t, userA, env.baseURL+"/api/code/run", map[string]string{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){return 0;}",
	}, map[string]string{"X-CSRF-Token": csrfA})
	if rRun.StatusCode != http.StatusOK {
		t.Fatalf("run failed: %d", rRun.StatusCode)
	}
	_, stA = fetchProblemStatuses(t, userA, env.baseURL)
	if len(stA.Statuses) != 0 {
		t.Fatalf("Run must not affect problem statuses, got %+v", stA)
	}

	// Test B: Submit non-Accepted -> in_progress.
	mu.Lock()
	verdictByProblem["p00002"] = "Wrong Answer"
	mu.Unlock()
	rSub, _ := postJSON(t, userA, env.baseURL+"/api/code/submit", map[string]string{
		"problem_id": "p00002",
		"language":   "cpp",
		"code":       "int main(){return 1;}",
	}, map[string]string{"X-CSRF-Token": csrfA})
	if rSub.StatusCode != http.StatusCreated {
		t.Fatalf("submit failed: %d", rSub.StatusCode)
	}
	_, stA = fetchProblemStatuses(t, userA, env.baseURL)
	if stA.Statuses["p00002"] != "in_progress" || stA.InProgressCount != 1 || stA.CompletedCount != 0 {
		t.Fatalf("Test B failed: %+v", stA)
	}

	// Test C: Submit Accepted -> completed.
	mu.Lock()
	verdictByProblem["p00003"] = "Accepted"
	mu.Unlock()
	postJSON(t, userA, env.baseURL+"/api/code/submit", map[string]string{
		"problem_id": "p00003",
		"language":   "cpp",
		"code":       "int main(){return 0;}",
	}, map[string]string{"X-CSRF-Token": csrfA})
	_, stA = fetchProblemStatuses(t, userA, env.baseURL)
	if stA.Statuses["p00003"] != "completed" || stA.CompletedCount != 1 || stA.InProgressCount != 1 {
		t.Fatalf("Test C failed: %+v", stA)
	}

	// Test D: Multiple submissions on p00002: first Wrong Answer, then Accepted -> completed.
	mu.Lock()
	verdictByProblem["p00002"] = "Accepted"
	mu.Unlock()
	postJSON(t, userA, env.baseURL+"/api/code/submit", map[string]string{
		"problem_id": "p00002",
		"language":   "cpp",
		"code":       "int main(){return 0;}",
	}, map[string]string{"X-CSRF-Token": csrfA})
	_, stA = fetchProblemStatuses(t, userA, env.baseURL)
	if stA.Statuses["p00002"] != "completed" || stA.CompletedCount != 2 || stA.InProgressCount != 0 {
		t.Fatalf("Test D failed: %+v", stA)
	}

	// Test E: Failing submission AFTER completion must NOT downgrade p00002 from completed.
	mu.Lock()
	verdictByProblem["p00002"] = "Compilation Error"
	mu.Unlock()
	postJSON(t, userA, env.baseURL+"/api/code/submit", map[string]string{
		"problem_id": "p00002",
		"language":   "cpp",
		"code":       "broken code",
	}, map[string]string{"X-CSRF-Token": csrfA})
	_, stA = fetchProblemStatuses(t, userA, env.baseURL)
	if stA.Statuses["p00002"] != "completed" || stA.CompletedCount != 2 || stA.InProgressCount != 0 {
		t.Fatalf("Test E failed (status downgraded!): %+v", stA)
	}

	// Test F: Multi-user isolation — User B has no submissions -> sees nothing from User A.
	userB, csrfB := registerAndLogin(t, env, "pstat_userB")
	_, stB := fetchProblemStatuses(t, userB, env.baseURL)
	if len(stB.Statuses) != 0 || stB.CompletedCount != 0 || stB.InProgressCount != 0 {
		t.Fatalf("Test F failed: User B saw User A statuses: %+v", stB)
	}
	mu.Lock()
	verdictByProblem["p00002"] = "Wrong Answer"
	mu.Unlock()
	postJSON(t, userB, env.baseURL+"/api/code/submit", map[string]string{
		"problem_id": "p00002",
		"language":   "cpp",
		"code":       "int main(){return 2;}",
	}, map[string]string{"X-CSRF-Token": csrfB})
	_, stB = fetchProblemStatuses(t, userB, env.baseURL)
	if stB.Statuses["p00002"] != "in_progress" || stB.InProgressCount != 1 || stB.CompletedCount != 0 {
		t.Fatalf("Test F failed for User B: %+v", stB)
	}
}
