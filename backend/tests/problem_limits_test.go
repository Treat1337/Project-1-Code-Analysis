package tests

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"code-analysis-backend/internal/services"
)

func TestProblemLimitsStoreAndPropagation(t *testing.T) {
	tmpDir := t.TempDir()
	csvPath := filepath.Join(tmpDir, "problem_list.csv")
	csvContent := "" +
		"id,name,dataset,time_limit,memory_limit,rating,tags,complexity\n" +
		"p00001,Full Limits,AIZU,1000,131072,,,\n" +
		"p00002,Missing Time,AIZU,,262144,,,\n" +
		"p00003,Missing Mem,AIZU,3000,,,,\n" +
		"p00004,Malformed,AIZU,-5,abc,,,\n" +
		"p00005,Duplicate,AIZU,5000,524288,,,\n" +
		"p00005,Duplicate2,AIZU,9000,1048576,,,\n"
	if err := os.WriteFile(csvPath, []byte(csvContent), 0o600); err != nil {
		t.Fatalf("write temp csv: %v", err)
	}

	store := services.NewProblemLimitStore(csvPath)

	// 1. Both limits present
	p1 := store.Resolve("p00001")
	if p1.TimeLimitMs != 1000 || p1.MemoryLimitKB != 131072 || p1.Source != "metadata" {
		t.Fatalf("p00001 unexpected: %+v", p1)
	}

	// 2. Missing time_limit -> partial fallback
	p2 := store.Resolve("p00002")
	if p2.TimeLimitMs != services.DefaultTimeLimitMs || p2.MemoryLimitKB != 262144 || p2.Source != "partial_fallback" {
		t.Fatalf("p00002 unexpected: %+v", p2)
	}

	// 3. Missing memory_limit -> partial fallback
	p3 := store.Resolve("p00003")
	if p3.TimeLimitMs != 3000 || p3.MemoryLimitKB != services.DefaultMemoryLimitKB || p3.Source != "partial_fallback" {
		t.Fatalf("p00003 unexpected: %+v", p3)
	}

	// 4. Problem ID not found -> full fallback
	pMissing := store.Resolve("p99999")
	if pMissing.TimeLimitMs != services.DefaultTimeLimitMs || pMissing.MemoryLimitKB != services.DefaultMemoryLimitKB || pMissing.Source != "fallback" {
		t.Fatalf("p99999 unexpected: %+v", pMissing)
	}

	// 5. Malformed metadata -> full fallback (never negative/zero)
	p4 := store.Resolve("p00004")
	if p4.TimeLimitMs != services.DefaultTimeLimitMs || p4.MemoryLimitKB != services.DefaultMemoryLimitKB || p4.Source != "fallback" {
		t.Fatalf("p00004 unexpected: %+v", p4)
	}

	// 11. Duplicate & reload safety (count stays 5)
	if err := store.Reload(); err != nil {
		t.Fatalf("reload 1 failed: %v", err)
	}
	if err := store.Reload(); err != nil {
		t.Fatalf("reload 2 failed: %v", err)
	}
	if store.Count() != 5 {
		t.Fatalf("expected 5 unique records after reload, got %d", store.Count())
	}
	p5 := store.Resolve("p00005")
	if p5.TimeLimitMs != 5000 || p5.MemoryLimitKB != 524288 {
		t.Fatalf("p00005 duplicate handling unexpected: %+v", p5)
	}

	// 12. Missing CSV does not crash startup
	missingStore := services.NewProblemLimitStore(filepath.Join(tmpDir, "does_not_exist.csv"))
	pm := missingStore.Resolve("p00001")
	if pm.TimeLimitMs != services.DefaultTimeLimitMs || pm.MemoryLimitKB != services.DefaultMemoryLimitKB || pm.Source != "fallback" {
		t.Fatalf("missing CSV fallback unexpected: %+v", pm)
	}

	// 9, 10 & 14: Concurrent Run requests with two different problems receive isolated limits + API endpoint works
	var mu sync.Mutex
	seen := make(map[string]services.CompilerRequest)
	comp := stubCompilerClient{fn: func(_ context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
		mu.Lock()
		seen[req.ProblemID] = req
		mu.Unlock()
		return services.CompilerResult{CompileStatus: "success", Verdict: "Accepted"}, nil
	}}
	t.Setenv("PROBLEM_LIST_CSV", csvPath)
	env, _ := setupCodeTestEnv(t, comp, &stubAIClient{})

	// 14. Public GET /api/problems/{id}/limits endpoint
	client, csrf := registerAndLogin(t, env, "limits_conc_user")
	resp, err := client.Get(env.baseURL + "/api/problems/p00001/limits")
	if err != nil {
		t.Fatalf("GET limits failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET limits status = %d", resp.StatusCode)
	}
	var gotLimits services.ProblemLimits
	if err := json.NewDecoder(resp.Body).Decode(&gotLimits); err != nil {
		t.Fatalf("decode limits: %v", err)
	}
	if gotLimits.TimeLimitMs != 1000 || gotLimits.MemoryLimitKB != 131072 || gotLimits.TimeLimitUnit != "ms" || gotLimits.MemoryLimitUnit != "KB" {
		t.Fatalf("unexpected API limits: %+v", gotLimits)
	}

	var wg sync.WaitGroup
	for _, pid := range []string{"p00001", "p00005"} {
		wg.Add(1)
		go func(problemID string) {
			defer wg.Done()
			r, _ := postJSON(t, client, env.baseURL+"/api/code/run", map[string]any{
				"problem_id": problemID,
				"language":   "cpp",
				"code":       "int main() { return 0; }",
			}, map[string]string{"X-CSRF-Token": csrf})
			if r.StatusCode != http.StatusOK {
				t.Errorf("run %s status = %d", problemID, r.StatusCode)
			}
		}(pid)
	}
	wg.Wait()

	if seen["p00001"].TimeLimitMs != 1000 || seen["p00001"].MemoryLimitKB != 131072 {
		t.Fatalf("p00001 received wrong limits: %+v", seen["p00001"])
	}
	if seen["p00005"].TimeLimitMs != 5000 || seen["p00005"].MemoryLimitKB != 524288 {
		t.Fatalf("p00005 received wrong limits: %+v", seen["p00005"])
	}
}
