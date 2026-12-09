package tests

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"code-analysis-backend/internal/repositories"
	"code-analysis-backend/internal/services"
)

func TestLabelingDisagreementDoesNotAssignOrCountMultipleLabels(t *testing.T) {
	cases := []struct {
		name        string
		predictions map[string]services.ModelPrediction
	}{
		{
			name: "two_different_labels",
			predictions: map[string]services.ModelPrediction{
				"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.9},
				"codebert":       {Available: true, Label: "wrong_answer", Confidence: 0.85},
				"codeclassifier": {Available: true, Label: "runtime_error", Confidence: 0.8},
			},
		},
		{
			name: "three_different_labels",
			predictions: map[string]services.ModelPrediction{
				"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.7},
				"codebert":       {Available: true, Label: "runtime_error", Confidence: 0.75},
				"codeclassifier": {Available: true, Label: "time_limit_exceeded", Confidence: 0.8},
			},
		},
		{
			name: "one_model_timeout_or_unavailable",
			predictions: map[string]services.ModelPrediction{
				"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.9},
				"codebert":       {Available: false, Reason: "ai service timed out"},
				"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.9},
			},
		},
		{
			name: "one_model_invalid_label",
			predictions: map[string]services.ModelPrediction{
				"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.9},
				"codebert":       {Available: true, Label: "not_a_real_label", Confidence: 0.9},
				"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.9},
			},
		},
	}

	for idx, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ai := &stubAIClient{
				fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
					return services.AIPredictResult{
						ModelPredictions: tc.predictions,
						ModelVersion:     map[string]string{req.ModelName: "v1"},
						PipelineVersion:  "test-v1",
					}, nil
				},
			}
			username := fmt.Sprintf("lbl_case_%d", idx)
			waCompiler := stubCompilerClient{
		fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{
				CompileStatus: "success",
				Verdict:       "Wrong Answer",
				Stdout:        "1",
				PassedCount:   0,
				TotalCount:    1,
			}, nil
		},
	}
	env, db := setupCodeTestEnv(t, waCompiler, ai)
			client, csrf := registerAndLogin(t, env, username)

			resp, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
				"problem_id": "p00001",
				"language":   "cpp",
				"code":       "int main() { return 0; }",
				"request_id": "req-" + tc.name,
			}, map[string]string{"X-CSRF-Token": csrf})
			if resp.StatusCode != http.StatusCreated {
				t.Fatalf("submit status = %d (%s), want 201", resp.StatusCode, body)
			}

			var submitRes services.SubmitResponse
			if err := json.Unmarshal(body, &submitRes); err != nil {
				t.Fatalf("unmarshal submit response: %v", err)
			}
			if submitRes.Submission.CurrentLabel != "" {
				t.Fatalf("expected empty current_label on %s, got %q", tc.name, submitRes.Submission.CurrentLabel)
			}
			if submitRes.Analysis.ModelLabelStatus != "no_consensus" && submitRes.Analysis.ModelLabelStatus != "abstain" {
				t.Fatalf("expected no_consensus or abstain, got %q", submitRes.Analysis.ModelLabelStatus)
			}

			var userID int64
			if err := db.QueryRow(`SELECT id FROM users WHERE username = ?`, username).Scan(&userID); err != nil {
				t.Fatalf("query user id: %v", err)
			}
			stats, err := repositories.NewSubmissionRepository(db).LabeledErrorStatsByUser(context.Background(), userID)
			if err != nil {
				t.Fatalf("LabeledErrorStatsByUser: %v", err)
			}
			if stats.TotalLabeledSubmissions != 0 || stats.DistributionTotal != 0 {
				t.Fatalf("disagreeing/partial models were counted in stats: %+v", stats)
			}
		})
	}
}

func TestConcurrentAndDuplicateOwenAnalysisStability(t *testing.T) {
	var owenCalls atomic.Int32
	ai := &stubAIClient{
		fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.9},
						"codebert":       {Available: true, Label: "wrong_answer", Confidence: 0.9},
						"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.9},
					},
					PipelineVersion: "v1",
				}, nil
			}
			callNum := owenCalls.Add(1)
			time.Sleep(30 * time.Millisecond)
			if callNum == 3 {
				return services.AIPredictResult{}, services.ErrAIServiceTimeout
			}
			return services.AIPredictResult{
				OwenRAG: map[string]any{
					"pipeline_version":       "owen-rag-v1",
					"analysis_status":        "classified",
					"classification_status":  "classified",
					"primary_label":          "runtime_error",
					"primary_label_evidence": "Division by zero on line 1",
					"insufficient_evidence":  false,
					"needs_review":           false,
					"labels":                 []any{},
					"error_annotations": []any{
						map[string]any{
							"label_id":        "runtime_error",
							"line_start":      1,
							"line_end":        1,
							"evidence_source": "llm_explanation",
							"reason":          "Division by zero",
						},
					},
				},
				ModelVersion:    map[string]string{"owen": "qwen3.5:4b"},
				PipelineVersion: "owen-rag-v1",
			}, nil
		},
	}

	waCompiler := stubCompilerClient{
		fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{
				CompileStatus: "success",
				Verdict:       "Wrong Answer",
				Stdout:        "1",
				PassedCount:   0,
				TotalCount:    1,
			}, nil
		},
	}
	env, db := setupCodeTestEnv(t, waCompiler, ai)
	client, csrf := registerAndLogin(t, env, "concurrent_owen_user")

	// Submit two different submissions
	var subIDs [2]int64
	for i := 0; i < 2; i++ {
		resp, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001",
			"language":   "cpp",
			"code":       "int main() { return 1/0; }",
			"request_id": fmt.Sprintf("sub-%d", i),
		}, map[string]string{"X-CSRF-Token": csrf})
		if resp.StatusCode != http.StatusCreated {
			t.Fatalf("submit %d status = %d (%s)", i, resp.StatusCode, body)
		}
		var res services.SubmitResponse
		if err := json.Unmarshal(body, &res); err != nil {
			t.Fatalf("unmarshal submit %d: %v", i, err)
		}
		subIDs[i] = res.Submission.ID
	}

	// Send 2 concurrent requests to subIDs[0] and 1 concurrent request to subIDs[1]
	var wg sync.WaitGroup
	statuses := make([]int, 3)
	for i, sid := range []int64{subIDs[0], subIDs[0], subIDs[1]} {
		wg.Add(1)
		go func(idx int, id int64) {
			defer wg.Done()
			resp, _ := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, id), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
			statuses[idx] = resp.StatusCode
		}(i, sid)
	}
	wg.Wait()

	for i, st := range statuses {
		if st != http.StatusOK {
			t.Fatalf("concurrent request %d status = %d, want 200", i, st)
		}
	}

	// Now trigger a timeout (callNum == 3 or 4) on subIDs[0] and verify previous valid owen_result_json and current_label are preserved
	resp, _ := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subIDs[0]), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("timeout fallback status = %d, want 200", resp.StatusCode)
	}

	var currentLabel, labelSource, owenResultJSON string
	if err := db.QueryRow(
		`SELECT current_label, label_source, owen_result_json FROM submissions WHERE id = ?`,
		subIDs[0],
	).Scan(&currentLabel, &labelSource, &owenResultJSON); err != nil {
		t.Fatalf("query submission after timeout: %v", err)
	}
	if currentLabel != "runtime_error" || labelSource != "owen" {
		t.Fatalf("expected runtime_error/owen preserved, got %q/%q", currentLabel, labelSource)
	}
	var savedReport map[string]any
	if err := json.Unmarshal([]byte(owenResultJSON), &savedReport); err != nil {
		t.Fatalf("unmarshal owen_result_json: %v", err)
	}
	if savedReport["analysis_status"] == "error" {
		t.Fatalf("timeout overwrote previous valid owen_result_json with error!")
	}
}
