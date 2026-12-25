package tests

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync/atomic"
	"testing"

	"code-analysis-backend/internal/services"
)

func TestVerdictFirstConsensusAndOwenOverrideMatrix(t *testing.T) {
	t.Run("1_compilation_error_skips_models", func(t *testing.T) {
		var modelCalls atomic.Int32
		comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "compile_error", Verdict: "Compilation Error", Stderr: "error: missing ;"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, _ services.AIPredictRequest) (services.AIPredictResult, error) {
			modelCalls.Add(1)
			return services.AIPredictResult{}, nil
		}}
		env, _ := setupCodeTestEnv(t, comp, ai)
		client, csrf := registerAndLogin(t, env, "vco_user_1")
		resp, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() {}", "request_id": "vco-1",
		}, map[string]string{"X-CSRF-Token": csrf})
		if resp.StatusCode != http.StatusCreated {
			t.Fatalf("status = %d (%s)", resp.StatusCode, body)
		}
		var res services.SubmitResponse
		_ = json.Unmarshal(body, &res)
		if modelCalls.Load() != 0 {
			t.Fatalf("expected 0 model calls on Compilation Error, got %d", modelCalls.Load())
		}
		if res.Submission.ExecutionVerdict != "COMPILATION_ERROR" || res.Submission.FinalLabel != "COMPILATION_ERROR" || res.Submission.FinalLabelSource != "COMPILER/JUDGE" {
			t.Fatalf("unexpected submission fields: %+v", res.Submission)
		}
	})

	for _, tc := range []struct {
		name        string
		verdict     string
		wantExec    string
		modelLabel  string
		wantFinal   string
	}{
		{"2_wa_consensus", "Wrong Answer", "WRONG_ANSWER", "LOGIC_WRONG_CONDITION_OR_BRANCH", "LOGIC_WRONG_CONDITION_OR_BRANCH"},
		{"3_tle_consensus", "Time Limit Exceeded", "TIME_LIMIT_EXCEEDED", "PERF_INEFFICIENT_LOGIC", "PERF_INEFFICIENT_LOGIC"},
		{"4_mle_consensus", "Memory Limit Exceeded", "MEMORY_LIMIT_EXCEEDED", "MEMORY_INVALID_ACCESS_OR_BOUNDS", "MEMORY_INVALID_ACCESS_OR_BOUNDS"},
		{"5_re_consensus", "Runtime Error", "RUNTIME_ERROR", "RUNTIME_ARITHMETIC_OR_EXCEPTION", "RUNTIME_ARITHMETIC_OR_EXCEPTION"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
				return services.CompilerResult{CompileStatus: "success", Verdict: tc.verdict}, nil
			}}
			ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: tc.modelLabel, Confidence: 0.9},
						"codebert":       {Available: true, Label: tc.modelLabel, Confidence: 0.9},
						"codeclassifier": {Available: true, Label: tc.modelLabel, Confidence: 0.9},
					},
				}, nil
			}}
			env, _ := setupCodeTestEnv(t, comp, ai)
			client, csrf := registerAndLogin(t, env, "vco_"+tc.name)
			resp, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
				"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": tc.name,
			}, map[string]string{"X-CSRF-Token": csrf})
			if resp.StatusCode != http.StatusCreated {
				t.Fatalf("status = %d (%s)", resp.StatusCode, body)
			}
			var res services.SubmitResponse
			_ = json.Unmarshal(body, &res)
			if tc.wantExec == "MEMORY_LIMIT_EXCEEDED" {
				if res.Submission.ExecutionVerdict != tc.wantExec || res.Submission.ConsensusStatus != "ABSTAIN" || res.Submission.FinalLabel != "MEMORY_LIMIT_EXCEEDED" || res.Submission.FinalLabelSource != "COMPILER/JUDGE" {
					t.Fatalf("unexpected MLE Verdict-First result: exec=%q status=%q final=%q src=%q", res.Submission.ExecutionVerdict, res.Submission.ConsensusStatus, res.Submission.FinalLabel, res.Submission.FinalLabelSource)
				}
				return
			}
			if res.Submission.ExecutionVerdict != tc.wantExec || res.Submission.ConsensusStatus != "AGREED" || res.Submission.FinalLabel != tc.wantFinal || res.Submission.FinalLabelSource != "CONSENSUS" {
				t.Fatalf("unexpected result: exec=%q status=%q final=%q src=%q", res.Submission.ExecutionVerdict, res.Submission.ConsensusStatus, res.Submission.FinalLabel, res.Submission.FinalLabelSource)
			}
		})
	}

	t.Run("6_12_disagreed_and_abstain", func(t *testing.T) {
		for idx, preds := range []map[string]services.ModelPrediction{
			{
				"astnn":          {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
				"codebert":       {Available: true, Label: "LOGIC_WRONG_COMPUTATION_OR_ALGORITHM"},
				"codeclassifier": {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
			},
			{
				"astnn":          {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
				"codebert":       {Available: false, Reason: "timeout"},
				"codeclassifier": {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
			},
			{
				"astnn":          {Available: true, Label: "wrong_answer,runtime_error"},
				"codebert":       {Available: true, Label: "wrong_answer"},
				"codeclassifier": {Available: true, Label: "wrong_answer"},
			},
		} {
			comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
				return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
			}}
			ai := &stubAIClient{fn: func(_ context.Context, _ services.AIPredictRequest) (services.AIPredictResult, error) {
				return services.AIPredictResult{ModelPredictions: preds}, nil
			}}
			env, _ := setupCodeTestEnv(t, comp, ai)
			client, csrf := registerAndLogin(t, env, fmt.Sprintf("vco_dis_%d", idx))
			resp, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
				"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": fmt.Sprintf("dis-%d", idx),
			}, map[string]string{"X-CSRF-Token": csrf})
			if resp.StatusCode != http.StatusCreated {
				t.Fatalf("case %d status = %d (%s)", idx, resp.StatusCode, body)
			}
			var res services.SubmitResponse
			_ = json.Unmarshal(body, &res)
			if res.Submission.FinalLabel != "" || res.Submission.ConsensusLabel != "" {
				t.Fatalf("case %d assigned label on disagreement/abstain: %+v", idx, res.Submission)
			}
			if idx == 0 && res.Submission.ConsensusStatus != "DISAGREED" {
				t.Fatalf("expected DISAGREED, got %q", res.Submission.ConsensusStatus)
			}
			if idx > 0 && res.Submission.ConsensusStatus != "ABSTAIN" {
				t.Fatalf("expected ABSTAIN, got %q", res.Submission.ConsensusStatus)
			}
		}
	})

	t.Run("7_8_9_owen_override_and_timeout_protection", func(t *testing.T) {
		var owenMode atomic.Int32
		comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
						"codebert":       {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
						"codeclassifier": {Available: true, Label: "LOGIC_WRONG_CONDITION_OR_BRANCH"},
					},
				}, nil
			}
			if owenMode.Load() == 1 {
				return services.AIPredictResult{}, services.ErrAIServiceTimeout
			}
			if req.ConsensusLabel != "LOGIC_WRONG_CONDITION_OR_BRANCH" || req.ConsensusStatus != "AGREED" {
				return services.AIPredictResult{}, fmt.Errorf("missing consensus context in Owen request: %q/%q", req.ConsensusLabel, req.ConsensusStatus)
			}
			return services.AIPredictResult{
				OwenRAG: map[string]any{
					"analysis_status":        "classified",
					"classification_status":  "classified",
					"primary_label":          "wrong_answer",
					"primary_label_evidence": "Wrong formula",
					"insufficient_evidence":  false,
					"needs_review":           false,
					"labels": []any{
						map[string]any{"label_id": "LOGIC_WRONG_COMPUTATION_OR_ALGORITHM"},
					},
				},
			}, nil
		}}
		env, db := setupCodeTestEnv(t, comp, ai)
		client, csrf := registerAndLogin(t, env, "vco_owen")
		_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": "owen-1",
		}, map[string]string{"X-CSRF-Token": csrf})
		var subRes services.SubmitResponse
		_ = json.Unmarshal(body, &subRes)

		// Case 9: Owen timeout first -> keeps consensus
		owenMode.Store(1)
		resp, _ := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("owen timeout status = %d", resp.StatusCode)
		}
		var finalLbl, finalSrc, consLbl, owenSt string
		_ = db.QueryRow(`SELECT final_label, final_label_source, consensus_label, owen_status FROM submissions WHERE id = ?`, subRes.Submission.ID).Scan(&finalLbl, &finalSrc, &consLbl, &owenSt)
		if finalLbl != "LOGIC_WRONG_CONDITION_OR_BRANCH" || finalSrc != "CONSENSUS" || owenSt != "FAILED" {
			t.Fatalf("after timeout: final=%q src=%q owen=%q", finalLbl, finalSrc, owenSt)
		}

		// Case 7: Owen succeeds -> overrides final_label while preserving consensus_label & history
		owenMode.Store(0)
		resp, body = postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("owen override status = %d (%s)", resp.StatusCode, body)
		}
		_ = db.QueryRow(`SELECT final_label, final_label_source, consensus_label, owen_status FROM submissions WHERE id = ?`, subRes.Submission.ID).Scan(&finalLbl, &finalSrc, &consLbl, &owenSt)
		if finalLbl != "wrong_answer" || finalSrc != "OWEN" || consLbl != "LOGIC_WRONG_CONDITION_OR_BRANCH" || owenSt != "SUCCESS" {
			t.Fatalf("after override: final=%q src=%q cons=%q owen=%q", finalLbl, finalSrc, consLbl, owenSt)
		}
		var histCount int
		_ = db.QueryRow(`SELECT COUNT(1) FROM submission_label_history WHERE submission_id = ?`, subRes.Submission.ID).Scan(&histCount)
		if histCount < 2 {
			t.Fatalf("expected >= 2 history rows (CONSENSUS + OWEN), got %d", histCount)
		}
	})

	t.Run("10_11_accepted_and_internal_error_skip_models_and_run_creates_no_history", func(t *testing.T) {
		var modelCalls atomic.Int32
		comp := stubCompilerClient{fn: func(_ context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			if !req.RunAll {
				return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
			}
			if req.ProblemID == "p00002" {
				return services.CompilerResult{}, errors.New("sandbox crash")
			}
			return services.CompilerResult{CompileStatus: "success", Verdict: "Accepted"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, _ services.AIPredictRequest) (services.AIPredictResult, error) {
			modelCalls.Add(1)
			return services.AIPredictResult{}, nil
		}}
		env, db := setupCodeTestEnv(t, comp, ai)
		client, csrf := registerAndLogin(t, env, "vco_skip")

		// Run button must not create submission or call models
		resp, _ := postJSON(t, client, env.baseURL+"/api/code/run", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }",
		}, map[string]string{"X-CSRF-Token": csrf})
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("run status = %d", resp.StatusCode)
		}
		var subCount int
		_ = db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&subCount)
		if subCount != 0 || modelCalls.Load() != 0 {
			t.Fatalf("Run created submission (%d) or called models (%d)", subCount, modelCalls.Load())
		}

		// Accepted
		_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": "acc-1",
		}, map[string]string{"X-CSRF-Token": csrf})
		var accRes services.SubmitResponse
		_ = json.Unmarshal(body, &accRes)
		if accRes.Submission.ExecutionVerdict != "ACCEPTED" || accRes.Submission.FinalLabel != "" || modelCalls.Load() != 0 {
			t.Fatalf("Accepted unexpected: %+v calls=%d", accRes.Submission, modelCalls.Load())
		}

		// Internal Error
		_, body = postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00002", "language": "cpp", "code": "int main() { return 0; }", "request_id": "int-1",
		}, map[string]string{"X-CSRF-Token": csrf})
		var intRes services.SubmitResponse
		_ = json.Unmarshal(body, &intRes)
		if intRes.Submission.ExecutionVerdict != "INTERNAL_ERROR" || intRes.Submission.FinalLabel != "" || modelCalls.Load() != 0 {
			t.Fatalf("Internal Error unexpected: %+v calls=%d", intRes.Submission, modelCalls.Load())
		}
	})
}
