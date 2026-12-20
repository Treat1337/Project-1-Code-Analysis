package tests

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync/atomic"
	"testing"

	"code-analysis-backend/internal/models"
	"code-analysis-backend/internal/services"
)

func TestOwenFourLabelPolicyAll15Scenarios(t *testing.T) {
	// 1 & 2: Accepted and Compilation Error -> Owen is NOT called
	t.Run("01_02_accepted_and_compile_error_skip_owen", func(t *testing.T) {
		for _, tc := range []struct {
			name          string
			compileStatus string
			verdict       string
		}{
			{"01_accepted", "success", "Accepted"},
			{"02_compile_error", "compile_error", "Compilation Error"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var owenCalls atomic.Int32
				comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
					return services.CompilerResult{CompileStatus: tc.compileStatus, Verdict: tc.verdict}, nil
				}}
				ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
					if req.Stage == "owen" {
						owenCalls.Add(1)
					}
					return services.AIPredictResult{}, nil
				}}
				env, _ := setupCodeTestEnv(t, comp, ai)
				client, csrf := registerAndLogin(t, env, "policy_"+tc.name)
				_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
					"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": tc.name,
				}, map[string]string{"X-CSRF-Token": csrf})
				var subRes services.SubmitResponse
				_ = json.Unmarshal(body, &subRes)

				resp, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d (%s)", resp.StatusCode, respBody)
				}
				if owenCalls.Load() != 0 {
					t.Fatalf("expected 0 Owen calls for %s, got %d", tc.verdict, owenCalls.Load())
				}
				var out map[string]any
				_ = json.Unmarshal(respBody, &out)
				if out["analysis_status"] != "skipped" {
					t.Fatalf("expected analysis_status=skipped, got %v", out["analysis_status"])
				}
			})
		}
	})

	// 3 & 4: Definite Judge TLE / WA finalized as COMPILER/JUDGE -> Owen is NOT called
	t.Run("03_04_judge_finalized_tle_wa_skip_owen", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			verdict string
			exec    string
		}{
			{"03_judge_tle", "Time Limit Exceeded", "TIME_LIMIT_EXCEEDED"},
			{"04_judge_wa", "Wrong Answer", "WRONG_ANSWER"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var owenCalls atomic.Int32
				comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
					return services.CompilerResult{CompileStatus: "success", Verdict: tc.verdict}, nil
				}}
				ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
					if req.Stage == "owen" {
						owenCalls.Add(1)
					}
					return services.AIPredictResult{}, nil
				}}
				env, db := setupCodeTestEnv(t, comp, ai)
				client, csrf := registerAndLogin(t, env, "policy_"+tc.name)
				_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
					"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": tc.name,
				}, map[string]string{"X-CSRF-Token": csrf})
				var subRes services.SubmitResponse
				_ = json.Unmarshal(body, &subRes)

				// Simulate a definite Judge-finalized verdict
				_, err := db.Exec(`UPDATE submissions SET final_label = ?, final_label_source = 'COMPILER/JUDGE', execution_verdict = ? WHERE id = ?`, tc.exec, tc.exec, subRes.Submission.ID)
				if err != nil {
					t.Fatalf("update submission: %v", err)
				}

				resp, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d (%s)", resp.StatusCode, respBody)
				}
				if owenCalls.Load() != 0 {
					t.Fatalf("expected 0 Owen calls when Judge finalized %s, got %d", tc.exec, owenCalls.Load())
				}
			})
		}
	})

	// 5, 11, 15: 3 models agree + Owen returns unknown or invalid label -> keeps consensus & hide_model_predictions=false
	t.Run("05_11_15_unknown_and_invalid_owen_preserve_consensus", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			owenLabel string
			status    string
		}{
			{"05_unknown", "unknown", "unknown"},
			{"11_invalid_mle", "memory_limit_exceeded", "classified"},
			{"11_invalid_accepted", "accepted", "classified"},
			{"11_invalid_taxonomy", "LOGIC_WRONG_CONDITION_OR_BRANCH", "classified"},
			{"11_invalid_garbage", "not_a_real_label", "classified"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
					return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
				}}
				ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
					if req.Stage == "models" {
						return services.AIPredictResult{
							ModelPredictions: map[string]services.ModelPrediction{
								"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.8},
								"codebert":       {Available: true, Label: "wrong_answer", Confidence: 0.8},
								"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.8},
							},
						}, nil
					}
					return services.AIPredictResult{
						OwenRAG: map[string]any{
							"analysis_status":        tc.status,
							"classification_status":  tc.status,
							"primary_label":          tc.owenLabel,
							"primary_label_evidence": "Some note",
							"insufficient_evidence":  false,
							"needs_review":           false,
						},
					}, nil
				}}
				env, _ := setupCodeTestEnv(t, comp, ai)
				client, csrf := registerAndLogin(t, env, "policy_"+tc.name)
				_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
					"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": tc.name,
				}, map[string]string{"X-CSRF-Token": csrf})
				var subRes services.SubmitResponse
				_ = json.Unmarshal(body, &subRes)

				resp, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d (%s)", resp.StatusCode, respBody)
				}
				var out map[string]any
				_ = json.Unmarshal(respBody, &out)
				if out["final_label"] != "wrong_answer" || out["final_label_source"] != "CONSENSUS" {
					t.Fatalf("expected consensus preserved, got final=%v src=%v", out["final_label"], out["final_label_source"])
				}
				if out["owen_prediction"] != "unknown" {
					t.Fatalf("expected owen_prediction=unknown, got %v", out["owen_prediction"])
				}
				if out["hide_model_predictions"] == true {
					t.Fatalf("expected hide_model_predictions=false when Owen is unknown")
				}
			})
		}
	})

	// 6, 7, 8, 14: 3 models agree + Owen returns concrete 4-label -> Owen wins & hides 3 models
	t.Run("06_07_08_14_owen_concrete_overrides_consensus_and_hides_models", func(t *testing.T) {
		for _, owenLabel := range []string{"wrong_answer", "runtime_error", "time_limit_exceeded"} {
			t.Run(owenLabel, func(t *testing.T) {
				comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
					return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
				}}
				ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
					if req.Stage == "models" {
						return services.AIPredictResult{
							ModelPredictions: map[string]services.ModelPrediction{
								"astnn":          {Available: true, Label: "wrong_answer"},
								"codebert":       {Available: true, Label: "wrong_answer"},
								"codeclassifier": {Available: true, Label: "wrong_answer"},
							},
						}, nil
					}
					return services.AIPredictResult{
						OwenRAG: map[string]any{
							"analysis_status":        "classified",
							"classification_status":  "classified",
							"primary_label":          owenLabel,
							"primary_label_evidence": "Concrete evidence for " + owenLabel,
							"insufficient_evidence":  false,
							"needs_review":           false,
						},
					}, nil
				}}
				env, db := setupCodeTestEnv(t, comp, ai)
				client, csrf := registerAndLogin(t, env, "policy_ov_"+owenLabel)
				_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
					"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": "ov-" + owenLabel,
				}, map[string]string{"X-CSRF-Token": csrf})
				var subRes services.SubmitResponse
				_ = json.Unmarshal(body, &subRes)

				resp, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
				if resp.StatusCode != http.StatusOK {
					t.Fatalf("status = %d (%s)", resp.StatusCode, respBody)
				}
				var out map[string]any
				_ = json.Unmarshal(respBody, &out)
				if out["final_label"] != owenLabel || out["final_diagnostic_label"] != owenLabel || out["final_label_source"] != "OWEN" {
					t.Fatalf("expected Owen=%q, got final=%v diag=%v src=%v", owenLabel, out["final_label"], out["final_diagnostic_label"], out["final_label_source"])
				}
				if out["hide_model_predictions"] != true {
					t.Fatalf("expected hide_model_predictions=true when Owen concluded %q", owenLabel)
				}

				// Verify 3-model predictions remain intact in SQLite
				var astnn, codebert, clf string
				if err := db.QueryRow(`SELECT astnn_label, codebert_label, classifier_label FROM submissions WHERE id = ?`, subRes.Submission.ID).Scan(&astnn, &codebert, &clf); err != nil {
					t.Fatalf("query db: %v", err)
				}
				if astnn == "" || codebert == "" || clf == "" {
					t.Fatalf("3-model predictions were erased: astnn=%q codebert=%q clf=%q", astnn, codebert, clf)
				}
			})
		}
	})

	// 9: 3 models disagree + Owen returns valid label -> Owen wins
	t.Run("09_disagreed_models_owen_wins", func(t *testing.T) {
		comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "wrong_answer"},
						"codebert":       {Available: true, Label: "runtime_error"},
						"codeclassifier": {Available: true, Label: "time_limit_exceeded"},
					},
				}, nil
			}
			return services.AIPredictResult{
				OwenRAG: map[string]any{
					"analysis_status":        "classified",
					"classification_status":  "classified",
					"primary_label":          "runtime_error",
					"primary_label_evidence": "Division by zero on line 1",
					"insufficient_evidence":  false,
					"needs_review":           false,
				},
			}, nil
		}}
		env, _ := setupCodeTestEnv(t, comp, ai)
		client, csrf := registerAndLogin(t, env, "policy_disagree")
		_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": "dis-owen",
		}, map[string]string{"X-CSRF-Token": csrf})
		var subRes services.SubmitResponse
		_ = json.Unmarshal(body, &subRes)

		_, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
		var out map[string]any
		_ = json.Unmarshal(respBody, &out)
		if out["final_label"] != "runtime_error" || out["final_label_source"] != "OWEN" || out["hide_model_predictions"] != true {
			t.Fatalf("expected Owen runtime_error on disagreement, got %+v", out)
		}
	})

	// 10 & 12: Owen not run preserves existing; Owen API error preserves Judge & 3-model data
	t.Run("10_12_not_run_and_api_error_safe", func(t *testing.T) {
		comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "wrong_answer"},
						"codebert":       {Available: true, Label: "wrong_answer"},
						"codeclassifier": {Available: true, Label: "wrong_answer"},
					},
				}, nil
			}
			return services.AIPredictResult{}, services.ErrAIServiceUnavailable
		}}
		env, _ := setupCodeTestEnv(t, comp, ai)
		client, csrf := registerAndLogin(t, env, "policy_err")
		_, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": "int main() { return 0; }", "request_id": "err-owen",
		}, map[string]string{"X-CSRF-Token": csrf})
		var subRes services.SubmitResponse
		_ = json.Unmarshal(body, &subRes)

		// 12: Before Owen runs
		if subRes.Submission.OwenStatus != "NOT_RUN" || subRes.Submission.HideModelPredictions || subRes.Submission.FinalLabelSource != "CONSENSUS" {
			t.Fatalf("before Owen run unexpected: %+v", subRes.Submission)
		}

		// 10: Owen API error
		_, respBody := postJSON(t, client, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subRes.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
		var out map[string]any
		_ = json.Unmarshal(respBody, &out)
		if out["final_label"] != "wrong_answer" || out["final_label_source"] != "CONSENSUS" || out["owen_status"] != "FAILED" || out["hide_model_predictions"] == true {
			t.Fatalf("after Owen error unexpected: %+v", out)
		}
	})

	// 13: Two accounts with identical code have completely isolated Owen results
	t.Run("13_two_accounts_isolated", func(t *testing.T) {
		var callCount atomic.Int32
		comp := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
		}}
		ai := &stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "wrong_answer"},
						"codebert":       {Available: true, Label: "wrong_answer"},
						"codeclassifier": {Available: true, Label: "wrong_answer"},
					},
				}, nil
			}
			callCount.Add(1)
			return services.AIPredictResult{
				OwenRAG: map[string]any{
					"analysis_status":        "classified",
					"classification_status":  "classified",
					"primary_label":          "time_limit_exceeded",
					"primary_label_evidence": "Nested loop O(N^2)",
					"insufficient_evidence":  false,
					"needs_review":           false,
				},
			}, nil
		}}
		env, _ := setupCodeTestEnv(t, comp, ai)
		clientA, csrfA := registerAndLogin(t, env, "policy_user_a")
		clientB, csrfB := registerAndLogin(t, env, "policy_user_b")

		sameCode := "int main() { for(int i=0;i<10;i++) {} return 0; }"
		_, bodyA := postJSON(t, clientA, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": sameCode, "request_id": "same-a",
		}, map[string]string{"X-CSRF-Token": csrfA})
		_, bodyB := postJSON(t, clientB, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00001", "language": "cpp", "code": sameCode, "request_id": "same-b",
		}, map[string]string{"X-CSRF-Token": csrfB})

		var subA, subB services.SubmitResponse
		_ = json.Unmarshal(bodyA, &subA)
		_ = json.Unmarshal(bodyB, &subB)

		// Only Account A runs Owen
		postJSON(t, clientA, fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, subA.Submission.ID), map[string]any{}, map[string]string{"X-CSRF-Token": csrfA})

		// Verify Account A shows Owen & hides models; Account B keeps CONSENSUS & shows models
		respA, _ := clientA.Get(fmt.Sprintf("%s/api/submissions/%d", env.baseURL, subA.Submission.ID))
		defer respA.Body.Close()
		var wrapA struct{ Submission models.Submission }
		_ = json.NewDecoder(respA.Body).Decode(&wrapA)

		respB, _ := clientB.Get(fmt.Sprintf("%s/api/submissions/%d", env.baseURL, subB.Submission.ID))
		defer respB.Body.Close()
		var wrapB struct{ Submission models.Submission }
		_ = json.NewDecoder(respB.Body).Decode(&wrapB)

		if wrapA.Submission.FinalLabelSource != "OWEN" || !wrapA.Submission.HideModelPredictions {
			t.Fatalf("account A should have OWEN and HideModelPredictions=true: %+v", wrapA.Submission)
		}
		if wrapB.Submission.FinalLabelSource != "CONSENSUS" || wrapB.Submission.HideModelPredictions || wrapB.Submission.OwenStatus != "NOT_RUN" {
			t.Fatalf("account B should stay CONSENSUS/NOT_RUN: %+v", wrapB.Submission)
		}
	})
}
