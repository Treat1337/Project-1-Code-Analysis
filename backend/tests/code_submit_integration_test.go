package tests

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"code-analysis-backend/internal/config"
	"code-analysis-backend/internal/database"
	"code-analysis-backend/internal/handlers"
	"code-analysis-backend/internal/models"
	"code-analysis-backend/internal/repositories"
	"code-analysis-backend/internal/routes"
	"code-analysis-backend/internal/services"
	"code-analysis-backend/migrations"
)

type stubCompilerClient struct {
	fn func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error)
}

func (s stubCompilerClient) Execute(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
	return s.fn(ctx, req)
}

type stubAIClient struct {
	fn func(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error)
}

func (s stubAIClient) Predict(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
	return s.fn(ctx, req)
}

func setupCodeTestEnv(t *testing.T, comp services.CompilerClient, ai services.AIClient) (*testEnv, *sql.DB) {
	t.Helper()
	tmpDir := t.TempDir()
	dbPath := filepath.Join(tmpDir, "code_submit_test.db")

	cfg := config.Config{
		ServerHost:              "127.0.0.1",
		ServerPort:              "0",
		AppEnv:                  "test",
		SQLitePath:              dbPath,
		BackupDir:               filepath.Join(tmpDir, "backups"),
		BackupInterval:          time.Hour,
		CookieName:              "ca_session",
		CSRFCookieName:          "ca_csrf",
		CookieSecure:            false,
		CookieSameSite:          http.SameSiteLaxMode,
		SessionTTL:              24 * time.Hour,
		AllowedOrigins:          []string{"http://127.0.0.1:8000"},
		LoginRateLimitMax:       50,
		LoginRateLimitWindow:    time.Minute,
		RegisterRateLimitMax:    50,
		RegisterRateLimitWindow: time.Minute,
		MaxCodeBytes:            65536,
		PipelineVersion:         "v1",
	}

	db, err := database.OpenSQLite(dbPath)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	if err := database.Migrate(context.Background(), db, migrations.FS); err != nil {
		_ = db.Close()
		t.Fatalf("migrate: %v", err)
	}

	userRepo := repositories.NewUserRepository(db)
	sessionRepo := repositories.NewSessionRepository(db)
	submissionRepo := repositories.NewSubmissionRepository(db)
	authService := services.NewAuthService(userRepo, sessionRepo, cfg.SessionTTL, cfg.SessionTokenPepper)
	codeService := services.NewCodeService(comp, ai, submissionRepo, cfg.MaxCodeBytes, cfg.PipelineVersion)
	codeService.SetErrorAnnotationRepository(repositories.NewErrorAnnotationRepository(db))

	router := routes.NewRouter(routes.Dependencies{
		Config:            cfg,
		AuthService:       authService,
		AuthHandler:       handlers.NewAuthHandler(authService, cfg),
		HealthHandler:     handlers.NewHealthHandler(db),
		CodeHandler:       handlers.NewCodeHandler(codeService),
		SubmissionHandler: handlers.NewSubmissionHandler(codeService),
	})

	env := &testEnv{
		db:      db,
		dbPath:  dbPath,
		cfg:     cfg,
		handler: router,
		baseURL: "http://127.0.0.1:8080",
	}
	t.Cleanup(env.close)
	return env, db
}

func registerAndLogin(t *testing.T, env *testEnv, username string) (*http.Client, string) {
	t.Helper()
	client := newCookieClient(t, env.handler)

	r, b := postJSON(t, client, env.baseURL+"/api/auth/register", map[string]string{
		"username": username,
		"password": "Password123",
	}, nil)
	if r.StatusCode != http.StatusCreated {
		t.Fatalf("register %s: %d (%s)", username, r.StatusCode, string(b))
	}

	r, b = postJSON(t, client, env.baseURL+"/api/auth/login", map[string]string{
		"username": username,
		"password": "Password123",
	}, nil)
	if r.StatusCode != http.StatusOK {
		t.Fatalf("login %s: %d (%s)", username, r.StatusCode, string(b))
	}

	var payload struct {
		CSRFToken string `json:"csrf_token"`
	}
	if err := json.Unmarshal(b, &payload); err != nil {
		t.Fatalf("unmarshal login: %v", err)
	}
	return client, payload.CSRFToken
}

func defaultWorkingCompiler() services.CompilerClient {
	return stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{
				Stdout:             "42\n",
				Stderr:             "",
				ExitCode:           0,
				CompileDiagnostics: []string{},
				CompileStatus:      "success",
				ExecutionTimeMs:    12,
				ExecutionStatus:    "Accepted",
				Verdict:            "Accepted",
				PassedCount:        2,
				TotalCount:         2,
			}, nil
		},
	}
}

func defaultWorkingAI() services.AIClient {
	return stubAIClient{
		fn: func(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			if req.Stage == "models" {
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "accepted"},
						"codebert":       {Available: true, Label: "accepted"},
						"codeclassifier": {Available: true, Label: "accepted"},
					},
					ModelVersion: map[string]string{
						"astnn": "astnn-test", "codebert": "codebert-test", "codeclassifier": "classifier-test",
					},
					PipelineVersion: "three-model-labeling-v1",
				}, nil
			}
			return services.AIPredictResult{
				OwenRAG: map[string]any{
					"pipeline_version":         "owen-rag-v1",
					"analysis_status":          "no_error",
					"is_verified_ground_truth": false,
					"labels":                   []any{},
				},
				ModelVersion:    map[string]string{"owen": "qwen3.5:4b", "taxonomy": "v1.0.0"},
				PipelineVersion: "owen-rag-v1",
				AnalysisTimeMs:  35,
			}, nil
		},
	}
}

func TestRunAndSubmitWorkflows(t *testing.T) {
	env, db := setupCodeTestEnv(t, defaultWorkingCompiler(), defaultWorkingAI())

	// 1. Run & Submit without login -> 401
	anonClient := newCookieClient(t, env.handler)
	r, _ := postJSON(t, anonClient, env.baseURL+"/api/code/run", map[string]any{
		"problem_id": "p00000",
		"language":   "cpp",
		"code":       "int main(){return 0;}",
	}, nil)
	if r.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauthenticated run, got %d", r.StatusCode)
	}

	r, _ = postJSON(t, anonClient, env.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00000",
		"language":   "cpp",
		"code":       "int main(){return 0;}",
	}, nil)
	if r.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 on unauthenticated submit, got %d", r.StatusCode)
	}

	// 2. Login as user1
	client1, csrf1 := registerAndLogin(t, env, "user1")

	// 3. Authenticated Run -> 200 and MUST NOT create any row in submissions
	r, b := postJSON(t, client1, env.baseURL+"/api/code/run", map[string]any{
		"problem_id":   "p00000",
		"language":     "cpp",
		"code":         "#include <iostream>\nint main(){ std::cout << 42; return 0; }",
		"custom_input": "",
	}, map[string]string{"X-CSRF-Token": csrf1})
	if r.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on run, got %d (%s)", r.StatusCode, string(b))
	}

	var subCount int
	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&subCount); err != nil {
		t.Fatalf("count submissions: %v", err)
	}
	if subCount != 0 {
		t.Fatalf("expected 0 submissions after Run, got %d", subCount)
	}

	// 4. Authenticated Submit twice -> creates 2 separate rows, never overwrites
	var firstSubID int64
	for i := 1; i <= 2; i++ {
		r, b = postJSON(t, client1, env.baseURL+"/api/code/submit", map[string]any{
			"problem_id": "p00000",
			"language":   "cpp",
			"code":       fmt.Sprintf("#include <iostream>\nint main(){ std::cout << %d; return 0; }", i),
		}, map[string]string{"X-CSRF-Token": csrf1})
		if r.StatusCode != http.StatusCreated {
			t.Fatalf("submit #%d: expected 201, got %d (%s)", i, r.StatusCode, string(b))
		}
		var resp services.SubmitResponse
		if err := json.Unmarshal(b, &resp); err != nil {
			t.Fatalf("unmarshal submit #%d: %v", i, err)
		}
		if i == 1 {
			firstSubID = resp.Submission.ID
		}
		if resp.Analysis.ServiceStatus.Compiler != "ok" || resp.Analysis.ServiceStatus.AI != "skipped" {
			t.Fatalf("unexpected service status after Accepted verdict: %+v", resp.Analysis.ServiceStatus)
		}
	}

	if err := db.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&subCount); err != nil {
		t.Fatalf("count submissions: %v", err)
	}
	if subCount != 2 {
		t.Fatalf("expected 2 separate submission rows, got %d", subCount)
	}

	// 5. List submissions with pagination & status filter
	listResp, err := client1.Get(env.baseURL + "/api/submissions?page=1&limit=1&status=completed")
	if err != nil {
		t.Fatalf("GET /api/submissions: %v", err)
	}
	var listBody struct {
		Submissions []json.RawMessage `json:"submissions"`
		Total       int               `json:"total"`
	}
	_ = json.NewDecoder(listResp.Body).Decode(&listBody)
	listResp.Body.Close()
	if listResp.StatusCode != http.StatusOK || listBody.Total != 2 || len(listBody.Submissions) != 1 {
		t.Fatalf("unexpected paginated list: status=%d total=%d len=%d", listResp.StatusCode, listBody.Total, len(listBody.Submissions))
	}

	// 6. Another user cannot access or delete user1's submission
	client2, csrf2 := registerAndLogin(t, env, "user2")
	otherGet, err := client2.Get(fmt.Sprintf("%s/api/submissions/%d", env.baseURL, firstSubID))
	if err != nil {
		t.Fatalf("user2 GET submission: %v", err)
	}
	otherGet.Body.Close()
	if otherGet.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 when accessing another user's submission, got %d", otherGet.StatusCode)
	}

	delReq, _ := http.NewRequest(http.MethodDelete, fmt.Sprintf("%s/api/submissions/%d", env.baseURL, firstSubID), nil)
	delReq.Header.Set("X-CSRF-Token", csrf2)
	otherDel, err := client2.Do(delReq)
	if err != nil {
		t.Fatalf("user2 DELETE submission: %v", err)
	}
	otherDel.Body.Close()
	if otherDel.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 when deleting another user's submission, got %d", otherDel.StatusCode)
	}

	// 7. Submission stats endpoint returns verified counts
	statsResp, err := client1.Get(env.baseURL + "/api/submissions/stats")
	if err != nil {
		t.Fatalf("GET /api/submissions/stats: %v", err)
	}
	var statsBody repositories.SubmissionStats
	_ = json.NewDecoder(statsResp.Body).Decode(&statsBody)
	statsResp.Body.Close()
	if statsResp.StatusCode != http.StatusOK || statsBody.Total != 2 || statsBody.Accepted != 2 {
		t.Fatalf("unexpected stats: status=%d body=%+v", statsResp.StatusCode, statsBody)
	}

	// 8. Change password and login with new password
	r, b = postJSON(t, client1, env.baseURL+"/api/auth/change-password", map[string]string{
		"current_password": "Password123",
		"new_password":     "NewStrongPass456",
	}, map[string]string{"X-CSRF-Token": csrf1})
	if r.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on change-password, got %d (%s)", r.StatusCode, string(b))
	}

	r, _ = postJSON(t, newCookieClient(t, env.handler), env.baseURL+"/api/auth/login", map[string]string{
		"username": "user1",
		"password": "NewStrongPass456",
	}, nil)
	if r.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 logging in with new password, got %d", r.StatusCode)
	}

	// 9. Submit idempotency: duplicate request_id returns existing submission without creating a duplicate row
	idemReq := map[string]any{
		"problem_id": "p00000",
		"language":   "cpp",
		"code":       "int main(){ return 0; }",
		"request_id": "req-idem-001",
	}
	r1, b1 := postJSON(t, client1, env.baseURL+"/api/code/submit", idemReq, map[string]string{"X-CSRF-Token": csrf1})
	r2, b2 := postJSON(t, client1, env.baseURL+"/api/code/submit", idemReq, map[string]string{"X-CSRF-Token": csrf1})
	if r1.StatusCode != http.StatusCreated || r2.StatusCode != http.StatusCreated {
		t.Fatalf("idempotency submits failed: %d / %d", r1.StatusCode, r2.StatusCode)
	}
	var sr1, sr2 services.SubmitResponse
	_ = json.Unmarshal(b1, &sr1)
	_ = json.Unmarshal(b2, &sr2)
	if sr1.Submission.ID != sr2.Submission.ID {
		t.Fatalf("expected identical submission ID for duplicate request_id, got %d vs %d", sr1.Submission.ID, sr2.Submission.ID)
	}
}

func TestTwoStageLabelsPersistAndOwenOverridesAtomically(t *testing.T) {
	var owenRuns int
	ai := stubAIClient{
		fn: func(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			switch req.Stage {
			case "models":
				return services.AIPredictResult{
					ModelPredictions: map[string]services.ModelPrediction{
						"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.51},
						"codebert":       {Available: true, Label: "wrong_answer", Confidence: 0.99},
						"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.62},
					},
					ModelVersion: map[string]string{
						"astnn": "astnn-test", "codebert": "codebert-test", "codeclassifier": "classifier-test",
					},
				}, nil
			case "owen":
				owenRuns++
				label := "runtime_error"
				if owenRuns == 3 {
					label = "not_a_canonical_label"
				}
				if owenRuns == 4 {
					return services.AIPredictResult{}, fmt.Errorf("%w: test timeout", services.ErrAIServiceTimeout)
				}
				return services.AIPredictResult{
					OwenRAG: map[string]any{
						"analysis_status":        "classified",
						"classification_status":  "classified",
						"primary_label":          label,
						"primary_label_evidence": "Owen evidence from the source and execution context.",
						"insufficient_evidence":  false,
						"needs_review":           false,
						"error_annotations": []any{
							map[string]any{
								"label_id":        "runtime_error",
								"line_start":      float64(1),
								"line_end":        float64(1),
								"evidence_source": "runtime_test",
								"reason":          "The execution fails on this line.",
							},
						},
					},
					ModelVersion:    map[string]string{"owen": "owen-test"},
					PipelineVersion: "owen-rag-test",
				}, nil
			default:
				t.Fatalf("unexpected AI stage %q", req.Stage)
				return services.AIPredictResult{}, nil
			}
		},
	}
	waCompiler := stubCompilerClient{
		fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{
				CompileStatus: "success",
				Verdict:       "Wrong Answer",
				Stdout:        "wrong",
				PassedCount:   0,
				TotalCount:    1,
			}, nil
		},
	}
	env, db := setupCodeTestEnv(t, waCompiler, ai)
	client, csrf := registerAndLogin(t, env, "two_stage_user")

	response, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main() { return 0; }",
	}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusCreated {
		t.Fatalf("submit status = %d (%s), want 201", response.StatusCode, body)
	}
	var submitted services.SubmitResponse
	if err := json.Unmarshal(body, &submitted); err != nil {
		t.Fatalf("decode submit: %v", err)
	}
	if submitted.Submission.CurrentLabel != "wrong_answer" || submitted.Submission.LabelSource != "models" {
		t.Fatalf("initial model label = %q from %q, want wrong_answer from models",
			submitted.Submission.CurrentLabel, submitted.Submission.LabelSource)
	}
	if submitted.Submission.Status != "completed" ||
		submitted.Analysis.Compiler.Verdict != "Wrong Answer" {
		t.Fatalf("model label changed the official compiler result: %+v", submitted)
	}
	var savedPredictions map[string]services.ModelPrediction
	if err := json.Unmarshal(submitted.Submission.ModelPredictions, &savedPredictions); err != nil {
		t.Fatalf("decode saved model predictions: %v", err)
	}
	if len(savedPredictions) != 3 {
		t.Fatalf("saved %d model predictions, want all 3", len(savedPredictions))
	}

	analysisURL := fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, submitted.Submission.ID)
	response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusOK {
		t.Fatalf("Owen analysis status = %d (%s), want 200", response.StatusCode, body)
	}
	var firstAnalysis map[string]any
	if err := json.Unmarshal(body, &firstAnalysis); err != nil {
		t.Fatalf("decode first Owen result: %v", err)
	}
	if firstAnalysis["current_label"] != "runtime_error" || firstAnalysis["label_source"] != "owen" {
		t.Fatalf("Owen did not replace the current label: %+v", firstAnalysis)
	}

	response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusOK {
		t.Fatalf("same-label Owen analysis status = %d (%s), want 200", response.StatusCode, body)
	}
	if err := json.Unmarshal(body, &firstAnalysis); err != nil {
		t.Fatalf("decode same-label Owen result: %v", err)
	}
	if firstAnalysis["current_label"] != "runtime_error" || firstAnalysis["label_source"] != "owen" {
		t.Fatalf("same-label Owen result changed the primary label: %+v", firstAnalysis)
	}

	response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusOK {
		t.Fatalf("invalid Owen analysis status = %d (%s), want 200", response.StatusCode, body)
	}
	if err := json.Unmarshal(body, &firstAnalysis); err != nil {
		t.Fatalf("decode invalid Owen result: %v", err)
	}
	if firstAnalysis["analysis_status"] != "unknown" {
		t.Fatalf("invalid Owen label status = %v, want unknown", firstAnalysis["analysis_status"])
	}
	response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusOK {
		t.Fatalf("Owen timeout fallback status = %d (%s), want 200", response.StatusCode, body)
	}
	if err := json.Unmarshal(body, &firstAnalysis); err != nil {
		t.Fatalf("decode Owen timeout fallback: %v", err)
	}
	if firstAnalysis["current_label"] != "runtime_error" || firstAnalysis["label_source"] != "owen" {
		t.Fatalf("Owen timeout discarded the last valid label: %+v", firstAnalysis)
	}

	userID := submitted.Submission.UserID
	subRepo := repositories.NewSubmissionRepository(db)
	compileStatus := "success"
	analysisResult := `{"compiler":{"verdict":"Accepted"}}`
	predictionJSON := string(submitted.Submission.ModelPredictions)
	late, err := subRepo.UpdateResultWithLabels(
		context.Background(), submitted.Submission.ID, userID, "completed",
		&compileStatus, &analysisResult, nil, nil, &predictionJSON, "wrong_answer", "models",
	)
	if err != nil {
		t.Fatalf("apply late model result: %v", err)
	}
	if late.CurrentLabel != "runtime_error" || late.LabelSource != "owen" {
		t.Fatalf("late model result overwrote Owen: current=%q source=%q", late.CurrentLabel, late.LabelSource)
	}
	if late.OwenLabel != "runtime_error" {
		t.Fatalf("persisted Owen label = %q, want runtime_error", late.OwenLabel)
	}
	if err := json.Unmarshal(late.ModelPredictions, &savedPredictions); err != nil {
		t.Fatalf("decode model predictions after late update: %v", err)
	}
	if len(savedPredictions) != 3 {
		t.Fatalf("late result discarded original model predictions: %+v", savedPredictions)
	}

	annotations, err := repositories.NewErrorAnnotationRepository(db).ListForSubmission(
		context.Background(), submitted.Submission.ID, userID,
	)
	if err != nil {
		t.Fatalf("list annotations: %v", err)
	}
	if len(annotations) != 1 || annotations[0].LabelID != "runtime_error" {
		t.Fatalf("invalid Owen result changed annotations: %+v", annotations)
	}

	stats, err := subRepo.LabeledErrorStatsByUser(context.Background(), userID)
	if err != nil {
		t.Fatalf("load current-label stats: %v", err)
	}
	if stats.Counts["runtime_error"] != 1 || stats.Counts["wrong_answer"] != 0 ||
		stats.TotalLabeledSubmissions != 1 {
		t.Fatalf("stats counted replaced labels as separate results: %+v", stats)
	}

	otherClient, otherCSRF := registerAndLogin(t, env, "other_two_stage_user")
	response, _ = postJSON(t, otherClient, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": otherCSRF})
	if response.StatusCode != http.StatusNotFound {
		t.Fatalf("non-owner Owen analysis status = %d, want 404", response.StatusCode)
	}

	annotationRepo := repositories.NewErrorAnnotationRepository(db)
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for i := 0; i < cap(errCh); i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			label := "runtime_error"
			if i%2 == 1 {
				label = "wrong_answer"
			}
			report := fmt.Sprintf(
				`{"classification_status":"classified","primary_label":%q}`,
				label,
			)
			errCh <- annotationRepo.ApplyOwenResult(
				context.Background(),
				submitted.Submission.ID,
				userID,
				"completed",
				"owen-test",
				"v1",
				label,
				"",
				"",
				report,
				[]models.ErrorAnnotation{{
					LabelID:        label,
					EvidenceSource: "compiler",
					Reason:         "Concurrent integration test",
				}},
			)
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatalf("concurrent Owen update failed: %v", err)
		}
	}

	concurrentSubmission, err := subRepo.GetByIDForUser(
		context.Background(), submitted.Submission.ID, userID,
	)
	if err != nil {
		t.Fatalf("load submission after concurrent Owen updates: %v", err)
	}
	concurrentAnnotations, err := annotationRepo.ListForSubmission(
		context.Background(), submitted.Submission.ID, userID,
	)
	if err != nil {
		t.Fatalf("load annotations after concurrent Owen updates: %v", err)
	}
	if len(concurrentAnnotations) != 1 || concurrentAnnotations[0].LabelID != concurrentSubmission.CurrentLabel {
		t.Fatalf(
			"concurrent Owen result is inconsistent: current=%q annotations=%+v",
			concurrentSubmission.CurrentLabel,
			concurrentAnnotations,
		)
	}
	var concurrentReport map[string]any
	if err := json.Unmarshal(concurrentSubmission.OwenResult, &concurrentReport); err != nil {
		t.Fatalf("decode concurrent Owen report: %v", err)
	}
	if concurrentReport["primary_label"] != concurrentSubmission.CurrentLabel {
		t.Fatalf(
			"concurrent Owen report label %v does not match current label %q",
			concurrentReport["primary_label"],
			concurrentSubmission.CurrentLabel,
		)
	}
}

func TestOwenFallbackUsesRunnerVerdictForFiveFailureKinds(t *testing.T) {
	cases := []struct {
		name       string
		code       string
		verdict    string
		compile    string
		stderr     string
		exitCode   int
		stdout     string
		expected   string
		testStatus string
		wantLabel  string
	}{
		{
			name: "missing semicolon", code: "case_syntax; int main() { return 0 }",
			verdict: "Compilation Error", compile: "compile_error",
			stderr: "main.cpp:1: error: expected ';' before '}'", exitCode: 1,
			wantLabel: "compile_error",
		},
		{
			name: "undeclared identifier", code: "case_undeclared; int main() { return missing; }",
			verdict: "Compilation Error", compile: "compile_error",
			stderr: "main.cpp:1: error: 'missing' was not declared in this scope", exitCode: 1,
			wantLabel: "compile_error",
		},
		{
			name: "wrong answer", code: "case_wrong_answer; int main() { return 0; }",
			verdict: "Wrong Answer", compile: "success",
			stdout: "2\n", expected: "3\n", testStatus: "WRONG_ANSWER",
			wantLabel: "wrong_answer",
		},
		{
			name: "runtime error", code: "case_runtime; int main() { return 0; }",
			compile: "success", exitCode: 139,
			stderr: "program terminated with SIGSEGV", wantLabel: "runtime_error",
		},
		{
			name: "time limit", code: "case_timeout; int main() { while (1) {} }",
			verdict: "Time Limit Exceeded", compile: "success",
			wantLabel: "time_limit_exceeded",
		},
	}

	compiler := stubCompilerClient{fn: func(_ context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
		for _, testCase := range cases {
			if !strings.Contains(req.Code, testCase.code[:strings.Index(testCase.code, ";")]) {
				continue
			}
			result := services.CompilerResult{
				CompileStatus:   testCase.compile,
				Verdict:         testCase.verdict,
				ExecutionStatus: testCase.verdict,
				Stderr:          testCase.stderr,
				ExitCode:        testCase.exitCode,
				Stdout:          testCase.stdout,
			}
			if testCase.compile == "compile_error" && testCase.stderr != "" {
				result.CompileDiagnostics = []string{testCase.stderr}
			}
			if testCase.testStatus != "" {
				result.Tests = []services.CompilerTestCaseResult{{
					Case: 1, Status: testCase.testStatus,
					Stdout: testCase.stdout, ExpectedStdout: testCase.expected,
				}}
			}
			return result, nil
		}
		return services.CompilerResult{}, fmt.Errorf("unexpected test program")
	}}
	ai := stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
		if req.Stage == "models" {
			return services.AIPredictResult{
				ModelPredictions: map[string]services.ModelPrediction{
					"astnn":          {Available: false, Reason: "not loaded"},
					"codebert":       {Available: false, Reason: "not loaded"},
					"codeclassifier": {Available: false, Reason: "not loaded"},
				},
			}, nil
		}
		if req.Stage != "owen" {
			return services.AIPredictResult{}, fmt.Errorf("unexpected AI stage %q", req.Stage)
		}
		if req.SubmissionVerdict != "Compilation Error" && req.SubmissionVerdict != "compile_error" && len(req.ModelPredictions) != 3 {
			t.Errorf("Owen request received %d model predictions, want 3 (verdict=%q)", len(req.ModelPredictions), req.SubmissionVerdict)
		}
		if req.SubmissionVerdict == "" {
			t.Errorf("Owen request omitted the runner submission verdict")
		}
		if req.SubmissionVerdict == "Wrong Answer" &&
			(req.Stdout != "2\n" || req.ExpectedStdout != "3\n" || req.OutputDiff == "") {
			t.Errorf("Owen request lost output comparison evidence: %+v", req)
		}
		return services.AIPredictResult{
			OwenRAG: map[string]any{
				"analysis_status":        "unknown",
				"classification_status":  "unknown",
				"primary_label":          nil,
				"primary_label_evidence": "",
				"insufficient_evidence":  true,
				"needs_review":           true,
				"labels": []any{map[string]any{
					"label_id": "UNKNOWN_OR_INSUFFICIENT_INFO",
					"evidence": "LLM response lacked evidence",
				}},
			},
		}, nil
	}}
	env, _ := setupCodeTestEnv(t, compiler, ai)
	client, csrf := registerAndLogin(t, env, "runner_fallback_user")

	for _, testCase := range cases {
		t.Run(testCase.name, func(t *testing.T) {
			response, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
				"problem_id": "p00001",
				"language":   "cpp",
				"code":       testCase.code,
			}, map[string]string{"X-CSRF-Token": csrf})
			if response.StatusCode != http.StatusCreated {
				t.Fatalf("submit status = %d (%s), want 201", response.StatusCode, body)
			}
			var submitted services.SubmitResponse
			if err := json.Unmarshal(body, &submitted); err != nil {
				t.Fatalf("decode submit: %v", err)
			}

			analysisURL := fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, submitted.Submission.ID)
			response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
			if response.StatusCode != http.StatusOK {
				t.Fatalf("AI Analysis status = %d (%s), want fallback response 200", response.StatusCode, body)
			}
			var result map[string]any
			if err := json.Unmarshal(body, &result); err != nil {
				t.Fatalf("decode analysis result: %v", err)
			}
			if result["current_label"] != testCase.wantLabel || result["label_source"] != "" {
				t.Fatalf(
					"fallback label = %v from %v, want %s from runner",
					result["current_label"], result["label_source"], testCase.wantLabel,
				)
			}
		})
	}

	userID := int64(0)
	if err := env.db.QueryRow(`SELECT id FROM users WHERE username = ?`, "runner_fallback_user").Scan(&userID); err != nil {
		t.Fatalf("get test user: %v", err)
	}
	stats, err := repositories.NewSubmissionRepository(env.db).LabeledErrorStatsByUser(context.Background(), userID)
	if err != nil {
		t.Fatalf("load fallback statistics: %v", err)
	}
	if stats.Counts["compile_error"] != 2 || stats.Counts["wrong_answer"] != 1 ||
		stats.Counts["runtime_error"] != 1 || stats.Counts["time_limit_exceeded"] != 1 ||
		stats.UnknownAnalyses != 0 {
		t.Fatalf("runner fallback labels were lost or counted as unknown: %+v", stats)
	}
}

func TestOwenCompileLabelDoesNotCreateDuplicateAnnotationCard(t *testing.T) {
	compiler := stubCompilerClient{fn: func(_ context.Context, _ services.CompilerRequest) (services.CompilerResult, error) {
		diagnostic := "main.cpp:1: error: expected ';' before '}'"
		return services.CompilerResult{
			CompileStatus:      "compile_error",
			Verdict:            "Compilation Error",
			CompileDiagnostics: []string{diagnostic},
			Stderr:             diagnostic,
			ExitCode:           1,
		}, nil
	}}
	ai := stubAIClient{fn: func(_ context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
		if req.Stage == "models" {
			return services.AIPredictResult{ModelPredictions: map[string]services.ModelPrediction{
				"astnn": {}, "codebert": {}, "codeclassifier": {},
			}}, nil
		}
		return services.AIPredictResult{
			OwenRAG: map[string]any{
				"analysis_status":        "classified",
				"classification_status":  "classified",
				"primary_label":          "SYNTAX_ERROR",
				"primary_label_evidence": "The compiler reports a missing semicolon.",
				"insufficient_evidence":  false,
				"needs_review":           false,
				"error_annotations": []any{map[string]any{
					"label_id":        "SYNTAX_ERROR",
					"line_start":      float64(1),
					"line_end":        float64(1),
					"evidence_source": "compiler_diagnostic",
					"reason":          "The compiler diagnostic points to this line.",
				}},
			},
		}, nil
	}}
	env, _ := setupCodeTestEnv(t, compiler, ai)
	client, csrf := registerAndLogin(t, env, "compile_annotation_user")

	response, body := postJSON(t, client, env.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main() { return 0 }",
	}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusCreated {
		t.Fatalf("submit status = %d (%s), want 201", response.StatusCode, body)
	}
	var submitted services.SubmitResponse
	if err := json.Unmarshal(body, &submitted); err != nil {
		t.Fatalf("decode submit: %v", err)
	}

	analysisURL := fmt.Sprintf("%s/api/submissions/%d/ai-analysis", env.baseURL, submitted.Submission.ID)
	response, body = postJSON(t, client, analysisURL, map[string]any{}, map[string]string{"X-CSRF-Token": csrf})
	if response.StatusCode != http.StatusOK {
		t.Fatalf("AI Analysis status = %d (%s), want 200", response.StatusCode, body)
	}
	var analysis map[string]any
	if err := json.Unmarshal(body, &analysis); err != nil {
		t.Fatalf("decode analysis: %v", err)
	}
	if analysis["current_label"] != "compile_error" || analysis["final_label_source"] != "COMPILER/JUDGE" {
		t.Fatalf("expected compile_error owned by COMPILER/JUDGE, got: %+v", analysis)
	}
	if analysis["owen_analysis_status"] != "SKIPPED" {
		t.Fatalf("expected Owen analysis skipped for compile_error under Verdict-First v2, got: %+v", analysis)
	}
	annotations, ok := analysis["error_annotations"].([]any)
	if ok && len(annotations) != 0 {
		t.Fatalf("compile error produced duplicate annotation cards: %+v", analysis["error_annotations"])
	}
}

func TestSubmitCompileErrorAIServiceFailureTimeoutAndDBError(t *testing.T) {
	// Case A: Compile Error -> submission is saved with compile_status='compile_error'
	compileErrComp := stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{
				Stderr:             "main.cpp:2:5: error: expected ';' before 'return'",
				ExitCode:           1,
				CompileDiagnostics: []string{"main.cpp:2:5: error: expected ';' before 'return'"},
				CompileStatus:      "compile_error",
				ExecutionTimeMs:    5,
				ExecutionStatus:    "Compilation Error",
				Verdict:            "Compilation Error",
			}, nil
		},
	}
	envA, _ := setupCodeTestEnv(t, compileErrComp, defaultWorkingAI())
	cA, csrfA := registerAndLogin(t, envA, "compile_user")

	r, b := postJSON(t, cA, envA.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){ return 0 }",
	}, map[string]string{"X-CSRF-Token": csrfA})
	if r.StatusCode != http.StatusCreated {
		t.Fatalf("expected 201 on compile error submit, got %d (%s)", r.StatusCode, string(b))
	}
	var respA services.SubmitResponse
	_ = json.Unmarshal(b, &respA)
	if respA.Submission.Status != "compile_error" || respA.Submission.CompileStatus == nil || *respA.Submission.CompileStatus != "compile_error" {
		t.Fatalf("expected compile_error status persisted, got %+v", respA.Submission)
	}

	// Case B: Model-labeling failure must not fail the compiler submission.
	aiCalled := false
	failingAI := stubAIClient{
		fn: func(ctx context.Context, req services.AIPredictRequest) (services.AIPredictResult, error) {
			aiCalled = true
			return services.AIPredictResult{}, fmt.Errorf("%w: connection refused", services.ErrAIServiceUnavailable)
		},
	}
	waCompB := stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{CompileStatus: "success", Verdict: "Wrong Answer"}, nil
		},
	}
	envB, dbB := setupCodeTestEnv(t, waCompB, failingAI)
	cB, csrfB := registerAndLogin(t, envB, "ai_fail_user")

	r, b = postJSON(t, cB, envB.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){ return 0; }",
	}, map[string]string{"X-CSRF-Token": csrfB})
	if r.StatusCode != http.StatusCreated {
		t.Fatalf("expected 201 on submit, got %d (%s)", r.StatusCode, string(b))
	}
	if !aiCalled {
		t.Fatalf("Submit must run the initial model-labeling stage")
	}
	var respB services.SubmitResponse
	_ = json.Unmarshal(b, &respB)
	if respB.Submission.Status != "completed" || respB.Analysis.ServiceStatus.AI != "unavailable" {
		t.Fatalf("expected completed submission + unavailable model status, got sub=%s ai=%s", respB.Submission.Status, respB.Analysis.ServiceStatus.AI)
	}
	var countB int
	_ = dbB.QueryRow(`SELECT COUNT(1) FROM submissions`).Scan(&countB)
	if countB != 1 {
		t.Fatalf("expected submission preserved, got %d", countB)
	}

	// Case C: Compiler Timeout on Run -> 504 Gateway Timeout; on Submit -> saved with compiler='timeout' & status='failed'
	timeoutComp := stubCompilerClient{
		fn: func(ctx context.Context, req services.CompilerRequest) (services.CompilerResult, error) {
			return services.CompilerResult{}, fmt.Errorf("%w: exceeded 15s", services.ErrCompilerTimeout)
		},
	}
	envC, _ := setupCodeTestEnv(t, timeoutComp, defaultWorkingAI())
	cC, csrfC := registerAndLogin(t, envC, "timeout_user")

	r, _ = postJSON(t, cC, envC.baseURL+"/api/code/run", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){ while(true){} }",
	}, map[string]string{"X-CSRF-Token": csrfC})
	if r.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 on compiler timeout during Run, got %d", r.StatusCode)
	}

	r, b = postJSON(t, cC, envC.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){ while(true){} }",
	}, map[string]string{"X-CSRF-Token": csrfC})
	if r.StatusCode != http.StatusCreated {
		t.Fatalf("expected 201 on compiler timeout during Submit, got %d", r.StatusCode)
	}
	var respC services.SubmitResponse
	_ = json.Unmarshal(b, &respC)
	if respC.Analysis.ServiceStatus.Compiler != "timeout" || respC.Submission.Status != "failed" {
		t.Fatalf("expected compiler=timeout & failed, got status=%s compiler=%s", respC.Submission.Status, respC.Analysis.ServiceStatus.Compiler)
	}

	// Case D: Database error during Submit -> 500 Internal Server Error
	envD, dbD := setupCodeTestEnv(t, defaultWorkingCompiler(), defaultWorkingAI())
	cD, csrfD := registerAndLogin(t, envD, "dberr_user")
	// Drop submissions table to simulate a database error during Submit
	if _, err := dbD.Exec(`DROP TABLE submissions;`); err != nil {
		t.Fatalf("drop submissions: %v", err)
	}
	r, b = postJSON(t, cD, envD.baseURL+"/api/code/submit", map[string]any{
		"problem_id": "p00001",
		"language":   "cpp",
		"code":       "int main(){ return 0; }",
	}, map[string]string{"X-CSRF-Token": csrfD})
	if r.StatusCode != http.StatusInternalServerError {
		t.Fatalf("expected 500 on DB error, got %d (%s)", r.StatusCode, string(b))
	}
	if !bytes.Contains(b, []byte("failed to process submission")) {
		t.Fatalf("unexpected error body: %s", string(b))
	}
	if strings.Contains(string(b), "DROP TABLE") {
		t.Fatalf("leaked internal SQL error: %s", string(b))
	}
}

// Keep unused import check happy if errors is used
var _ = errors.New
