package tests

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"testing"

	"code-analysis-backend/internal/repositories"
)

func TestSubmissionStatsCountVerifiedCompileErrors(t *testing.T) {
	env, db := setupCodeTestEnv(t, defaultWorkingCompiler(), defaultWorkingAI())
	client, _ := registerAndLogin(t, env, "stats_user")

	var userID int64
	if err := db.QueryRow(`SELECT id FROM users WHERE username = ?`, "stats_user").Scan(&userID); err != nil {
		t.Fatalf("get test user: %v", err)
	}

	insertSubmission := func(status string, compileStatus any, analysis any) int64 {
		t.Helper()
		var analysisJSON any
		if analysis != nil {
			data, err := json.Marshal(analysis)
			if err != nil {
				t.Fatalf("marshal analysis result: %v", err)
			}
			analysisJSON = string(data)
		}

		result, err := db.Exec(
			`INSERT INTO submissions (user_id, source_code, language, problem_id, status, compile_status, analysis_result)
			 VALUES (?, 'test', 'cpp', 'p00001', ?, ?, ?)`,
			userID, status, compileStatus, analysisJSON,
		)
		if err != nil {
			t.Fatalf("insert submission: %v", err)
		}
		id, err := result.LastInsertId()
		if err != nil {
			t.Fatalf("get submission id: %v", err)
		}
		return id
	}

	compilerResult := func(verdict, compilerStatus string, serviceStatus any, details map[string]any) map[string]any {
		compiler := map[string]any{"verdict": verdict, "status": compilerStatus}
		for key, value := range details {
			compiler[key] = value
		}
		result := map[string]any{"compiler": compiler}
		if serviceStatus != nil {
			result["service_status"] = map[string]any{"compiler": serviceStatus}
		}
		return result
	}

	// Historical data: the compiler returned a structured verdict, but the
	// legacy compiler-status field was incorrectly persisted as success.
	firstCompileError := insertSubmission(
		"completed",
		"success",
		compilerResult("Compilation Error", "success", nil, map[string]any{"diagnostics": []string{}}),
	)
	insertSubmission(
		"completed",
		"success",
		compilerResult("Accepted", "success", "ok", nil),
	)
	insertSubmission(
		"completed",
		"success",
		compilerResult("Wrong Answer", "success", "ok", map[string]any{"stderr": "compile-related runtime output"}),
	)
	insertSubmission(
		"completed",
		"success",
		compilerResult("Runtime Error", "success", "ok", map[string]any{"stderr": "runtime failure"}),
	)
	insertSubmission("processing", nil, nil)
	insertSubmission(
		"completed",
		"success",
		compilerResult("Unknown", "success", "ok", nil),
	)
	insertSubmission(
		"compile_error",
		"compile_error",
		compilerResult("Compile-Error", "compile_error", "ok", map[string]any{
			"diagnostics":  []string{"error one", "error two"},
			"passed_count": 0,
			"total_count":  8,
		}),
	)
	// Old denormalized fields must not turn a failed verification into a
	// verified compile error when no official verdict was returned.
	insertSubmission(
		"compile_error",
		"error",
		compilerResult("", "error", "timeout", map[string]any{"error": "compiler timed out"}),
	)

	repo := repositories.NewSubmissionRepository(db)
	assertCompileErrors := func(want int) repositories.SubmissionStats {
		t.Helper()
		stats, err := repo.StatsByUser(context.Background(), userID)
		if err != nil {
			t.Fatalf("StatsByUser(): %v", err)
		}
		if stats.CompileErrors != want {
			t.Fatalf("CompileErrors = %d, want %d (stats: %+v)", stats.CompileErrors, want, stats)
		}
		return stats
	}

	// A, B, C, D, and F: only verified structured compile-error verdicts count.
	stats := assertCompileErrors(2)
	if stats.Total != 8 {
		t.Fatalf("Total = %d, want 8", stats.Total)
	}

	// E: replacing a compiler verdict updates the count for the same submission.
	acceptedResult, err := json.Marshal(compilerResult("Accepted", "success", "ok", nil))
	if err != nil {
		t.Fatalf("marshal updated result: %v", err)
	}
	compileStatus := "success"
	if _, err := repo.UpdateResult(
		context.Background(),
		firstCompileError,
		userID,
		"completed",
		&compileStatus,
		stringPointer(string(acceptedResult)),
		nil,
		nil,
	); err != nil {
		t.Fatalf("update submission result: %v", err)
	}
	assertCompileErrors(1)

	compileErrorResult, err := json.Marshal(compilerResult("Compilation Error", "success", "ok", nil))
	if err != nil {
		t.Fatalf("marshal changed result: %v", err)
	}
	if _, err := repo.UpdateResult(
		context.Background(),
		firstCompileError,
		userID,
		"completed",
		&compileStatus,
		stringPointer(string(compileErrorResult)),
		nil,
		nil,
	); err != nil {
		t.Fatalf("restore compile-error result: %v", err)
	}
	assertCompileErrors(2)

	// G: the API response agrees with an independent database query.
	var directCount int
	if err := db.QueryRow(
		`SELECT COUNT(*)
		 FROM submissions
		 WHERE user_id = ?
		   AND LOWER(REPLACE(REPLACE(TRIM(COALESCE(
				CASE WHEN json_valid(analysis_result)
					THEN json_extract(analysis_result, '$.compiler.verdict')
				END,
				''
		   )), '_', ' '), '-', ' ')) IN ('compile error', 'compilation error')
		   AND LOWER(TRIM(COALESCE(
				CASE WHEN json_valid(analysis_result)
					THEN json_extract(analysis_result, '$.service_status.compiler')
				END,
				''
		   ))) IN ('', 'ok')`,
		userID,
	).Scan(&directCount); err != nil {
		t.Fatalf("query direct compile-error count: %v", err)
	}

	response, err := client.Get(env.baseURL + "/api/submissions/stats")
	if err != nil {
		t.Fatalf("GET /api/submissions/stats: %v", err)
	}
	defer response.Body.Close()
	var apiStats repositories.SubmissionStats
	if err := json.NewDecoder(response.Body).Decode(&apiStats); err != nil {
		t.Fatalf("decode stats response: %v", err)
	}
	if response.StatusCode != http.StatusOK {
		t.Fatalf("stats endpoint status = %d, want %d", response.StatusCode, http.StatusOK)
	}
	if apiStats.CompileErrors != directCount || apiStats.CompileErrors != 2 {
		t.Fatalf("API compile_errors = %d, direct SQL = %d; want 2", apiStats.CompileErrors, directCount)
	}
}

func stringPointer(value string) *string {
	return &value
}

func TestLabeledErrorStatsCountCurrentLabelsPerSubmission(t *testing.T) {
	env, db := setupCodeTestEnv(t, defaultWorkingCompiler(), defaultWorkingAI())
	client, _ := registerAndLogin(t, env, "labeled_stats_user")

	var userID int64
	if err := db.QueryRow(`SELECT id FROM users WHERE username = ?`, "labeled_stats_user").Scan(&userID); err != nil {
		t.Fatalf("get test user: %v", err)
	}

	result, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status, current_label, label_source, model_predictions_json)
		 VALUES (?, 'int main() { return 0; }', 'cpp', 'p00001', 'completed', 'wrong_answer', 'models', ?)`,
		userID,
		`{"astnn":{"available":true,"label":"wrong_answer"},"codebert":{"available":true,"label":"wrong answer"},"codeclassifier":{"available":true,"label":"runtime_error"}}`,
	)
	if err != nil {
		t.Fatalf("insert submission: %v", err)
	}
	submissionID, err := result.LastInsertId()
	if err != nil {
		t.Fatalf("get submission id: %v", err)
	}

	annotationRows := []struct {
		labelID        string
		evidenceSource string
		reason         string
	}{
		{"wrong_answer", "runtime_test", "Wrong result"},
		{"wrong_answer", "llm_explanation", "Same label repeated"},
		{"runtime_error", "runtime_test", "Runtime failure"},
		{"presentation_error", "runtime_test", "Formatting mismatch"},
		{"accepted", "runtime_test", "Accepted is not an error"},
	}
	for _, row := range annotationRows {
		if _, err := db.Exec(`
			INSERT INTO error_annotations (
				submission_id, label_id, line_start, line_end,
				evidence_source, confidence_note, reason
			) VALUES (?, ?, NULL, NULL, ?, '', ?)`,
			submissionID,
			row.labelID,
			row.evidenceSource,
			row.reason,
		); err != nil {
			t.Fatalf("insert annotation %s: %v", row.labelID, err)
		}
	}

	compileResult := `{"compiler":{"verdict":"Compilation Error"},"service_status":{"compiler":"ok"}}`
	if _, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status, compile_status, analysis_result, current_label, label_source)
		 VALUES (?, 'bad code', 'cpp', 'p00002', 'compile_error', 'compile_error', ?, 'compile_error', 'models')`,
		userID, compileResult,
	); err != nil {
		t.Fatalf("insert official compile-error submission: %v", err)
	}
	if _, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status, current_label, label_source)
		 VALUES (?, 'accepted code', 'cpp', 'p00005', 'completed', 'accepted', 'owen')`,
		userID,
	); err != nil {
		t.Fatalf("insert accepted submission: %v", err)
	}
	unknownResult, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status)
		 VALUES (?, 'int main() { return 0; }', 'cpp', 'p00003', 'completed')`,
		userID,
	)
	if err != nil {
		t.Fatalf("insert unclassified submission: %v", err)
	}
	unknownSubmissionID, err := unknownResult.LastInsertId()
	if err != nil {
		t.Fatalf("get unclassified submission id: %v", err)
	}
	if _, err := db.Exec(
		`INSERT INTO error_analysis_runs (submission_id, analysis_status)
		 VALUES (?, 'unknown')`,
		unknownSubmissionID,
	); err != nil {
		t.Fatalf("insert unknown AI analysis run: %v", err)
	}
	legacyCompileResult, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status, compile_status, analysis_result)
		 VALUES (?, 'int main() {', 'cpp', 'p00007', 'compile_error', 'compile_error', ?)`,
		userID,
		`{"compiler":{"verdict":"Compilation Error"}}`,
	)
	if err != nil {
		t.Fatalf("insert legacy compiler-error submission: %v", err)
	}
	legacyCompileID, err := legacyCompileResult.LastInsertId()
	if err != nil {
		t.Fatalf("get legacy compiler-error submission id: %v", err)
	}
	if _, err := db.Exec(
		`INSERT INTO error_analysis_runs (submission_id, analysis_status)
		 VALUES (?, 'unknown')`,
		legacyCompileID,
	); err != nil {
		t.Fatalf("insert compiler-error unknown analysis run: %v", err)
	}
	legacyResult, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status)
		 VALUES (?, 'int main() { return 0; }', 'cpp', 'p00004', 'completed')`,
		userID,
	)
	if err != nil {
		t.Fatalf("insert legacy submission: %v", err)
	}
	legacySubmissionID, err := legacyResult.LastInsertId()
	if err != nil {
		t.Fatalf("get legacy submission id: %v", err)
	}
	if _, err := db.Exec(`
		INSERT INTO error_annotations (submission_id, label_id, evidence_source, reason)
		VALUES (?, 'runtime_error', 'runtime_test', 'Legacy single issue')`,
		legacySubmissionID,
	); err != nil {
		t.Fatalf("insert legacy annotation: %v", err)
	}

	repo := repositories.NewSubmissionRepository(db)
	stats, err := repo.LabeledErrorStatsByUser(context.Background(), userID)
	if err != nil {
		t.Fatalf("LabeledErrorStatsByUser(): %v", err)
	}
	if stats.TotalAnnotations != 6 {
		t.Fatalf("TotalAnnotations = %d, want 6 saved annotation rows", stats.TotalAnnotations)
	}
	if stats.Counts["wrong_answer"] != 2 {
		t.Fatalf("wrong_answer = %d, want two model predictions", stats.Counts["wrong_answer"])
	}
	if stats.Counts["runtime_error"] != 2 || stats.Counts["compile_error"] != 2 ||
		stats.Counts["presentation_error"] != 0 {
		t.Fatalf("unexpected counts: %+v", stats.Counts)
	}
	if stats.Counts["accepted"] != 0 {
		t.Fatalf("unexpected accepted current label count: %d", stats.Counts["accepted"])
	}
	if stats.TotalLabeledSubmissions != 4 || stats.DistributionTotal != 7 {
		t.Fatalf("labeled/distribution totals = %d/%d, want 4/7", stats.TotalLabeledSubmissions, stats.DistributionTotal)
	}
	if math.Abs(stats.Percentages["wrong_answer"]-200.0/7) > 0.0001 ||
		math.Abs(stats.Percentages["runtime_error"]-200.0/7) > 0.0001 {
		t.Fatalf("wrong/runtime percentages = %v/%v, want two sevenths each",
			stats.Percentages["wrong_answer"], stats.Percentages["runtime_error"])
	}
	if stats.CompilationErrors != 2 {
		t.Fatalf("CompilationErrors = %d, want two compile_error submissions", stats.CompilationErrors)
	}
	if stats.UnknownAnalyses != 1 {
		t.Fatalf("UnknownAnalyses = %d, want 1", stats.UnknownAnalyses)
	}
	for _, labelID := range []string{"accepted", "compile_error", "wrong_answer", "presentation_error", "runtime_error", "time_limit_exceeded", "memory_limit_exceeded", "output_limit_exceeded", "unknown_other"} {
		if stats.Percentages[labelID] < 0 {
			t.Fatalf("%s percentage is negative: %v", labelID, stats.Percentages[labelID])
		}
	}
	if math.Abs(stats.Percentages["compile_error"]-200.0/7) > 0.0001 {
		t.Fatalf("compile_error percentage = %v, want two sevenths", stats.Percentages["compile_error"])
	}
	if math.Abs(stats.Percentages["unknown_other"]-100.0/7) > 0.0001 {
		t.Fatalf("unknown_other percentage = %v, want one seventh", stats.Percentages["unknown_other"])
	}
	percentageTotal := 0.0
	for _, percentage := range stats.Percentages {
		percentageTotal += percentage
	}
	if percentageTotal < 99.99 || percentageTotal > 100.01 {
		t.Fatalf("all category percentages sum to %v, want 100", percentageTotal)
	}

	if _, err := db.Exec(
		`UPDATE submissions
		 SET current_label = 'presentation_error', label_source = 'owen', owen_label = 'presentation_error'
		 WHERE id = ?`,
		submissionID,
	); err != nil {
		t.Fatalf("apply Owen label override: %v", err)
	}
	overriddenStats, err := repo.LabeledErrorStatsByUser(context.Background(), userID)
	if err != nil {
		t.Fatalf("LabeledErrorStatsByUser() after Owen override: %v", err)
	}
	if overriddenStats.Counts["wrong_answer"] != 0 ||
		overriddenStats.Counts["runtime_error"] != 1 ||
		overriddenStats.Counts["presentation_error"] != 1 {
		t.Fatalf("Owen override did not replace model labels: %+v", overriddenStats.Counts)
	}
	if overriddenStats.Counts["accepted"] != 0 || overriddenStats.DistributionTotal != 5 {
		t.Fatalf(
			"Owen override stats include invalid labels or duplicate counts: accepted=%d distribution=%d",
			overriddenStats.Counts["accepted"],
			overriddenStats.DistributionTotal,
		)
	}

	response, err := client.Get(env.baseURL + "/api/submissions/labeled-error-stats")
	if err != nil {
		t.Fatalf("GET labeled-error-stats: %v", err)
	}
	defer response.Body.Close()
	var apiStats repositories.LabeledErrorStats
	if err := json.NewDecoder(response.Body).Decode(&apiStats); err != nil {
		t.Fatalf("decode labeled-error-stats: %v", err)
	}
	if response.StatusCode != http.StatusOK {
		t.Fatalf("labeled-error-stats status = %d, want 200", response.StatusCode)
	}
	if apiStats.TotalAnnotations != stats.TotalAnnotations ||
		apiStats.TotalLabeledSubmissions != overriddenStats.TotalLabeledSubmissions {
		t.Fatalf("API totals = annotations %d/submissions %d, want %d/%d",
			apiStats.TotalAnnotations, apiStats.TotalLabeledSubmissions,
			stats.TotalAnnotations, overriddenStats.TotalLabeledSubmissions)
	}
	if apiStats.CompilationErrors != 2 || apiStats.UnknownAnalyses != 1 {
		t.Fatalf("API extra stats = compile %d, unknown %d; want compile 2 and unknown 1", apiStats.CompilationErrors, apiStats.UnknownAnalyses)
	}

	if _, err := db.Exec(
		`INSERT INTO submissions (user_id, source_code, language, problem_id, status, model_predictions_json)
		 VALUES (?, 'partial models', 'cpp', 'p00006', 'completed', ?)`,
		userID,
		`{"astnn":{"available":true,"label":"runtime error"},"codebert":{"available":false,"label":"wrong_answer"},"codeclassifier":{"available":true,"label":"accepted"}}`,
	); err != nil {
		t.Fatalf("insert partial model predictions: %v", err)
	}
	partialStats, err := repo.LabeledErrorStatsByUser(context.Background(), userID)
	if err != nil {
		t.Fatalf("LabeledErrorStatsByUser() with partial model results: %v", err)
	}
	if partialStats.Counts["runtime_error"] != 2 ||
		partialStats.Counts["wrong_answer"] != 0 ||
		partialStats.Counts["accepted"] != 0 {
		t.Fatalf("partial/unavailable/accepted predictions were counted incorrectly: %+v", partialStats.Counts)
	}
}
