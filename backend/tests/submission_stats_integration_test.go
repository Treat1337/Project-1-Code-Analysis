package tests

import (
	"context"
	"encoding/json"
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
