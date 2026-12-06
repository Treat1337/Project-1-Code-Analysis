package services

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestHTTPCompilerClientCompileStatusUsesStructuredVerdict(t *testing.T) {
	tests := []struct {
		verdict       string
		compileStatus string
	}{
		{verdict: "Compilation Error", compileStatus: "compile_error"},
		{verdict: "Compile Error", compileStatus: "compile_error"},
		{verdict: "compile_error", compileStatus: "compile_error"},
		{verdict: "Compilation-Error", compileStatus: "compile_error"},
		{verdict: "Accepted", compileStatus: "success"},
		{verdict: "Presentation Error", compileStatus: "success"},
		{verdict: "Wrong Answer", compileStatus: "success"},
		{verdict: "Runtime Error", compileStatus: "success"},
		{verdict: "Unknown", compileStatus: "success"},
	}

	for _, tt := range tests {
		t.Run(tt.verdict, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				fmt.Fprintf(w, `{"verdict":%q,"stderr":"compiler output"}`, tt.verdict)
			}))
			defer server.Close()

			client := NewHTTPCompilerClient(server.URL, "/run", time.Second)
			result, err := client.Execute(context.Background(), CompilerRequest{})
			if err != nil {
				t.Fatalf("Execute() error = %v", err)
			}
			if result.CompileStatus != tt.compileStatus {
				t.Fatalf("CompileStatus = %q, want %q", result.CompileStatus, tt.compileStatus)
			}
			if result.Verdict != tt.verdict {
				t.Fatalf("Verdict = %q, want %q", result.Verdict, tt.verdict)
			}
		})
	}
}
