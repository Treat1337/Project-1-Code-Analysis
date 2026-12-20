package services

import "testing"

func TestDeterministicResponsibilityTable(t *testing.T) {
	cases := []struct {
		name         string
		verdict      string
		compileStat  string
		judgeStat    string
		wantExec     string
		wantRunAI    bool
		wantRunOwen  bool
		wantSrc      string
	}{
		{"accepted", "Accepted", "success", "completed", "ACCEPTED", false, false, "judge"},
		{"compile_error", "Compilation Error", "compile_error", "completed", "COMPILATION_ERROR", false, false, "compiler"},
		{"wrong_answer", "Wrong Answer", "success", "completed", "WRONG_ANSWER", true, true, "output_checker"},
		{"runtime_error", "Runtime Error", "success", "completed", "RUNTIME_ERROR", true, true, "runtime_monitor"},
		{"time_limit_exceeded", "Time Limit Exceeded", "success", "completed", "TIME_LIMIT_EXCEEDED", true, true, "runtime_monitor"},
		{"memory_limit_exceeded", "Memory Limit Exceeded", "success", "completed", "MEMORY_LIMIT_EXCEEDED", false, false, "memory_monitor"},
		{"presentation_error", "Presentation Error", "success", "completed", "PRESENTATION_ERROR", false, false, "output_checker"},
		{"output_limit_exceeded", "Output Limit Exceeded", "success", "completed", "OUTPUT_LIMIT_EXCEEDED", false, false, "output_monitor"},
		{"internal_error", "Internal Error", "error", "internal_error", "INTERNAL_ERROR", false, false, "internal_error"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			comp := &CompilerResult{
				Verdict:       tc.verdict,
				CompileStatus: tc.compileStat,
				JudgeStatus:   tc.judgeStat,
			}
			gotExec, gotRunAI, _ := classifyExecutionVerdict(nil, comp)
			if gotExec != tc.wantExec {
				t.Fatalf("classifyExecutionVerdict verdict = %q, want %q", gotExec, tc.wantExec)
			}
			if gotRunAI != tc.wantRunAI {
				t.Fatalf("classifyExecutionVerdict shouldRunModels = %v, want %v", gotRunAI, tc.wantRunAI)
			}
			gotSrc := canonicalVerdictSource(gotExec)
			if gotSrc != tc.wantSrc {
				t.Fatalf("canonicalVerdictSource(%q) = %q, want %q", gotExec, gotSrc, tc.wantSrc)
			}
			gotOwen, _ := ShouldCallOwen(gotExec, "", false)
			if gotOwen != tc.wantRunOwen {
				t.Fatalf("ShouldCallOwen(%q) = %v, want %v", gotExec, gotOwen, tc.wantRunOwen)
			}
		})
	}
}

func TestOwenNeverOverridesDeterministicVerdict(t *testing.T) {
	finalLabel, finalSource, hideModels := ResolveDiagnosticPriority("WRONG_ANSWER", "runtime_error", "AGREED", "wrong_answer")
	if finalLabel != "runtime_error" || finalSource != "OWEN" || !hideModels {
		t.Fatalf("unexpected ResolveDiagnosticPriority result: %q %q %v", finalLabel, finalSource, hideModels)
	}

	// Owen returning unknown falls back to valid 3-model consensus.
	finalLabel, finalSource, hideModels = ResolveDiagnosticPriority("WRONG_ANSWER", "unknown", "AGREED", "wrong_answer")
	if finalLabel != "wrong_answer" || finalSource != "CONSENSUS" || hideModels {
		t.Fatalf("unexpected fallback result: %q %q %v", finalLabel, finalSource, hideModels)
	}

	// Accepted and Compile Error are never overridden by Owen.
	if lbl, src, _ := ResolveDiagnosticPriority("ACCEPTED", "wrong_answer", "AGREED", "wrong_answer"); lbl != "" || src != "COMPILER/JUDGE" {
		t.Fatalf("ACCEPTED must not be overridden: %q %q", lbl, src)
	}
	if lbl, src, _ := ResolveDiagnosticPriority("COMPILATION_ERROR", "runtime_error", "AGREED", "runtime_error"); lbl != "COMPILATION_ERROR" || src != "COMPILER/JUDGE" {
		t.Fatalf("COMPILATION_ERROR must not be overridden: %q %q", lbl, src)
	}
}
