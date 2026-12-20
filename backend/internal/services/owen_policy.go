package services

import "strings"

const (
	OwenLabelWrongAnswer       = "wrong_answer"
	OwenLabelRuntimeError      = "runtime_error"
	OwenLabelTimeLimitExceeded = "time_limit_exceeded"
	OwenLabelUnknown           = "unknown"
)

// NormalizeOwenLabel strictly restricts Owen's output to the 4 allowed values:
// wrong_answer, runtime_error, time_limit_exceeded, unknown.
// Any other value (including taxonomy IDs, accepted, compile_error, empty, invalid)
// is normalized to "unknown".
func NormalizeOwenLabel(raw string) string {
	normalized := strings.ToLower(strings.TrimSpace(raw))
	normalized = strings.NewReplacer("-", "_", " ", "_").Replace(normalized)
	switch normalized {
	case OwenLabelWrongAnswer, "wa":
		return OwenLabelWrongAnswer
	case OwenLabelRuntimeError, "rte", "runtime":
		return OwenLabelRuntimeError
	case OwenLabelTimeLimitExceeded, "tle", "time_limit":
		return OwenLabelTimeLimitExceeded
	case OwenLabelUnknown:
		return OwenLabelUnknown
	default:
		return OwenLabelUnknown
	}
}

// IsValidOwenConclusion returns true only when Owen produced a concrete
// diagnostic conclusion (one of the 3 concrete labels, never "unknown").
func IsValidOwenConclusion(label string) bool {
	switch NormalizeOwenLabel(label) {
	case OwenLabelWrongAnswer, OwenLabelRuntimeError, OwenLabelTimeLimitExceeded:
		return true
	default:
		return false
	}
}

// ShouldCallOwen enforces the call policy for Owen diagnostic analysis:
//   - ACCEPTED, COMPILATION_ERROR, MEMORY_LIMIT_EXCEEDED, PRESENTATION_ERROR,
//     OUTPUT_LIMIT_EXCEEDED are finalized deterministically -> never call Owen.
//   - INTERNAL_ERROR / UNKNOWN -> only call Owen when concrete evidence is present.
//   - Definite Judge verdicts already finalized as COMPILER/JUDGE -> do not call Owen just to re-label.
//   - WRONG_ANSWER, RUNTIME_ERROR, TIME_LIMIT_EXCEEDED -> allow Owen diagnosis.
func ShouldCallOwen(executionVerdict, finalLabelSource string, hasEvidence bool) (bool, string) {
	execNorm := strings.ToUpper(strings.TrimSpace(executionVerdict))
	srcNorm := strings.ToUpper(strings.TrimSpace(finalLabelSource))

	switch execNorm {
	case "ACCEPTED":
		return false, "official_accepted_verdict"
	case "COMPILATION_ERROR":
		return false, "official_compilation_error_verdict"
	case "MEMORY_LIMIT_EXCEEDED":
		return false, "deterministic_memory_limit_verdict"
	case "PRESENTATION_ERROR":
		return false, "deterministic_presentation_error_verdict"
	case "OUTPUT_LIMIT_EXCEEDED":
		return false, "deterministic_output_limit_verdict"
	case "INTERNAL_ERROR", "UNKNOWN", "":
		if !hasEvidence {
			return false, "insufficient_evidence_for_unreliable_verdict"
		}
		return true, "unreliable_verdict_with_evidence"
	case "WRONG_ANSWER", "TIME_LIMIT_EXCEEDED", "RUNTIME_ERROR":
		if srcNorm == "COMPILER/JUDGE" {
			return false, "judge_verdict_already_finalized"
		}
		return true, "diagnosable_failure"
	default:
		if !hasEvidence {
			return false, "insufficient_evidence"
		}
		return true, "fallback_diagnostic"
	}
}

// TruncateEvidenceSummary caps Owen's stored reasoning/evidence to a concise auditable summary.
func TruncateEvidenceSummary(evidence string) string {
	trimmed := strings.TrimSpace(evidence)
	const maxLen = 500
	if len(trimmed) <= maxLen {
		return trimmed
	}
	return trimmed[:maxLen]
}

// ResolveDiagnosticPriority resolves the single final diagnostic label and source:
//  1. Official Judge/Compiler verdict (execution status) for ACCEPTED/COMPILATION_ERROR.
//  2. Valid Owen label (wrong_answer | runtime_error | time_limit_exceeded) — highest priority in AI diagnosis.
//  3. Valid 3-model consensus (AGREED) when Owen is "unknown" or has not run.
//  4. Unresolved otherwise.
func ResolveDiagnosticPriority(executionVerdict, owenPrediction, consensusStatus, consensusLabel string) (finalLabel, finalSource string, hideModels bool) {
	execNorm := strings.ToUpper(strings.TrimSpace(executionVerdict))
	if execNorm == "COMPILATION_ERROR" {
		return "COMPILATION_ERROR", "COMPILER/JUDGE", false
	}
	if execNorm == "ACCEPTED" {
		return "", "COMPILER/JUDGE", false
	}
	if IsValidOwenConclusion(owenPrediction) {
		return NormalizeOwenLabel(owenPrediction), "OWEN", true
	}
	if strings.ToUpper(strings.TrimSpace(consensusStatus)) == "AGREED" && strings.TrimSpace(consensusLabel) != "" {
		return strings.TrimSpace(consensusLabel), "CONSENSUS", false
	}
	return "", "", false
}
