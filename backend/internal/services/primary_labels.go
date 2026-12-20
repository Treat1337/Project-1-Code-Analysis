package services

import (
	"strings"

	"code-analysis-backend/internal/models"
)

var requiredModelPredictions = []string{"astnn", "codebert", "codeclassifier"}

var validTaxonomyDiagnosticLabels = map[string]bool{
	"LOGIC_WRONG_CONDITION_OR_BRANCH":       true,
	"LOGIC_WRONG_COMPUTATION_OR_ALGORITHM":  true,
	"LOGIC_MISSING_EDGE_CASE":               true,
	"PERF_INEFFICIENT_LOGIC":                true,
	"MEMORY_INVALID_ACCESS_OR_BOUNDS":       true,
	"MEMORY_LIFECYCLE_ERROR":                true,
	"RUNTIME_ARITHMETIC_OR_EXCEPTION":       true,
	"RUNTIME_LOOP_OR_STACK_OVERFLOW":        true,
	"TYPE_DECLARATION_OR_SCOPE":             true,
	"TYPE_MISMATCH_OR_OVERFLOW":             true,
	"IO_INPUT_ERROR":                        true,
	"IO_OUTPUT_ERROR":                       true,
	"SYNTAX_ERROR":                          true,
	"COMPILE_LINK_OR_TYPE_ERROR":            true,
	"DESIGN_STRUCTURE_ISSUE":                true,
	"QUALITY_POTENTIAL_ISSUE":               true,
	"QUALITY_NO_ERROR":                      true,
	"UNKNOWN_OR_INSUFFICIENT_INFO":          true,
}

type ConsensusOutcome struct {
	ASTNNLabel      string
	CodeBERTLabel   string
	ClassifierLabel string
	ConsensusLabel  string
	CanonicalLabel  string
	Status          string // AGREED | DISAGREED | ABSTAIN
	Reason          string
}

// classifyExecutionVerdict maps compiler/runner output to a Tier-1 Execution Verdict
// and determines whether Tier-2 (3-Model Consensus) should be invoked.
//
// Official responsibility table:
//   - accepted              -> Online Judge,   AI: NO,  Owen: NO
//   - compile_error         -> Compiler,       AI: NO,  Owen: NO
//   - wrong_answer          -> Output Checker, AI: YES, Owen: YES
//   - runtime_error         -> Runtime Monitor,AI: YES, Owen: YES
//   - time_limit_exceeded   -> Runtime Monitor,AI: YES, Owen: YES
//   - memory_limit_exceeded -> Memory Monitor, AI: NO,  Owen: NO
//   - presentation_error    -> Output Checker, AI: NO,  Owen: NO
//   - output_limit_exceeded -> Output Monitor, AI: NO,  Owen: NO
//   - internal_error        -> Internal Error, AI: NO,  Owen: NO
func classifyExecutionVerdict(compErr error, compRes *CompilerResult) (verdict string, shouldRunModels bool, compilerLabel string) {
	if compErr != nil || compRes == nil {
		return "INTERNAL_ERROR", false, ""
	}
	if strings.EqualFold(strings.TrimSpace(compRes.JudgeStatus), "internal_error") ||
		strings.EqualFold(strings.TrimSpace(compRes.Verdict), "internal error") ||
		strings.EqualFold(strings.TrimSpace(compRes.Verdict), "internal_error") {
		return "INTERNAL_ERROR", false, ""
	}
	if compRes.CompileStatus == "compile_error" || normalizePrimaryLabel(compRes.Verdict) == "compile_error" {
		return "COMPILATION_ERROR", false, "compile_error"
	}
	switch normalizePrimaryLabel(compRes.Verdict) {
	case "accepted":
		return "ACCEPTED", false, ""
	case "wrong_answer":
		return "WRONG_ANSWER", true, ""
	case "time_limit_exceeded":
		return "TIME_LIMIT_EXCEEDED", true, ""
	case "runtime_error":
		return "RUNTIME_ERROR", true, ""
	case "memory_limit_exceeded":
		return "MEMORY_LIMIT_EXCEEDED", false, ""
	case "presentation_error":
		return "PRESENTATION_ERROR", false, ""
	case "output_limit_exceeded":
		return "OUTPUT_LIMIT_EXCEEDED", false, ""
	default:
		if compRes.ExitCode != 0 {
			return "RUNTIME_ERROR", true, ""
		}
		return "UNKNOWN", false, ""
	}
}

func normalizeModelDiagnosticLabel(raw string) (string, bool) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" || strings.ContainsAny(trimmed, ",;|/\n\r\t") {
		return "", false
	}
	upper := strings.ToUpper(strings.NewReplacer("-", "_", " ", "_").Replace(trimmed))
	if validTaxonomyDiagnosticLabels[upper] {
		return upper, true
	}
	canonical := normalizePrimaryLabel(trimmed)
	if models.IsPrimaryLabel(canonical) {
		return canonical, true
	}
	return "", false
}

func evaluateThreeModelConsensus(predictions map[string]ModelPrediction, executionVerdict string) ConsensusOutcome {
	outcome := ConsensusOutcome{Status: "ABSTAIN"}
	resolved := make(map[string]string, len(requiredModelPredictions))

	for _, modelName := range requiredModelPredictions {
		prediction, ok := predictions[modelName]
		if !ok || !prediction.Available {
			outcome.Reason = "one or more classifiers are unavailable"
			return outcome
		}
		label, valid := normalizeModelDiagnosticLabel(prediction.Label)
		if !valid || label == "UNKNOWN_OR_INSUFFICIENT_INFO" {
			outcome.Reason = "one or more classifiers returned an invalid or empty label"
			return outcome
		}
		resolved[modelName] = label
	}

	outcome.ASTNNLabel = resolved["astnn"]
	outcome.CodeBERTLabel = resolved["codebert"]
	outcome.ClassifierLabel = resolved["codeclassifier"]

	if outcome.ASTNNLabel != outcome.CodeBERTLabel || outcome.ASTNNLabel != outcome.ClassifierLabel {
		outcome.Status = "DISAGREED"
		outcome.Reason = "classifiers disagree; no diagnostic label was assigned"
		return outcome
	}

	consensus := outcome.ASTNNLabel
	canonical := normalizePrimaryLabel(consensus)
	normalizedVerdict := normalizePrimaryLabel(executionVerdict)

	if canonical == "accepted" && normalizedVerdict != "accepted" {
		outcome.Status = "ABSTAIN"
		outcome.Reason = "classifiers cannot establish Accepted without an Accepted execution verdict"
		return outcome
	}
	if canonical == "compile_error" && normalizedVerdict != "compile_error" {
		outcome.Status = "ABSTAIN"
		outcome.Reason = "classifiers cannot establish a compile error without compiler evidence"
		return outcome
	}
	if normalizedVerdict == "compile_error" && canonical != "compile_error" {
		outcome.Status = "ABSTAIN"
		outcome.Reason = "compile failure cannot be classified as a runtime or output verdict"
		return outcome
	}

	outcome.Status = "AGREED"
	outcome.ConsensusLabel = consensus
	outcome.CanonicalLabel = canonical
	return outcome
}

func aggregateModelPredictions(predictions map[string]ModelPrediction, officialVerdict string) (string, string) {
	outcome := evaluateThreeModelConsensus(predictions, officialVerdict)
	if outcome.Status != "AGREED" {
		return "", outcome.Reason
	}
	return outcome.CanonicalLabel, ""
}

func normalizePrimaryLabel(value string) string {
	normalized := strings.ToLower(strings.TrimSpace(value))
	normalized = strings.NewReplacer("-", "_", " ", "_").Replace(normalized)
	switch normalized {
	case "accepted", "passed", "quality_no_error":
		return "accepted"
	case "compile", "compile_error", "compilation_error":
		return "compile_error"
	case "memory_limit_exceeded", "output_limit_exceeded", "presentation_error",
		"runtime_error", "time_limit_exceeded", "wrong_answer":
		return normalized
	}
	switch {
	case strings.HasPrefix(normalized, "syntax_"), strings.HasPrefix(normalized, "compile_"):
		return "compile_error"
	case normalized == "io_input_error", normalized == "io_output_error",
		strings.HasPrefix(normalized, "logic_"), strings.HasPrefix(normalized, "type_"),
		strings.HasPrefix(normalized, "design_"):
		return "wrong_answer"
	case normalized == "memory_limit", normalized == "mle":
		return "memory_limit_exceeded"
	case normalized == "output_limit", normalized == "ole":
		return "output_limit_exceeded"
	case normalized == "time_limit", normalized == "tle":
		return "time_limit_exceeded"
	case normalized == "runtime", normalized == "rte":
		return "runtime_error"
	case normalized == "wa":
		return "wrong_answer"
	case normalized == "perf_inefficient_logic" || strings.HasPrefix(normalized, "perf_"):
		return "time_limit_exceeded"
	case strings.HasPrefix(normalized, "memory_"):
		return "runtime_error"
	case strings.HasPrefix(normalized, "runtime_"):
		return "runtime_error"
	default:
		return ""
	}
}
