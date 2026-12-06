package services

import (
	"strings"

	"code-analysis-backend/internal/models"
)

var requiredModelPredictions = []string{"astnn", "codebert", "codeclassifier"}

func aggregateModelPredictions(predictions map[string]ModelPrediction, officialVerdict string) (string, string) {
	var consensus string
	for index, modelName := range requiredModelPredictions {
		prediction, ok := predictions[modelName]
		if !ok || !prediction.Available {
			return "", "one or more classifiers are unavailable"
		}
		predictionLabel := normalizePrimaryLabel(prediction.Label)
		if !models.IsPrimaryLabel(predictionLabel) {
			return "", "one or more classifiers returned an unsupported label"
		}
		if index == 0 {
			consensus = predictionLabel
			continue
		}
		if predictionLabel != consensus {
			return "", "classifiers disagree; no primary label was assigned"
		}
	}

	normalizedVerdict := normalizePrimaryLabel(officialVerdict)
	if consensus == "accepted" && normalizedVerdict != "accepted" {
		return "", "classifiers cannot establish Accepted without an Accepted compiler verdict"
	}
	if normalizedVerdict == "compile_error" && consensus != "compile_error" {
		return "", "compile failure cannot be classified as a runtime or output verdict"
	}
	if consensus == "compile_error" && normalizedVerdict != "compile_error" {
		return "", "classifiers cannot establish a compile error without compiler evidence"
	}
	return consensus, ""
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
