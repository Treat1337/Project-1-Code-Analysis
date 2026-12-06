package services

import "testing"

func TestAggregateModelPredictionsRequiresUnanimity(t *testing.T) {
	predictions := map[string]ModelPrediction{
		"astnn":          {Available: true, Label: "wrong_answer", Confidence: 0.51},
		"codebert":       {Available: true, Label: "wrong_answer", Confidence: 0.99},
		"codeclassifier": {Available: true, Label: "wrong_answer", Confidence: 0.62},
	}
	label, reason := aggregateModelPredictions(predictions, "Wrong Answer")
	if label != "wrong_answer" || reason != "" {
		t.Fatalf("aggregateModelPredictions() = (%q, %q), want unanimous wrong_answer", label, reason)
	}

	predictions["codeclassifier"] = ModelPrediction{Available: true, Label: "runtime_error", Confidence: 1}
	label, reason = aggregateModelPredictions(predictions, "Wrong Answer")
	if label != "" || reason == "" {
		t.Fatalf("disagreement must not assign a label, got (%q, %q)", label, reason)
	}
}

func TestAggregateModelPredictionsRequiresAllModelsAndExecutionConsistency(t *testing.T) {
	predictions := map[string]ModelPrediction{
		"astnn":          {Available: true, Label: "accepted"},
		"codebert":       {Available: true, Label: "accepted"},
		"codeclassifier": {Available: false, Reason: "timeout"},
	}
	if label, _ := aggregateModelPredictions(predictions, "Accepted"); label != "" {
		t.Fatalf("missing model prediction assigned %q", label)
	}

	for name := range predictions {
		predictions[name] = ModelPrediction{Available: true, Label: "accepted"}
	}
	if label, _ := aggregateModelPredictions(predictions, "Wrong Answer"); label != "" {
		t.Fatalf("models assigned Accepted without official Accepted verdict: %q", label)
	}

	for name := range predictions {
		predictions[name] = ModelPrediction{Available: true, Label: "runtime_error"}
	}
	if label, _ := aggregateModelPredictions(predictions, "Compilation Error"); label != "" {
		t.Fatalf("compile failure was classified as runtime error: %q", label)
	}
}
