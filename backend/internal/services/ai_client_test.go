package services

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestHTTPAIClientIsolatesModelFailures(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request AIPredictRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode model request: %v", err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if request.Stage != "models" || request.ModelName == "" {
			t.Errorf("unexpected model request: %+v", request)
		}
		if request.ModelName == "codebert" {
			http.Error(w, "model unavailable", http.StatusServiceUnavailable)
			return
		}
		_ = json.NewEncoder(w).Encode(AIPredictResult{
			ModelPredictions: map[string]ModelPrediction{
				request.ModelName: {
					Available:    true,
					Label:        "wrong_answer",
					ModelVersion: request.ModelName + "-v1",
				},
			},
		})
	}))
	defer server.Close()

	client := NewHTTPAIClient(server.URL, "/api/models/predict", time.Second)
	result, err := client.Predict(context.Background(), AIPredictRequest{
		Code:  "int main() { return 0; }",
		Stage: "models",
	})
	if err != nil {
		t.Fatalf("Predict() returned an aggregate failure: %v", err)
	}
	for _, name := range requiredModelPredictions {
		if _, ok := result.ModelPredictions[name]; !ok {
			t.Fatalf("missing model result %q: %+v", name, result.ModelPredictions)
		}
	}
	if result.ModelPredictions["astnn"].Label != "wrong_answer" ||
		result.ModelPredictions["codeclassifier"].Available != true {
		t.Fatalf("successful model outputs were lost: %+v", result.ModelPredictions)
	}
	if result.ModelPredictions["codebert"].Available ||
		result.ModelPredictions["codebert"].Reason == "" {
		t.Fatalf("failed model did not return an explicit unavailable result: %+v",
			result.ModelPredictions["codebert"])
	}
	if result.ModelVersion["astnn"] != "astnn-v1" ||
		result.ModelVersion["codeclassifier"] != "codeclassifier-v1" {
		t.Fatalf("model versions were not retained: %+v", result.ModelVersion)
	}
}
