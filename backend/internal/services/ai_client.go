package services

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

var (
	ErrAIServiceUnavailable = errors.New("ai service unavailable")
	ErrAIServiceTimeout     = errors.New("ai service timed out")
)

type AIPredictRequest struct {
	Code               string                     `json:"code"`
	CompilerMessage    string                     `json:"compiler_message,omitempty"`
	CompilerStderr     string                     `json:"compiler_stderr,omitempty"`
	ProblemDescription string                     `json:"problem_description,omitempty"`
	SampleInput        string                     `json:"sample_input,omitempty"`
	SampleOutput       string                     `json:"sample_output,omitempty"`
	Stdout             string                     `json:"stdout,omitempty"`
	ExpectedStdout     string                     `json:"expected_stdout,omitempty"`
	OutputDiff         string                     `json:"output_diff,omitempty"`
	ExitCode           int                        `json:"exit_code,omitempty"`
	ModelPredictions   map[string]ModelPrediction `json:"model_predictions,omitempty"`
	ConsensusLabel     string                     `json:"consensus_label,omitempty"`
	ConsensusStatus    string                     `json:"consensus_status,omitempty"`
	SubmissionID       string                     `json:"submission_id,omitempty"`
	Verdict            string                     `json:"verdict,omitempty"`
	SubmissionVerdict  string                     `json:"submission_verdict,omitempty"`
	Stage              string                     `json:"stage"`
	ModelName          string                     `json:"model_name,omitempty"`
}

type ModelPrediction struct {
	Available       bool     `json:"available"`
	Label           string   `json:"label,omitempty"`
	Confidence      float64  `json:"confidence,omitempty"`
	Reason          string   `json:"reason,omitempty"`
	Note            string   `json:"note,omitempty"`
	SupportedLabels []string `json:"supported_labels,omitempty"`
	ModelVersion    string   `json:"model_version,omitempty"`
}

type AIPredictResult struct {
	OwenRAG          map[string]any             `json:"owen_rag,omitempty"`
	ModelPredictions map[string]ModelPrediction `json:"model_predictions,omitempty"`
	ModelVersion     map[string]string          `json:"model_version"`
	PipelineVersion  string                     `json:"pipeline_version"`
	AnalysisTimeMs   int64                      `json:"analysis_time_ms"`
}

type AIClient interface {
	Predict(ctx context.Context, req AIPredictRequest) (AIPredictResult, error)
}

type HTTPAIClient struct {
	endpoint     string
	client       *http.Client
	modelTimeout time.Duration
}

func NewHTTPAIClient(baseURL, predictPath string, timeout time.Duration) *HTTPAIClient {
	modelTimeout := timeout / 3
	if modelTimeout > 30*time.Second {
		modelTimeout = 30 * time.Second
	}
	if modelTimeout < time.Second {
		modelTimeout = timeout
	}
	return &HTTPAIClient{
		endpoint:     strings.TrimRight(baseURL, "/") + "/" + strings.TrimLeft(predictPath, "/"),
		client:       &http.Client{Timeout: timeout},
		modelTimeout: modelTimeout,
	}
}

func (c *HTTPAIClient) Predict(ctx context.Context, req AIPredictRequest) (AIPredictResult, error) {
	if req.Stage != "models" {
		return c.predictOnce(ctx, req)
	}

	result := AIPredictResult{
		ModelPredictions: make(map[string]ModelPrediction, 3),
		ModelVersion:     make(map[string]string, 3),
		PipelineVersion:  "three-model-labeling-v1",
	}
	for _, modelName := range []string{"astnn", "codebert", "codeclassifier"} {
		modelReq := req
		modelReq.ModelName = modelName
		modelCtx, cancel := context.WithTimeout(ctx, c.modelTimeout)
		modelResult, err := c.predictOnce(modelCtx, modelReq)
		cancel()
		if err != nil {
			reason := err.Error()
			result.ModelPredictions[modelName] = ModelPrediction{
				Available: false,
				Reason:    reason,
			}
			continue
		}
		prediction, ok := modelResult.ModelPredictions[modelName]
		if !ok {
			prediction = ModelPrediction{
				Available: false,
				Reason:    "AI service response omitted this model prediction",
			}
		}
		result.ModelPredictions[modelName] = prediction
		if prediction.ModelVersion != "" {
			result.ModelVersion[modelName] = prediction.ModelVersion
		}
	}
	return result, nil
}

func (c *HTTPAIClient) predictOnce(ctx context.Context, req AIPredictRequest) (AIPredictResult, error) {
	payload, err := json.Marshal(req)
	if err != nil {
		return AIPredictResult{}, fmt.Errorf("marshal ai request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint, bytes.NewReader(payload))
	if err != nil {
		return AIPredictResult{}, fmt.Errorf("create ai request: %w", err)
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		if isTimeoutErr(err) {
			return AIPredictResult{}, fmt.Errorf("%w: %v", ErrAIServiceTimeout, err)
		}
		return AIPredictResult{}, fmt.Errorf("%w: %v", ErrAIServiceUnavailable, err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	if err != nil {
		return AIPredictResult{}, fmt.Errorf("read ai response: %w", err)
	}

	if resp.StatusCode >= 500 {
		return AIPredictResult{}, fmt.Errorf("%w: status %d", ErrAIServiceUnavailable, resp.StatusCode)
	}
	if resp.StatusCode >= 400 {
		return AIPredictResult{}, fmt.Errorf("ai service rejected request (%d): %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var result AIPredictResult
	if err := json.Unmarshal(body, &result); err != nil {
		return AIPredictResult{}, fmt.Errorf("decode ai response: %w", err)
	}
	return result, nil
}
