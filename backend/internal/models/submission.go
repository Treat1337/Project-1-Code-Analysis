package models

import (
	"encoding/json"
	"time"
)

// Submission represents a code submission record with Verdict-first -> 3-Model Consensus -> Owen Override fields.
type Submission struct {
	ID               int64           `json:"id"`
	UserID           int64           `json:"user_id"`
	SourceCode       string          `json:"source_code"`
	Language         string          `json:"language"`
	ProblemID        string          `json:"problem_id"`
	Status           string          `json:"status"`
	CompileStatus    *string         `json:"compile_status,omitempty"`
	AnalysisResult   *string         `json:"analysis_result,omitempty"`
	ErrorSummary     *string         `json:"error_summary,omitempty"`
	ModelVersion     *string         `json:"model_version,omitempty"`
	ExecutionVerdict string          `json:"execution_verdict"`
	ASTNNLabel       string          `json:"astnn_label"`
	CodeBERTLabel    string          `json:"codebert_label"`
	ClassifierLabel  string          `json:"classifier_label"`
	ConsensusLabel   string          `json:"consensus_label"`
	ConsensusStatus  string          `json:"consensus_status"`
	FinalLabel       string          `json:"final_label"`
	FinalLabelSource string          `json:"final_label_source"`
	CurrentLabel     string          `json:"current_label"`
	LabelSource      string          `json:"label_source"`
	LabelUpdatedAt   *string         `json:"label_updated_at,omitempty"`
	ModelPredictions     json.RawMessage `json:"model_predictions"`
	OwenLabel            string          `json:"owen_label,omitempty"`
	OwenPrediction       string          `json:"owen_prediction,omitempty"`
	OwenStatus           string          `json:"owen_status"`
	OwenAnalysisStatus   string          `json:"owen_analysis_status,omitempty"`
	OwenEvidenceSummary  string          `json:"owen_evidence_summary,omitempty"`
	FinalDiagnosticLabel string          `json:"final_diagnostic_label,omitempty"`
	HideModelPredictions bool            `json:"hide_model_predictions,omitempty"`
	OwenUpdatedAt        *string         `json:"owen_updated_at,omitempty"`
	OwenResult           json.RawMessage `json:"owen_result,omitempty"`
	CreatedAt            time.Time       `json:"created_at"`
}
