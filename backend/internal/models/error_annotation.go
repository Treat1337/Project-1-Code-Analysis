package models

import "time"

type ErrorAnnotation struct {
	ID              int64     `json:"id"`
	SubmissionID    int64     `json:"submission_id"`
	LabelID         string    `json:"label_id"`
	LineStart       *int      `json:"line_start"`
	LineEnd         *int      `json:"line_end"`
	EvidenceSource  string    `json:"evidence_source"`
	ConfidenceNote  string    `json:"confidence_note"`
	Reason          string    `json:"reason"`
	AnalysisStatus  string    `json:"analysis_status"`
	ModelName       string    `json:"model_name"`
	PipelineVersion string    `json:"pipeline_version"`
	CreatedAt       time.Time `json:"created_at"`
	UpdatedAt       time.Time `json:"updated_at"`
}
