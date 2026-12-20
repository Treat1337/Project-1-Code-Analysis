package repositories

import (
	"context"
	"database/sql"
	"fmt"

	"code-analysis-backend/internal/database"
	"code-analysis-backend/internal/models"
)

type ErrorAnnotationRepository struct {
	db *sql.DB
}

func NewErrorAnnotationRepository(db *sql.DB) *ErrorAnnotationRepository {
	return &ErrorAnnotationRepository{db: db}
}

func (r *ErrorAnnotationRepository) ReplaceForSubmission(
	ctx context.Context,
	submissionID int64,
	userID int64,
	analysisStatus string,
	modelName string,
	pipelineVersion string,
	annotations []models.ErrorAnnotation,
) error {
	tx, err := r.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("begin annotation transaction: %w", err)
	}
	defer tx.Rollback()

	var owned int
	if err := tx.QueryRowContext(
		ctx,
		`SELECT COUNT(1) FROM submissions WHERE id = ? AND user_id = ?`,
		submissionID, userID,
	).Scan(&owned); err != nil {
		return fmt.Errorf("verify submission ownership: %w", err)
	}
	if owned != 1 {
		return ErrSubmissionNotFound
	}

	if _, err := tx.ExecContext(ctx, `
		INSERT INTO error_analysis_runs (submission_id, analysis_status, updated_at)
		VALUES (?, ?, CURRENT_TIMESTAMP)
		ON CONFLICT(submission_id) DO UPDATE SET
			analysis_status = excluded.analysis_status,
			updated_at = CURRENT_TIMESTAMP`,
		submissionID, analysisStatus,
	); err != nil {
		return fmt.Errorf("save analysis run status: %w", err)
	}

	if _, err := tx.ExecContext(ctx, `DELETE FROM error_annotations WHERE submission_id = ?`, submissionID); err != nil {
		return fmt.Errorf("clear submission annotations: %w", err)
	}

	for _, annotation := range annotations {
		var lineStart, lineEnd any
		if annotation.LineStart != nil {
			lineStart = *annotation.LineStart
		}
		if annotation.LineEnd != nil {
			lineEnd = *annotation.LineEnd
		}
		if _, err := tx.ExecContext(ctx, `
			INSERT INTO error_annotations (
				submission_id, label_id, line_start, line_end, evidence_source,
				confidence_note, reason, analysis_status, model_name, pipeline_version
			) VALUES (?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?)`,
			submissionID,
			annotation.LabelID,
			lineStart,
			lineEnd,
			annotation.EvidenceSource,
			annotation.ConfidenceNote,
			annotation.Reason,
			modelName,
			pipelineVersion,
		); err != nil {
			return fmt.Errorf("insert annotation: %w", err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("commit annotations: %w", err)
	}
	return nil
}

func (r *ErrorAnnotationRepository) ApplyOwenResult(
	ctx context.Context,
	submissionID int64,
	userID int64,
	analysisStatus string,
	modelName string,
	pipelineVersion string,
	primaryLabel string,
	fallbackLabel string,
	fallbackSource string,
	reportJSON string,
	annotations []models.ErrorAnnotation,
) error {
	return r.ApplyOwenPipelineResult(ctx, OwenPipelineUpdate{
		SubmissionID:    submissionID,
		UserID:          userID,
		AnalysisStatus:  analysisStatus,
		ModelName:       modelName,
		PipelineVersion: pipelineVersion,
		CanonicalLabel:  primaryLabel,
		DiagnosticLabel: primaryLabel,
		FallbackLabel:   fallbackLabel,
		FallbackSource:  fallbackSource,
		OwenStatus:      mapOwenStatusFromAnalysis(analysisStatus, primaryLabel),
		ReportJSON:      reportJSON,
		Annotations:     annotations,
	})
}

func mapOwenStatusFromAnalysis(analysisStatus, primaryLabel string) string {
	if analysisStatus == "completed" && primaryLabel != "" {
		return "SUCCESS"
	}
	return "FAILED"
}

type OwenPipelineUpdate struct {
	SubmissionID       int64
	UserID             int64
	AnalysisStatus     string
	ModelName          string
	PipelineVersion    string
	CanonicalLabel     string
	DiagnosticLabel    string
	OwenPrediction     string
	OwenAnalysisStatus string
	FallbackLabel      string
	FallbackSource     string
	OwenStatus         string
	Evidence           string
	ReportJSON         string
	Annotations        []models.ErrorAnnotation
}

func (r *ErrorAnnotationRepository) ApplyOwenPipelineResult(ctx context.Context, p OwenPipelineUpdate) error {
	if p.AnalysisStatus != "completed" && p.AnalysisStatus != "unknown" {
		return fmt.Errorf("invalid analysis status %q", p.AnalysisStatus)
	}
	if p.CanonicalLabel != "" && !models.IsPrimaryLabel(p.CanonicalLabel) {
		return fmt.Errorf("invalid Owen primary label %q", p.CanonicalLabel)
	}
	if p.FallbackLabel != "" && !models.IsPrimaryLabel(p.FallbackLabel) {
		return fmt.Errorf("invalid fallback primary label %q", p.FallbackLabel)
	}
	if p.FallbackSource != "" && p.FallbackSource != "models" && p.FallbackSource != "owen" {
		return fmt.Errorf("invalid fallback label source %q", p.FallbackSource)
	}
	if p.OwenStatus == "" {
		p.OwenStatus = mapOwenStatusFromAnalysis(p.AnalysisStatus, p.CanonicalLabel)
	}

	return database.WithTx(ctx, r.db, func(tx *sql.Tx) error {
		var owned int
		var prevFinalLabel, prevFinalSource string
		err := tx.QueryRowContext(ctx,
			`SELECT 1, COALESCE(final_label, ''), COALESCE(final_label_source, '') FROM submissions WHERE id = ? AND user_id = ?`,
			p.SubmissionID, p.UserID,
		).Scan(&owned, &prevFinalLabel, &prevFinalSource)
		if err != nil {
			if err == sql.ErrNoRows {
				return ErrSubmissionNotFound
			}
			return fmt.Errorf("verify submission ownership: %w", err)
		}

		if _, err := tx.ExecContext(ctx, `
		INSERT INTO error_analysis_runs (submission_id, analysis_status, updated_at)
		VALUES (?, ?, CURRENT_TIMESTAMP)
		ON CONFLICT(submission_id) DO UPDATE SET
			analysis_status = excluded.analysis_status,
			updated_at = CURRENT_TIMESTAMP`,
			p.SubmissionID, p.AnalysisStatus,
		); err != nil {
			return fmt.Errorf("save Owen analysis status: %w", err)
		}

		if p.OwenAnalysisStatus == "" {
			if p.CanonicalLabel != "" {
				p.OwenAnalysisStatus = "COMPLETED"
			} else if p.OwenStatus == "FAILED" {
				p.OwenAnalysisStatus = "FAILED"
			} else {
				p.OwenAnalysisStatus = "UNKNOWN"
			}
		}
		owenPred := p.OwenPrediction
		if owenPred == "" {
			if p.CanonicalLabel != "" {
				owenPred = p.CanonicalLabel
			} else {
				owenPred = "unknown"
			}
		}
		finalDiagLabel := p.DiagnosticLabel
		if finalDiagLabel == "" {
			finalDiagLabel = p.CanonicalLabel
		}
		finalDiagSource := ""
		if finalDiagLabel != "" {
			finalDiagSource = "OWEN"
		}

		if _, err := tx.ExecContext(ctx, `
		UPDATE submissions
		SET owen_result_json = CASE WHEN ? <> '' THEN ? ELSE owen_result_json END,
		    owen_status = ?,
		    owen_prediction = ?,
		    owen_analysis_status = ?,
		    owen_evidence_summary = CASE WHEN ? <> '' THEN ? ELSE owen_evidence_summary END,
		    owen_updated_at = CURRENT_TIMESTAMP,
		    final_label = CASE
		        WHEN ? <> '' THEN ?
		        ELSE final_label
		    END,
		    final_diagnostic_label = CASE
		        WHEN ? <> '' THEN ?
		        ELSE final_diagnostic_label
		    END,
		    final_label_source = CASE
		        WHEN ? <> '' THEN ?
		        ELSE final_label_source
		    END,
		    current_label = CASE
		        WHEN ? <> '' THEN ?
		        WHEN label_source <> 'owen' AND ? <> '' THEN ?
		        ELSE current_label
		    END,
		    label_source = CASE
		        WHEN ? <> '' THEN 'owen'
		        WHEN label_source = 'owen' THEN label_source
		        WHEN ? <> '' THEN ?
		        ELSE label_source
		    END,
		    label_updated_at = CASE
		        WHEN ? <> '' OR (label_source <> 'owen' AND ? <> '') THEN CURRENT_TIMESTAMP
		        ELSE label_updated_at
		    END,
		    owen_label = CASE WHEN ? <> '' THEN ? ELSE owen_label END
		WHERE id = ? AND user_id = ?`,
			p.ReportJSON, p.ReportJSON,
			p.OwenStatus,
			owenPred,
			p.OwenAnalysisStatus,
			p.Evidence, p.Evidence,
			finalDiagLabel, finalDiagLabel,
			finalDiagLabel, finalDiagLabel,
			finalDiagLabel, finalDiagSource,
			p.CanonicalLabel, p.CanonicalLabel, p.FallbackLabel, p.FallbackLabel,
			p.CanonicalLabel, p.FallbackLabel, p.FallbackSource,
			p.CanonicalLabel, p.FallbackLabel,
			p.CanonicalLabel, p.CanonicalLabel,
			p.SubmissionID, p.UserID,
		); err != nil {
			return fmt.Errorf("save Owen primary label: %w", err)
		}

		if finalDiagLabel != "" {
			if _, err := tx.ExecContext(
				ctx,
				`INSERT INTO submission_label_history (
					submission_id, stage, previous_label, new_label, label_source, status, evidence
				) VALUES (?, 'OWEN', ?, ?, 'OWEN', ?, ?)`,
				p.SubmissionID, prevFinalLabel, finalDiagLabel, p.OwenStatus, p.Evidence,
			); err != nil {
				return fmt.Errorf("insert Owen label history: %w", err)
			}
		}

		if p.CanonicalLabel != "" {
			if _, err := tx.ExecContext(ctx,
				`DELETE FROM error_annotations WHERE submission_id = ?`,
				p.SubmissionID,
			); err != nil {
				return fmt.Errorf("clear replaced Owen annotations: %w", err)
			}

			for _, annotation := range p.Annotations {
				var lineStart, lineEnd any
				if annotation.LineStart != nil {
					lineStart = *annotation.LineStart
				}
				if annotation.LineEnd != nil {
					lineEnd = *annotation.LineEnd
				}
				if _, err := tx.ExecContext(ctx, `
				INSERT INTO error_annotations (
					submission_id, label_id, line_start, line_end, evidence_source,
					confidence_note, reason, analysis_status, model_name, pipeline_version
				) VALUES (?, ?, ?, ?, ?, ?, ?, 'completed', ?, ?)`,
					p.SubmissionID,
					annotation.LabelID,
					lineStart,
					lineEnd,
					annotation.EvidenceSource,
					annotation.ConfidenceNote,
					annotation.Reason,
					p.ModelName,
					p.PipelineVersion,
				); err != nil {
					return fmt.Errorf("insert Owen annotation: %w", err)
				}
			}
		}
		return nil
	})
}

func (r *ErrorAnnotationRepository) ListForSubmission(
	ctx context.Context,
	submissionID int64,
	userID int64,
) ([]models.ErrorAnnotation, error) {
	var owned int
	if err := r.db.QueryRowContext(
		ctx,
		`SELECT COUNT(1) FROM submissions WHERE id = ? AND user_id = ?`,
		submissionID, userID,
	).Scan(&owned); err != nil {
		return nil, fmt.Errorf("verify submission ownership: %w", err)
	}
	if owned != 1 {
		return nil, ErrSubmissionNotFound
	}

	rows, err := r.db.QueryContext(ctx, `
		SELECT id, submission_id, label_id, line_start, line_end, evidence_source,
		       confidence_note, reason, analysis_status, model_name, pipeline_version,
		       created_at, updated_at
		FROM error_annotations
		WHERE submission_id = ?
		ORDER BY id ASC`,
		submissionID,
	)
	if err != nil {
		return nil, fmt.Errorf("list annotations: %w", err)
	}
	defer rows.Close()

	var annotations []models.ErrorAnnotation
	for rows.Next() {
		var item models.ErrorAnnotation
		var lineStart, lineEnd sql.NullInt64
		if err := rows.Scan(
			&item.ID,
			&item.SubmissionID,
			&item.LabelID,
			&lineStart,
			&lineEnd,
			&item.EvidenceSource,
			&item.ConfidenceNote,
			&item.Reason,
			&item.AnalysisStatus,
			&item.ModelName,
			&item.PipelineVersion,
			&item.CreatedAt,
			&item.UpdatedAt,
		); err != nil {
			return nil, fmt.Errorf("scan annotation: %w", err)
		}
		if lineStart.Valid {
			value := int(lineStart.Int64)
			item.LineStart = &value
		}
		if lineEnd.Valid {
			value := int(lineEnd.Int64)
			item.LineEnd = &value
		}
		annotations = append(annotations, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate annotations: %w", err)
	}
	return annotations, nil
}
