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
	if analysisStatus != "completed" && analysisStatus != "unknown" {
		return fmt.Errorf("invalid analysis status %q", analysisStatus)
	}
	if primaryLabel != "" && !models.IsPrimaryLabel(primaryLabel) {
		return fmt.Errorf("invalid Owen primary label %q", primaryLabel)
	}
	if fallbackLabel != "" && !models.IsPrimaryLabel(fallbackLabel) {
		return fmt.Errorf("invalid fallback primary label %q", fallbackLabel)
	}
	if fallbackSource != "" && fallbackSource != "models" && fallbackSource != "owen" {
		return fmt.Errorf("invalid fallback label source %q", fallbackSource)
	}

	return database.WithTx(ctx, r.db, func(tx *sql.Tx) error {
		var owned int
		if err := tx.QueryRowContext(ctx,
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
			return fmt.Errorf("save Owen analysis status: %w", err)
		}

		if _, err := tx.ExecContext(ctx, `
		UPDATE submissions
		SET owen_result_json = CASE WHEN ? <> '' THEN ? ELSE owen_result_json END,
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
			reportJSON, reportJSON,
			primaryLabel, primaryLabel, fallbackLabel, fallbackLabel,
			primaryLabel, fallbackLabel, fallbackSource,
			primaryLabel, fallbackLabel,
			primaryLabel, primaryLabel,
			submissionID, userID,
		); err != nil {
			return fmt.Errorf("save Owen primary label: %w", err)
		}

		if primaryLabel != "" {
			if _, err := tx.ExecContext(ctx,
				`DELETE FROM error_annotations WHERE submission_id = ?`,
				submissionID,
			); err != nil {
				return fmt.Errorf("clear replaced Owen annotations: %w", err)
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
