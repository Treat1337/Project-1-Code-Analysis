package repositories

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"code-analysis-backend/internal/database"
	"code-analysis-backend/internal/models"
)

var (
	ErrSubmissionNotFound = errors.New("submission not found")
	ErrDuplicateRequestID = errors.New("duplicate submission request_id")
)

type SubmissionRepository struct {
	db *sql.DB
}

func NewSubmissionRepository(db *sql.DB) *SubmissionRepository {
	return &SubmissionRepository{db: db}
}

const submissionSelectColumns = `id, user_id, source_code, language, problem_id, status,
		compile_status, analysis_result, error_summary, model_version,
		execution_verdict, astnn_label, codebert_label, classifier_label,
		consensus_label, consensus_status, final_label, final_label_source,
		current_label, label_source, label_updated_at, model_predictions_json,
		owen_label, owen_prediction, owen_status, owen_analysis_status,
		owen_evidence_summary, final_diagnostic_label, owen_updated_at, owen_result_json, created_at`

// GetByRequestIDForUser returns an existing submission for (userID, requestID) if present.
func (r *SubmissionRepository) GetByRequestIDForUser(ctx context.Context, userID int64, requestID string) (models.Submission, error) {
	sub, err := scanSubmissionRow(r.db.QueryRowContext(
		ctx,
		`SELECT `+submissionSelectColumns+`
		 FROM submissions
		 WHERE user_id = ? AND request_id = ?`,
		userID, requestID,
	))
	if errors.Is(err, sql.ErrNoRows) {
		return models.Submission{}, ErrSubmissionNotFound
	}
	if err != nil {
		return models.Submission{}, fmt.Errorf("get submission by request_id: %w", err)
	}
	return sub, nil
}

// CreateProcessing inserts a new submission row with status='processing' inside a transaction.
func (r *SubmissionRepository) CreateProcessing(
	ctx context.Context,
	userID int64,
	sourceCode string,
	language string,
	problemID string,
	requestID string,
) (models.Submission, error) {
	var sub models.Submission
	var reqIDPtr *string
	if requestID != "" {
		reqIDPtr = &requestID
	}

	err := database.WithTx(ctx, r.db, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(
			ctx,
			`INSERT INTO submissions (user_id, source_code, language, problem_id, status, request_id)
			 VALUES (?, ?, ?, ?, 'processing', ?)`,
			userID, sourceCode, language, problemID, reqIDPtr,
		)
		if err != nil {
			if requestID != "" && isUniqueConstraintErr(err) {
				return ErrDuplicateRequestID
			}
			return fmt.Errorf("insert submission: %w", err)
		}

		id, err := res.LastInsertId()
		if err != nil {
			return fmt.Errorf("submission last insert id: %w", err)
		}

		sub, err = scanSubmissionRow(tx.QueryRowContext(
			ctx,
			`SELECT `+submissionSelectColumns+`
			 FROM submissions WHERE id = ?`,
			id,
		))
		return err
	})

	return sub, err
}

// UpdateResult updates an existing submission owned by userID inside a transaction.
func (r *SubmissionRepository) UpdateResult(
	ctx context.Context,
	submissionID int64,
	userID int64,
	status string,
	compileStatus *string,
	analysisResult *string,
	errorSummary *string,
	modelVersion *string,
) (models.Submission, error) {
	return r.UpdateResultWithLabels(
		ctx, submissionID, userID, status, compileStatus, analysisResult,
		errorSummary, modelVersion, nil, "", "",
	)
}

type SubmissionLabelPipelineUpdate struct {
	SubmissionID         int64
	UserID               int64
	Status               string
	CompileStatus        *string
	AnalysisResult       *string
	ErrorSummary         *string
	ModelVersion         *string
	ModelPredictionsJSON *string
	ExecutionVerdict     string
	ASTNNLabel           string
	CodeBERTLabel        string
	ClassifierLabel      string
	ConsensusLabel       string
	ConsensusStatus      string
	FinalLabel           string
	FinalLabelSource     string
	CurrentLabel         string
	LabelSource          string
	HistoryStage         string
	HistoryEvidence      string
}

func (r *SubmissionRepository) UpdateResultWithPipeline(ctx context.Context, p SubmissionLabelPipelineUpdate) (models.Submission, error) {
	var sub models.Submission
	if p.ConsensusStatus == "" {
		p.ConsensusStatus = "ABSTAIN"
	}

	err := database.WithTx(ctx, r.db, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(
			ctx,
			`UPDATE submissions
			 SET status = ?, compile_status = ?, analysis_result = ?, error_summary = ?, model_version = ?,
			     execution_verdict = ?,
			     astnn_label = ?,
			     codebert_label = ?,
			     classifier_label = ?,
			     consensus_label = ?,
			     consensus_status = ?,
			     final_label = CASE WHEN final_label_source = 'OWEN' OR label_source = 'owen' THEN final_label ELSE ? END,
			     final_diagnostic_label = CASE WHEN final_label_source = 'OWEN' OR label_source = 'owen' THEN final_diagnostic_label ELSE ? END,
			     final_label_source = CASE WHEN final_label_source = 'OWEN' OR label_source = 'owen' THEN final_label_source ELSE ? END,
			     current_label = CASE WHEN label_source = 'owen' THEN current_label ELSE ? END,
			     label_source = CASE WHEN label_source = 'owen' THEN label_source ELSE ? END,
			     label_updated_at = CASE
			         WHEN label_source = 'owen' THEN label_updated_at
			         WHEN ? = '' AND ? = '' THEN NULL
			         ELSE CURRENT_TIMESTAMP
			     END,
			     model_predictions_json = COALESCE(?, model_predictions_json)
			 WHERE id = ? AND user_id = ?`,
			p.Status, p.CompileStatus, p.AnalysisResult, p.ErrorSummary, p.ModelVersion,
			p.ExecutionVerdict, p.ASTNNLabel, p.CodeBERTLabel, p.ClassifierLabel,
			p.ConsensusLabel, p.ConsensusStatus,
			p.FinalLabel, p.FinalLabel, p.FinalLabelSource,
			p.CurrentLabel, p.LabelSource, p.CurrentLabel, p.FinalLabel,
			p.ModelPredictionsJSON, p.SubmissionID, p.UserID,
		)
		if err != nil {
			return fmt.Errorf("update submission: %w", err)
		}
		affected, _ := res.RowsAffected()
		if affected == 0 {
			return ErrSubmissionNotFound
		}

		if p.HistoryStage != "" {
			if _, err := tx.ExecContext(
				ctx,
				`INSERT INTO submission_label_history (
					submission_id, stage, previous_label, new_label, label_source, status, evidence
				) VALUES (?, ?, '', ?, ?, ?, ?)`,
				p.SubmissionID, p.HistoryStage, p.FinalLabel, p.FinalLabelSource, p.ConsensusStatus, p.HistoryEvidence,
			); err != nil {
				return fmt.Errorf("insert submission label history: %w", err)
			}
		}

		sub, err = scanSubmissionRow(tx.QueryRowContext(
			ctx,
			`SELECT `+submissionSelectColumns+`
			 FROM submissions WHERE id = ? AND user_id = ?`,
			p.SubmissionID, p.UserID,
		))
		return err
	})

	return sub, err
}

func (r *SubmissionRepository) UpdateResultWithLabels(
	ctx context.Context,
	submissionID int64,
	userID int64,
	status string,
	compileStatus *string,
	analysisResult *string,
	errorSummary *string,
	modelVersion *string,
	modelPredictionsJSON *string,
	currentLabel string,
	labelSource string,
) (models.Submission, error) {
	finalSource := ""
	consensusStatus := "ABSTAIN"
	consensusLabel := ""
	if labelSource == "models" && currentLabel != "" {
		finalSource = "CONSENSUS"
		consensusStatus = "AGREED"
		consensusLabel = currentLabel
	}
	return r.UpdateResultWithPipeline(ctx, SubmissionLabelPipelineUpdate{
		SubmissionID:         submissionID,
		UserID:               userID,
		Status:               status,
		CompileStatus:        compileStatus,
		AnalysisResult:       analysisResult,
		ErrorSummary:         errorSummary,
		ModelVersion:         modelVersion,
		ModelPredictionsJSON: modelPredictionsJSON,
		ConsensusLabel:       consensusLabel,
		ConsensusStatus:      consensusStatus,
		FinalLabel:           currentLabel,
		FinalLabelSource:     finalSource,
		CurrentLabel:         currentLabel,
		LabelSource:          labelSource,
	})
}

// SubmissionStats holds verified submission counts derived strictly from compiler/execution verdicts.
type SubmissionStats struct {
	Total         int `json:"total"`
	Accepted      int `json:"accepted"`
	Incorrect     int `json:"incorrect"`
	CompileErrors int `json:"compile_errors"`
}

// ProblemStatusSummary holds per-problem completion status ('completed' | 'in_progress')
// and aggregate counts for a single authenticated user.
type ProblemStatusSummary struct {
	Statuses        map[string]string `json:"statuses"`
	CompletedCount  int               `json:"completed_count"`
	InProgressCount int               `json:"in_progress_count"`
}

type LabeledErrorStats struct {
	TotalAnnotations        int                `json:"total_annotations"`
	TotalLabeledSubmissions int                `json:"total_labeled_submissions"`
	CompilationErrors       int                `json:"compilation_error_count"`
	UnknownAnalyses         int                `json:"unknown_analysis_count"`
	DistributionTotal       int                `json:"distribution_total"`
	Counts                  map[string]int     `json:"counts"`
	Percentages             map[string]float64 `json:"percentages"`
}

// ProblemStatusesByUser computes each attempted problem's status for userID in a single query:
//   - 'completed' if at least one submission has official compiler verdict 'Accepted'
//     (never downgraded by later failing submissions)
//   - 'in_progress' if user has >= 1 submission for that problem and none is 'Accepted'
//   - problems absent from the map are 'not_started'
func (r *SubmissionRepository) ProblemStatusesByUser(ctx context.Context, userID int64) (ProblemStatusSummary, error) {
	rows, err := r.db.QueryContext(
		ctx,
		`SELECT
			problem_id,
			MAX(CASE
				WHEN LOWER(COALESCE(json_extract(analysis_result, '$.compiler.verdict'), '')) = 'accepted'
				THEN 1 ELSE 0
			END) AS is_completed
		 FROM submissions
		 WHERE user_id = ? AND problem_id != ''
		 GROUP BY problem_id`,
		userID,
	)
	if err != nil {
		return ProblemStatusSummary{}, fmt.Errorf("query problem statuses: %w", err)
	}
	defer rows.Close()

	summary := ProblemStatusSummary{
		Statuses: make(map[string]string),
	}
	for rows.Next() {
		var pid string
		var isCompleted int
		if err := rows.Scan(&pid, &isCompleted); err != nil {
			return ProblemStatusSummary{}, fmt.Errorf("scan problem status: %w", err)
		}
		if isCompleted == 1 {
			summary.Statuses[pid] = "completed"
			summary.CompletedCount++
		} else {
			summary.Statuses[pid] = "in_progress"
			summary.InProgressCount++
		}
	}
	if err := rows.Err(); err != nil {
		return ProblemStatusSummary{}, fmt.Errorf("iterate problem statuses: %w", err)
	}
	return summary, nil
}

// LabeledErrorStatsByUser counts each submission's single active current_label (never individual model predictions).
func (r *SubmissionRepository) LabeledErrorStatsByUser(ctx context.Context, userID int64) (LabeledErrorStats, error) {
	labelIDs := []string{
		"compile_error",
		"memory_limit_exceeded",
		"output_limit_exceeded",
		"presentation_error",
		"runtime_error",
		"time_limit_exceeded",
		"wrong_answer",
	}
	stats := LabeledErrorStats{
		Counts:      make(map[string]int),
		Percentages: make(map[string]float64),
	}
	for _, labelID := range labelIDs {
		stats.Counts[labelID] = 0
		stats.Percentages[labelID] = 0
	}

	rows, err := r.db.QueryContext(ctx, `
		SELECT id, current_label
		FROM submissions
		WHERE user_id = ?`,
		userID,
	)
	if err != nil {
		return LabeledErrorStats{}, fmt.Errorf("query labeled error stats: %w", err)
	}
	defer rows.Close()

	labeledSubmissionIDs := make(map[int64]bool)
	for rows.Next() {
		var submissionID int64
		var labelID string
		if err := rows.Scan(&submissionID, &labelID); err != nil {
			return LabeledErrorStats{}, fmt.Errorf("scan labeled error stats: %w", err)
		}
		if normalized := normalizeStatisticsLabel(labelID, true); normalized != "" {
			stats.Counts[normalized]++
			stats.TotalLabeledSubmissions++
			labeledSubmissionIDs[submissionID] = true
		}
	}
	if err := rows.Err(); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("iterate labeled error stats: %w", err)
	}
	if err := rows.Close(); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("close labeled error stats: %w", err)
	}

	legacyAnnotationLabels := []string{
		"wrong_answer",
		"presentation_error",
		"runtime_error",
		"time_limit_exceeded",
		"memory_limit_exceeded",
		"output_limit_exceeded",
	}
	legacyRows, err := r.db.QueryContext(ctx, `
		SELECT s.id, ea.label_id
		FROM error_annotations ea
		JOIN submissions s ON s.id = ea.submission_id
		WHERE s.user_id = ? AND s.current_label = ''
		  AND ea.label_id IN (?, ?, ?, ?, ?, ?)
		ORDER BY ea.id ASC`,
		userID,
		legacyAnnotationLabels[0], legacyAnnotationLabels[1],
		legacyAnnotationLabels[2], legacyAnnotationLabels[3],
		legacyAnnotationLabels[4], legacyAnnotationLabels[5],
	)
	if err != nil {
		return LabeledErrorStats{}, fmt.Errorf("query legacy annotation stats: %w", err)
	}
	for legacyRows.Next() {
		var submissionID int64
		var labelID string
		if err := legacyRows.Scan(&submissionID, &labelID); err != nil {
			legacyRows.Close()
			return LabeledErrorStats{}, fmt.Errorf("scan legacy annotation stats: %w", err)
		}
		// Count at most one label per legacy submission without current_label.
		if labeledSubmissionIDs[submissionID] {
			continue
		}
		stats.Counts[labelID]++
		labeledSubmissionIDs[submissionID] = true
		stats.TotalLabeledSubmissions++
	}
	if err := legacyRows.Err(); err != nil {
		legacyRows.Close()
		return LabeledErrorStats{}, fmt.Errorf("iterate legacy annotation stats: %w", err)
	}
	if err := legacyRows.Close(); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("close legacy annotation stats: %w", err)
	}

	if err := r.db.QueryRowContext(ctx, `
		SELECT COUNT(1)
		FROM error_annotations ea
		JOIN submissions s ON s.id = ea.submission_id
		WHERE s.user_id = ?`,
		userID,
	).Scan(&stats.TotalAnnotations); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("count saved annotations: %w", err)
	}

	var legacyCompilationErrors int
	if err := r.db.QueryRowContext(ctx, `
		SELECT COUNT(1)
		FROM submissions
		WHERE user_id = ? AND current_label = ''
		  AND LOWER(REPLACE(REPLACE(TRIM(COALESCE(
			CASE WHEN json_valid(analysis_result)
				THEN json_extract(analysis_result, '$.compiler.verdict')
			END,
			''
		  )), '_', ' '), '-', ' ')) IN ('compile error', 'compilation error')
		  AND LOWER(TRIM(COALESCE(
			CASE WHEN json_valid(analysis_result)
				THEN json_extract(analysis_result, '$.service_status.compiler')
			END,
			''
		  ))) IN ('', 'ok')`,
		userID,
	).Scan(&legacyCompilationErrors); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("count legacy compiler errors: %w", err)
	}

	unknownRows, err := r.db.QueryContext(ctx, `
		SELECT s.id
		FROM error_analysis_runs ar
		JOIN submissions s ON s.id = ar.submission_id
		WHERE s.user_id = ? AND ar.analysis_status = 'unknown'
		  AND s.current_label = ''
		  AND LOWER(TRIM(COALESCE(s.compile_status, ''))) != 'compile_error'
		  AND LOWER(REPLACE(REPLACE(TRIM(COALESCE(
			CASE WHEN json_valid(s.analysis_result)
				THEN json_extract(s.analysis_result, '$.compiler.verdict')
			END,
			''
		  )), '_', ' '), '-', ' ')) NOT IN ('compile error', 'compilation error')`,
		userID,
	)
	if err != nil {
		return LabeledErrorStats{}, fmt.Errorf("query unknown analysis runs: %w", err)
	}
	for unknownRows.Next() {
		var submissionID int64
		if err := unknownRows.Scan(&submissionID); err != nil {
			unknownRows.Close()
			return LabeledErrorStats{}, fmt.Errorf("scan unknown analysis run: %w", err)
		}
		if !labeledSubmissionIDs[submissionID] {
			stats.UnknownAnalyses++
		}
	}
	if err := unknownRows.Err(); err != nil {
		unknownRows.Close()
		return LabeledErrorStats{}, fmt.Errorf("iterate unknown analysis runs: %w", err)
	}
	if err := unknownRows.Close(); err != nil {
		return LabeledErrorStats{}, fmt.Errorf("close unknown analysis runs: %w", err)
	}

	stats.Counts["compile_error"] += legacyCompilationErrors
	stats.TotalLabeledSubmissions += legacyCompilationErrors
	stats.CompilationErrors = stats.Counts["compile_error"]
	stats.DistributionTotal = stats.UnknownAnalyses
	for _, labelID := range labelIDs {
		stats.DistributionTotal += stats.Counts[labelID]
	}
	if stats.DistributionTotal > 0 {
		for _, labelID := range labelIDs {
			stats.Percentages[labelID] = float64(stats.Counts[labelID]) * 100 / float64(stats.DistributionTotal)
		}
		stats.Percentages["unknown_other"] = float64(stats.UnknownAnalyses) * 100 / float64(stats.DistributionTotal)
	} else {
		stats.Percentages["unknown_other"] = 0
	}
	return stats, nil
}

func normalizeStatisticsLabel(value string, includeCompileError bool) string {
	normalized := strings.ToLower(strings.TrimSpace(value))
	normalized = strings.NewReplacer("-", "_", " ", "_").Replace(normalized)
	switch normalized {
	case "wrong_answer", "presentation_error", "runtime_error",
		"time_limit_exceeded", "memory_limit_exceeded", "output_limit_exceeded":
		return normalized
	case "compile_error", "compilation_error":
		if includeCompileError {
			return "compile_error"
		}
	}
	return ""
}

// StatsByUser computes submission overview counts from SQLite for userID.
func (r *SubmissionRepository) StatsByUser(ctx context.Context, userID int64) (SubmissionStats, error) {
	var stats SubmissionStats
	err := r.db.QueryRowContext(
		ctx,
		`SELECT
			COUNT(1) AS total,
			COALESCE(SUM(CASE WHEN LOWER(COALESCE(json_extract(analysis_result, '$.compiler.verdict'), '')) = 'accepted' THEN 1 ELSE 0 END), 0) AS accepted,
			COALESCE(SUM(CASE
				WHEN LOWER(REPLACE(REPLACE(TRIM(COALESCE(
					CASE WHEN json_valid(analysis_result)
						THEN json_extract(analysis_result, '$.compiler.verdict')
					END,
					''
				)), '_', ' '), '-', ' ')) IN ('compile error', 'compilation error')
				 AND LOWER(TRIM(COALESCE(
					CASE WHEN json_valid(analysis_result)
						THEN json_extract(analysis_result, '$.service_status.compiler')
					END,
					''
				))) IN ('', 'ok')
				THEN 1
				ELSE 0
			END), 0) AS compile_errors,
			COALESCE(SUM(CASE
				WHEN compile_status != 'compile_error'
				 AND status != 'compile_error'
				 AND LOWER(COALESCE(json_extract(analysis_result, '$.compiler.verdict'), '')) NOT IN ('', 'accepted')
				THEN 1 ELSE 0
			END), 0) AS incorrect
		 FROM submissions
		 WHERE user_id = ?`,
		userID,
	).Scan(&stats.Total, &stats.Accepted, &stats.CompileErrors, &stats.Incorrect)
	if err != nil {
		return SubmissionStats{}, fmt.Errorf("query submission stats: %w", err)
	}
	return stats, nil
}

// ListByUser returns paginated submissions for userID ordered by created_at, optionally filtered by status and search query.
func (r *SubmissionRepository) ListByUser(
	ctx context.Context,
	userID int64,
	statusFilter string,
	limit int,
	offset int,
) ([]models.Submission, int, error) {
	var total int
	var countErr error
	if statusFilter != "" {
		countErr = r.db.QueryRowContext(
			ctx,
			`SELECT COUNT(1) FROM submissions WHERE user_id = ? AND status = ?`,
			userID, statusFilter,
		).Scan(&total)
	} else {
		countErr = r.db.QueryRowContext(
			ctx,
			`SELECT COUNT(1) FROM submissions WHERE user_id = ?`,
			userID,
		).Scan(&total)
	}
	if countErr != nil {
		return nil, 0, fmt.Errorf("count submissions: %w", countErr)
	}

	var rows *sql.Rows
	var queryErr error
	if statusFilter != "" {
		rows, queryErr = r.db.QueryContext(
			ctx,
			`SELECT `+submissionSelectColumns+`
			 FROM submissions
			 WHERE user_id = ? AND status = ?
			 ORDER BY created_at DESC, id DESC
			 LIMIT ? OFFSET ?`,
			userID, statusFilter, limit, offset,
		)
	} else {
		rows, queryErr = r.db.QueryContext(
			ctx,
			`SELECT `+submissionSelectColumns+`
			 FROM submissions
			 WHERE user_id = ?
			 ORDER BY created_at DESC, id DESC
			 LIMIT ? OFFSET ?`,
			userID, limit, offset,
		)
	}
	if queryErr != nil {
		return nil, 0, fmt.Errorf("list submissions: %w", queryErr)
	}
	defer rows.Close()

	items := make([]models.Submission, 0)
	for rows.Next() {
		sub, err := scanSubmissionRow(rows)
		if err != nil {
			return nil, 0, err
		}
		items = append(items, sub)
	}
	if err := rows.Err(); err != nil {
		return nil, 0, fmt.Errorf("iterate submissions: %w", err)
	}
	return items, total, nil
}

// GetByIDForUser fetches a single submission only if it belongs to userID.
func (r *SubmissionRepository) GetByIDForUser(ctx context.Context, submissionID, userID int64) (models.Submission, error) {
	sub, err := scanSubmissionRow(r.db.QueryRowContext(
		ctx,
		`SELECT `+submissionSelectColumns+`
		 FROM submissions
		 WHERE id = ? AND user_id = ?`,
		submissionID, userID,
	))
	if errors.Is(err, sql.ErrNoRows) {
		return models.Submission{}, ErrSubmissionNotFound
	}
	if err != nil {
		return models.Submission{}, fmt.Errorf("get submission: %w", err)
	}
	return sub, nil
}

// DeleteByIDForUser deletes a submission only if it belongs to userID.
func (r *SubmissionRepository) DeleteByIDForUser(ctx context.Context, submissionID, userID int64) error {
	res, err := r.db.ExecContext(
		ctx,
		`DELETE FROM submissions WHERE id = ? AND user_id = ?`,
		submissionID, userID,
	)
	if err != nil {
		return fmt.Errorf("delete submission: %w", err)
	}
	affected, _ := res.RowsAffected()
	if affected == 0 {
		return ErrSubmissionNotFound
	}
	return nil
}

type rowScanner interface {
	Scan(dest ...any) error
}

func isUniqueConstraintErr(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "unique constraint failed") || strings.Contains(msg, "constraint failed: unique")
}

func scanSubmissionRow(s rowScanner) (models.Submission, error) {
	var sub models.Submission
	var compileStatus, analysisResult, errorSummary, modelVersion, labelUpdatedAt, owenUpdatedAt sql.NullString
	var modelPredictionsJSON, owenResultJSON string

	err := s.Scan(
		&sub.ID,
		&sub.UserID,
		&sub.SourceCode,
		&sub.Language,
		&sub.ProblemID,
		&sub.Status,
		&compileStatus,
		&analysisResult,
		&errorSummary,
		&modelVersion,
		&sub.ExecutionVerdict,
		&sub.ASTNNLabel,
		&sub.CodeBERTLabel,
		&sub.ClassifierLabel,
		&sub.ConsensusLabel,
		&sub.ConsensusStatus,
		&sub.FinalLabel,
		&sub.FinalLabelSource,
		&sub.CurrentLabel,
		&sub.LabelSource,
		&labelUpdatedAt,
		&modelPredictionsJSON,
		&sub.OwenLabel,
		&sub.OwenPrediction,
		&sub.OwenStatus,
		&sub.OwenAnalysisStatus,
		&sub.OwenEvidenceSummary,
		&sub.FinalDiagnosticLabel,
		&owenUpdatedAt,
		&owenResultJSON,
		&sub.CreatedAt,
	)
	if err != nil {
		return models.Submission{}, err
	}

	if compileStatus.Valid {
		v := compileStatus.String
		sub.CompileStatus = &v
	}
	if analysisResult.Valid {
		v := analysisResult.String
		sub.AnalysisResult = &v
	}
	if errorSummary.Valid {
		v := errorSummary.String
		sub.ErrorSummary = &v
	}
	if modelVersion.Valid {
		v := modelVersion.String
		sub.ModelVersion = &v
	}
	if labelUpdatedAt.Valid {
		v := labelUpdatedAt.String
		sub.LabelUpdatedAt = &v
	}
	if owenUpdatedAt.Valid {
		v := owenUpdatedAt.String
		sub.OwenUpdatedAt = &v
	}
	sub.ModelPredictions = json.RawMessage(modelPredictionsJSON)
	sub.OwenResult = json.RawMessage(owenResultJSON)
	switch strings.ToLower(strings.TrimSpace(sub.OwenPrediction)) {
	case "wrong_answer", "runtime_error", "time_limit_exceeded":
		sub.HideModelPredictions = true
	default:
		sub.HideModelPredictions = false
	}
	return sub, nil
}
