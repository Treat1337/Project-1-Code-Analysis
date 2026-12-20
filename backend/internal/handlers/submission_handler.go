package handlers

import (
	"errors"
	"net/http"
	"strconv"

	"code-analysis-backend/internal/middleware"
	"code-analysis-backend/internal/repositories"
	"code-analysis-backend/internal/services"
)

type SubmissionHandler struct {
	codeService *services.CodeService
	userRepo    *repositories.UserRepository
}

func NewSubmissionHandler(codeService *services.CodeService) *SubmissionHandler {
	return &SubmissionHandler{codeService: codeService}
}

func (h *SubmissionHandler) SetUserRepository(repo *repositories.UserRepository) {
	h.userRepo = repo
}

// Stats handles GET /api/submissions/stats.
func (h *SubmissionHandler) Stats(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}

	stats, err := h.codeService.GetSubmissionStats(r.Context(), user.ID)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to load submission stats"})
		return
	}
	writeJSON(w, http.StatusOK, stats)
}

// LabeledErrorStats handles GET /api/submissions/labeled-error-stats.
func (h *SubmissionHandler) LabeledErrorStats(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	stats, err := h.codeService.GetLabeledErrorStats(r.Context(), user.ID)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to load labeled error stats"})
		return
	}
	writeJSON(w, http.StatusOK, stats)
}

// ProblemStatuses handles GET /api/submissions/problem-statuses.
func (h *SubmissionHandler) ProblemStatuses(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}

	summary, err := h.codeService.GetProblemStatuses(r.Context(), user.ID)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to load problem statuses"})
		return
	}
	writeJSON(w, http.StatusOK, summary)
}

// List handles GET /api/submissions?page=1&limit=20&status=...
func (h *SubmissionHandler) List(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}

	q := r.URL.Query()
	page, _ := strconv.Atoi(q.Get("page"))
	if page < 1 {
		page = 1
	}
	limit, _ := strconv.Atoi(q.Get("limit"))
	if limit < 1 || limit > 100 {
		limit = 20
	}
	statusFilter := q.Get("status")

	items, total, err := h.codeService.ListSubmissions(r.Context(), user.ID, statusFilter, page, limit)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to list submissions"})
		return
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"submissions": items,
		"page":        page,
		"limit":       limit,
		"total":       total,
	})
}

// GetByID handles GET /api/submissions/{id}.
func (h *SubmissionHandler) GetByID(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}

	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid submission id"})
		return
	}

	sub, err := h.codeService.GetSubmission(r.Context(), id, user.ID)
	if err != nil {
		if errors.Is(err, repositories.ErrSubmissionNotFound) {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "submission not found"})
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to fetch submission"})
		return
	}

	writeJSON(w, http.StatusOK, map[string]any{"submission": sub})
}

// DeleteByID handles DELETE /api/submissions/{id}.
func (h *SubmissionHandler) DeleteByID(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}

	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid submission id"})
		return
	}

	if err := h.codeService.DeleteSubmission(r.Context(), id, user.ID); err != nil {
		if errors.Is(err, repositories.ErrSubmissionNotFound) {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "submission not found"})
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to delete submission"})
		return
	}

	writeJSON(w, http.StatusOK, map[string]string{"message": "submission deleted"})
}

type errorLabelSettingsRequest struct {
	ShowErrorLabels      bool `json:"show_error_labels"`
	OnlyWithLineEvidence bool `json:"only_with_line_evidence"`
}

func (h *SubmissionHandler) GetErrorLabelSettings(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	if h.userRepo == nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "settings repository unavailable"})
		return
	}
	show, only, err := h.userRepo.GetErrorLabelSettings(r.Context(), user.ID)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to load error label settings"})
		return
	}
	writeJSON(w, http.StatusOK, errorLabelSettingsRequest{
		ShowErrorLabels:      show,
		OnlyWithLineEvidence: only,
	})
}

func (h *SubmissionHandler) UpdateErrorLabelSettings(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	if h.userRepo == nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "settings repository unavailable"})
		return
	}
	var req errorLabelSettingsRequest
	if err := decodeJSONBody(w, r, &req); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	if err := h.userRepo.UpdateErrorLabelSettings(r.Context(), user.ID, req.ShowErrorLabels, req.OnlyWithLineEvidence); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to update error label settings"})
		return
	}
	writeJSON(w, http.StatusOK, req)
}

func (h *SubmissionHandler) GetErrorAnnotations(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid submission id"})
		return
	}
	annotations, err := h.codeService.GetErrorAnnotations(r.Context(), id, user.ID)
	if err != nil {
		if errors.Is(err, repositories.ErrSubmissionNotFound) {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "submission not found"})
			return
		}
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": "failed to load error annotations"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"submission_id": id, "error_annotations": annotations})
}

func (h *SubmissionHandler) AnalyzeSubmission(w http.ResponseWriter, r *http.Request) {
	user, ok := middleware.UserFromContext(r.Context())
	if !ok {
		writeJSON(w, http.StatusUnauthorized, map[string]string{"error": "authentication required"})
		return
	}
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid submission id"})
		return
	}
	analysis, err := h.codeService.AnalyzeSubmission(r.Context(), id, user.ID)
	if err != nil {
		if errors.Is(err, repositories.ErrSubmissionNotFound) {
			writeJSON(w, http.StatusNotFound, map[string]string{"error": "submission not found"})
			return
		}
		if errors.Is(err, services.ErrAIServiceTimeout) {
			writeJSON(w, http.StatusGatewayTimeout, map[string]string{"error": "AI analysis timed out", "status": "failed"})
			return
		}
		writeJSON(w, http.StatusBadGateway, map[string]string{"error": "AI analysis failed", "status": "failed", "detail": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"submission_id":          id,
		"analysis_status":        analysis.AnalysisStatus,
		"error_annotations":      analysis.Annotations,
		"owen_rag":               analysis.OwenReport,
		"current_label":          analysis.CurrentLabel,
		"label_source":           analysis.LabelSource,
		"final_label":            analysis.FinalLabel,
		"final_diagnostic_label": analysis.FinalDiagnosticLabel,
		"final_label_source":     analysis.FinalLabelSource,
		"consensus_label":        analysis.ConsensusLabel,
		"consensus_status":       analysis.ConsensusStatus,
		"owen_status":            analysis.OwenStatus,
		"owen_prediction":        analysis.OwenPrediction,
		"owen_analysis_status":   analysis.OwenAnalysisStatus,
		"owen_evidence_summary":  analysis.OwenEvidenceSummary,
		"hide_model_predictions": analysis.HideModelPredictions,
	})
}
