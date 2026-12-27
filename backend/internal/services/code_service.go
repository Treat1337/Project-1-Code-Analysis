package services

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"regexp"
	"strings"
	"sync"
	"time"

	"code-analysis-backend/internal/models"
	"code-analysis-backend/internal/repositories"
)

var problemIDRegex = regexp.MustCompile(`^p\d{5}$`)

type CodeRunInput struct {
	ProblemID      string
	Language       string
	Code           string
	CustomInput    string
	ExpectedOutput string
}

type CodeSubmitInput struct {
	ProblemID          string
	Language           string
	Code               string
	CustomInput        string
	ProblemDescription string
	SampleInput        string
	SampleOutput       string
	RequestID          string
}

type CompilerAnalysisSummary struct {
	Status            string   `json:"status"`
	Verdict           string   `json:"verdict,omitempty"`
	Diagnostics       []string `json:"diagnostics"`
	CompilerStderr    string   `json:"compiler_stderr,omitempty"`
	Stdout            string   `json:"stdout,omitempty"`
	ExpectedStdout    string   `json:"expected_stdout,omitempty"`
	OutputDiff        string   `json:"output_diff,omitempty"`
	ExitCode          int      `json:"exit_code,omitempty"`
	CompileTimeMs     int64    `json:"compile_time_ms,omitempty"`
	ExecutionTimeMs   int64    `json:"execution_time_ms,omitempty"`
	PeakMemoryKB      int64    `json:"peak_memory_kb,omitempty"`
	OutputSizeBytes   int64    `json:"output_size_bytes,omitempty"`
	TimeLimitMs       int      `json:"time_limit_ms,omitempty"`
	MemoryLimitKB     int      `json:"memory_limit_kb,omitempty"`
	LimitsSource      string   `json:"limits_source,omitempty"`
	TerminationReason string   `json:"termination_reason,omitempty"`
	VerdictSource     string   `json:"verdict_source,omitempty"`
	JudgeStatus       string   `json:"judge_status,omitempty"`
	RunnerStatus      string   `json:"runner_status,omitempty"`
	PassedCount       int      `json:"passed_count,omitempty"`
	TotalCount        int      `json:"total_count,omitempty"`
	Error             string   `json:"error,omitempty"`
}

type ServiceStatusMap struct {
	Compiler string `json:"compiler"`
	AI       string `json:"ai"`
}

type StructuredAnalysisResult struct {
	OwenRAG                map[string]any          `json:"owen_rag,omitempty"`
	Compiler               CompilerAnalysisSummary `json:"compiler"`
	ExecutionVerdict       string                  `json:"execution_verdict,omitempty"`
	VerdictSource          string                  `json:"verdict_source,omitempty"`
	DiagnosticDisagreement bool                    `json:"diagnostic_disagreement,omitempty"`
	ConsensusStatus        string                  `json:"consensus_status,omitempty"`
	ConsensusLabel         string                  `json:"consensus_label,omitempty"`
	ModelLabelStatus       string                  `json:"model_label_status,omitempty"`
	ModelLabelReason       string                  `json:"model_label_reason,omitempty"`
	ModelVersion           map[string]string       `json:"model_version,omitempty"`
	PipelineVersion        string                  `json:"pipeline_version"`
	AnalysisTimeMs         int64                   `json:"analysis_time_ms"`
	ServiceStatus          ServiceStatusMap        `json:"service_status"`
}

type SubmitResponse struct {
	Submission models.Submission        `json:"submission"`
	Analysis   StructuredAnalysisResult `json:"analysis"`
	Compiler   *CompilerResult          `json:"compiler,omitempty"`
}

type SubmissionAIAnalysis struct {
	Annotations          []models.ErrorAnnotation
	OwenReport           map[string]any
	AnalysisStatus       string
	CurrentLabel         string
	LabelSource          string
	FinalLabel           string
	FinalDiagnosticLabel string
	FinalLabelSource     string
	ConsensusLabel       string
	ConsensusStatus      string
	OwenStatus           string
	OwenPrediction       string
	OwenAnalysisStatus   string
	OwenEvidenceSummary  string
	HideModelPredictions bool
}

type CodeService struct {
	compiler         CompilerClient
	ai               AIClient
	submissions      *repositories.SubmissionRepository
	errorAnnotations *repositories.ErrorAnnotationRepository
	problemLimits    *ProblemLimitStore
	maxCodeBytes     int
	pipelineVersion  string
	analyzeMu        sync.Mutex
	analyzeLocks     map[int64]*sync.Mutex
}

func NewCodeService(
	compiler CompilerClient,
	ai AIClient,
	submissions *repositories.SubmissionRepository,
	maxCodeBytes int,
	pipelineVersion string,
) *CodeService {
	return &CodeService{
		compiler:        compiler,
		ai:              ai,
		submissions:     submissions,
		problemLimits:   NewProblemLimitStore(""),
		maxCodeBytes:    maxCodeBytes,
		pipelineVersion: pipelineVersion,
		analyzeLocks:    make(map[int64]*sync.Mutex),
	}
}

func (s *CodeService) SetProblemLimitStore(store *ProblemLimitStore) {
	s.problemLimits = store
}

// GetProblemLimits returns an isolated copy of time/memory limits for problemID.
func (s *CodeService) GetProblemLimits(problemID string) ProblemLimits {
	if s.problemLimits == nil {
		s.problemLimits = NewProblemLimitStore("")
	}
	return s.problemLimits.Resolve(problemID)
}

func (s *CodeService) lockSubmissionAnalysis(submissionID int64) func() {
	s.analyzeMu.Lock()
	if s.analyzeLocks == nil {
		s.analyzeLocks = make(map[int64]*sync.Mutex)
	}
	mu, ok := s.analyzeLocks[submissionID]
	if !ok {
		mu = &sync.Mutex{}
		s.analyzeLocks[submissionID] = mu
	}
	s.analyzeMu.Unlock()
	mu.Lock()
	return mu.Unlock
}

func (s *CodeService) SetErrorAnnotationRepository(repo *repositories.ErrorAnnotationRepository) {
	s.errorAnnotations = repo
}

// Run compiles and executes user code without saving anything to the submissions table.
func (s *CodeService) Run(ctx context.Context, input CodeRunInput) (CompilerResult, error) {
	lang, err := s.validateCodeInput(input.Code, input.Language, input.ProblemID, false)
	if err != nil {
		return CompilerResult{}, err
	}

	problemID := strings.TrimSpace(input.ProblemID)
	limits := s.GetProblemLimits(problemID)
	res, err := s.compiler.Execute(ctx, CompilerRequest{
		ProblemID:      problemID,
		Language:       lang,
		Code:           input.Code,
		CustomInput:    input.CustomInput,
		ExpectedOutput: input.ExpectedOutput,
		RunAll:         false,
		TimeLimitMs:    limits.TimeLimitMs,
		MemoryLimitKB:  limits.MemoryLimitKB,
	})
	if err == nil {
		if res.TimeLimitMs == 0 {
			res.TimeLimitMs = limits.TimeLimitMs
		}
		if res.MemoryLimitKB == 0 {
			res.MemoryLimitKB = limits.MemoryLimitKB
		}
		if res.LimitsSource == "" {
			res.LimitsSource = limits.Source
		}
	}
	return res, err
}

// Submit creates a processing submission, executes the compiler and initial model labeling.
func (s *CodeService) Submit(ctx context.Context, userID int64, input CodeSubmitInput) (SubmitResponse, error) {
	lang, err := s.validateCodeInput(input.Code, input.Language, input.ProblemID, true)
	if err != nil {
		return SubmitResponse{}, err
	}

	problemID := strings.TrimSpace(input.ProblemID)
	requestID := strings.TrimSpace(input.RequestID)
	if requestID != "" {
		existing, err := s.submissions.GetByRequestIDForUser(ctx, userID, requestID)
		if err == nil {
			var parsed StructuredAnalysisResult
			if existing.AnalysisResult != nil {
				_ = json.Unmarshal([]byte(*existing.AnalysisResult), &parsed)
			}
			return SubmitResponse{
				Submission: existing,
				Analysis:   parsed,
			}, nil
		}
	}

	sub, err := s.submissions.CreateProcessing(ctx, userID, input.Code, lang, problemID, requestID)
	if err != nil {
		if errors.Is(err, repositories.ErrDuplicateRequestID) && requestID != "" {
			existing, getErr := s.submissions.GetByRequestIDForUser(ctx, userID, requestID)
			if getErr == nil {
				var parsed StructuredAnalysisResult
				if existing.AnalysisResult != nil {
					_ = json.Unmarshal([]byte(*existing.AnalysisResult), &parsed)
				}
				return SubmitResponse{
					Submission: existing,
					Analysis:   parsed,
				}, nil
			}
		}
		return SubmitResponse{}, fmt.Errorf("create processing submission: %w", err)
	}

	started := time.Now()
	svcStatus := ServiceStatusMap{Compiler: "ok", AI: "skipped"}
	var errParts []string

	// 1. Run Compiler Service with per-problem limits (Submit only grades & persists; AI Analysis is triggered on demand by user)
	limits := s.GetProblemLimits(problemID)
	compRes, compErr := s.compiler.Execute(ctx, CompilerRequest{
		ProblemID:     problemID,
		Language:      lang,
		Code:          input.Code,
		CustomInput:   input.CustomInput,
		RunAll:        true,
		TimeLimitMs:   limits.TimeLimitMs,
		MemoryLimitKB: limits.MemoryLimitKB,
	})
	if compErr == nil {
		if compRes.TimeLimitMs == 0 {
			compRes.TimeLimitMs = limits.TimeLimitMs
		}
		if compRes.MemoryLimitKB == 0 {
			compRes.MemoryLimitKB = limits.MemoryLimitKB
		}
		if compRes.LimitsSource == "" {
			compRes.LimitsSource = limits.Source
		}
	}

	var compilerSummary CompilerAnalysisSummary
	var compileStatus string
	var compPtr *CompilerResult

	if compErr != nil {
		if errors.Is(compErr, ErrCompilerTimeout) {
			svcStatus.Compiler = "timeout"
		} else {
			svcStatus.Compiler = "error"
		}
		compileStatus = "error"
		compilerSummary = CompilerAnalysisSummary{
			Status:      "error",
			Diagnostics: []string{},
			Error:       compErr.Error(),
		}
		errParts = append(errParts, "compiler: "+compErr.Error())
	} else {
		compPtr = &compRes
		compileStatus = compRes.CompileStatus
		compilerSummary = CompilerAnalysisSummary{
			Status:            compRes.CompileStatus,
			Verdict:           compRes.Verdict,
			Diagnostics:       compRes.CompileDiagnostics,
			CompilerStderr:    compRes.Stderr,
			ExitCode:          compRes.ExitCode,
			CompileTimeMs:     compRes.CompileTimeMs,
			ExecutionTimeMs:   compRes.ExecutionTimeMs,
			PeakMemoryKB:      compRes.PeakMemoryKB,
			OutputSizeBytes:   compRes.OutputSizeBytes,
			TimeLimitMs:       compRes.TimeLimitMs,
			MemoryLimitKB:     compRes.MemoryLimitKB,
			LimitsSource:      compRes.LimitsSource,
			TerminationReason: compRes.TerminationReason,
			VerdictSource:     compRes.VerdictSource,
			JudgeStatus:       compRes.JudgeStatus,
			RunnerStatus:      compRes.RunnerStatus,
			PassedCount:       compRes.PassedCount,
			TotalCount:        compRes.TotalCount,
		}
		compilerSummary.Stdout, compilerSummary.ExpectedStdout, compilerSummary.OutputDiff =
			compilerOutputEvidence(compRes)
		if compRes.CompileStatus == "compile_error" && compRes.Stderr != "" {
			errParts = append(errParts, compRes.Stderr)
		}
	}

	executionVerdict, shouldRunModels, compilerLabel := classifyExecutionVerdict(compErr, compPtr)
	verdictSource := compilerSummary.VerdictSource
	if verdictSource == "" {
		verdictSource = canonicalVerdictSource(executionVerdict)
	}
	compilerSummary.VerdictSource = verdictSource

	analysis := StructuredAnalysisResult{
		Compiler:         compilerSummary,
		ExecutionVerdict: executionVerdict,
		VerdictSource:    verdictSource,
		ConsensusStatus:  "ABSTAIN",
		ModelVersion:     make(map[string]string),
		PipelineVersion:  s.pipelineVersion,
		ServiceStatus:    svcStatus,
	}

	var modelVersionStr string
	modelPredictions := make(map[string]ModelPrediction, len(requiredModelPredictions))
	currentLabel := ""
	modelLabelSource := ""
	finalLabel := ""
	finalLabelSource := ""
	consensusOutcome := ConsensusOutcome{Status: "ABSTAIN"}
	historyStage := "COMPILER/JUDGE"
	historyEvidence := ""
	var modelPredictionsJSON string

	if !shouldRunModels {
		svcStatus.AI = "skipped"
		switch executionVerdict {
		case "COMPILATION_ERROR":
			currentLabel = compilerLabel
			finalLabel = "COMPILATION_ERROR"
			finalLabelSource = "COMPILER/JUDGE"
			analysis.ModelLabelStatus = "skipped_compile_error"
			analysis.ModelLabelReason = "compilation error determined by compiler verdict"
			historyEvidence = "Compilation error from compiler diagnostics"
		case "ACCEPTED":
			analysis.ModelLabelStatus = "accepted_no_error"
			analysis.ModelLabelReason = "code accepted; no error diagnostic label assigned"
			historyEvidence = "All test cases passed"
		case "MEMORY_LIMIT_EXCEEDED":
			currentLabel = "memory_limit_exceeded"
			finalLabel = "MEMORY_LIMIT_EXCEEDED"
			finalLabelSource = "COMPILER/JUDGE"
			analysis.ModelLabelStatus = "skipped_memory_limit_exceeded"
			analysis.ModelLabelReason = "memory limit exceeded determined by memory monitor"
			historyEvidence = "Process exceeded configured memory limit"
		case "PRESENTATION_ERROR":
			currentLabel = "presentation_error"
			finalLabel = "PRESENTATION_ERROR"
			finalLabelSource = "COMPILER/JUDGE"
			analysis.ModelLabelStatus = "skipped_presentation_error"
			analysis.ModelLabelReason = "presentation error determined by output checker"
			historyEvidence = "Content matched but formatting differed"
		case "OUTPUT_LIMIT_EXCEEDED":
			currentLabel = "output_limit_exceeded"
			finalLabel = "OUTPUT_LIMIT_EXCEEDED"
			finalLabelSource = "COMPILER/JUDGE"
			analysis.ModelLabelStatus = "skipped_output_limit_exceeded"
			analysis.ModelLabelReason = "output limit exceeded determined by output monitor"
			historyEvidence = "Process exceeded configured output limit"
		case "INTERNAL_ERROR":
			analysis.ModelLabelStatus = "skipped_internal_error"
			analysis.ModelLabelReason = "execution service internal error; no user error label assigned"
		default:
			analysis.ModelLabelStatus = "skipped_unknown_verdict"
			analysis.ModelLabelReason = "execution verdict unknown; insufficient evidence to label"
		}
	} else if s.ai != nil {
		diagnostics := strings.Join(compilerSummary.Diagnostics, "\n")
		if compPtr != nil && compPtr.Stderr != "" && !strings.Contains(diagnostics, compPtr.Stderr) {
			diagnostics = strings.TrimSpace(diagnostics + "\n" + compPtr.Stderr)
		}
		modelCtx, cancelModels := context.WithTimeout(ctx, 90*time.Second)
		modelResult, modelErr := s.ai.Predict(modelCtx, AIPredictRequest{
			Code:               input.Code,
			CompilerMessage:    diagnostics,
			CompilerStderr:     diagnostics,
			ProblemDescription: input.ProblemDescription,
			SampleInput:        input.SampleInput,
			SampleOutput:       input.SampleOutput,
			Stdout:             compilerSummary.Stdout,
			ExpectedStdout:     compilerSummary.ExpectedStdout,
			OutputDiff:         compilerSummary.OutputDiff,
			ExitCode:           compilerSummary.ExitCode,
			SubmissionID:       fmt.Sprintf("%d", sub.ID),
			Verdict:            compilerSummary.Verdict,
			SubmissionVerdict:  compilerSummary.Verdict,
			Stage:              "models",
		})
		cancelModels()
		if modelErr != nil {
			svcStatus.AI = "unavailable"
			analysis.ModelLabelStatus = "abstain"
			analysis.ModelLabelReason = modelErr.Error()
		} else {
			for name, prediction := range modelResult.ModelPredictions {
				modelPredictions[name] = prediction
				if prediction.ModelVersion != "" {
					analysis.ModelVersion[name] = prediction.ModelVersion
				}
			}
			for name, version := range modelResult.ModelVersion {
				if version != "" {
					analysis.ModelVersion[name] = version
				}
			}
			consensusOutcome = evaluateThreeModelConsensus(modelPredictions, executionVerdict)
			analysis.ConsensusStatus = consensusOutcome.Status
			analysis.ConsensusLabel = consensusOutcome.ConsensusLabel
			analysis.ModelLabelReason = consensusOutcome.Reason
			historyStage = "CONSENSUS"
			switch consensusOutcome.Status {
			case "AGREED":
				currentLabel = consensusOutcome.CanonicalLabel
				modelLabelSource = "models"
				finalLabel = consensusOutcome.ConsensusLabel
				finalLabelSource = "CONSENSUS"
				analysis.ModelLabelStatus = "assigned"
				historyEvidence = "Unanimous 3-model consensus"
			case "DISAGREED":
				analysis.ModelLabelStatus = "no_consensus"
				historyEvidence = consensusOutcome.Reason
			default:
				analysis.ModelLabelStatus = "abstain"
				historyEvidence = consensusOutcome.Reason
			}
			availableCount := 0
			for _, name := range requiredModelPredictions {
				if modelPredictions[name].Available {
					availableCount++
				}
			}
			switch {
			case availableCount == len(requiredModelPredictions):
				svcStatus.AI = "ok"
			case availableCount > 0:
				svcStatus.AI = "partial"
			default:
				svcStatus.AI = "unavailable"
			}
		}
	}
	modelPredictionsBytes, err := json.Marshal(modelPredictions)
	if err != nil {
		return SubmitResponse{}, fmt.Errorf("marshal model predictions: %w", err)
	}
	modelPredictionsJSON = string(modelPredictionsBytes)
	if len(analysis.ModelVersion) > 0 {
		parts := make([]string, 0, len(analysis.ModelVersion))
		for _, name := range requiredModelPredictions {
			if version := analysis.ModelVersion[name]; version != "" {
				parts = append(parts, name+":"+version)
			}
		}
		modelVersionStr = strings.Join(parts, ";")
	}
	analysis.ServiceStatus = svcStatus
	analysis.AnalysisTimeMs = time.Since(started).Milliseconds()

	// Determine overall submission status strictly from execution/compiler result.
	overallStatus := "completed"
	switch {
	case compErr != nil || executionVerdict == "INTERNAL_ERROR":
		overallStatus = "failed"
	case compileStatus == "compile_error":
		overallStatus = "compile_error"
	}

	analysisJSONBytes, err := json.Marshal(analysis)
	if err != nil {
		return SubmitResponse{}, fmt.Errorf("marshal analysis result: %w", err)
	}
	analysisJSON := string(analysisJSONBytes)

	var errSummaryPtr *string
	if len(errParts) > 0 {
		joined := strings.Join(errParts, " | ")
		if len(joined) > 2000 {
			joined = joined[:2000]
		}
		errSummaryPtr = &joined
	}

	var modelVersionPtr *string
	if modelVersionStr != "" {
		modelVersionPtr = &modelVersionStr
	}

	updateCtx, cancelUpdate := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancelUpdate()

	updatedSub, updateErr := s.submissions.UpdateResultWithPipeline(updateCtx, repositories.SubmissionLabelPipelineUpdate{
		SubmissionID:         sub.ID,
		UserID:               userID,
		Status:               overallStatus,
		CompileStatus:        &compileStatus,
		AnalysisResult:       &analysisJSON,
		ErrorSummary:         errSummaryPtr,
		ModelVersion:         modelVersionPtr,
		ModelPredictionsJSON: &modelPredictionsJSON,
		ExecutionVerdict:     executionVerdict,
		ASTNNLabel:           consensusOutcome.ASTNNLabel,
		CodeBERTLabel:        consensusOutcome.CodeBERTLabel,
		ClassifierLabel:      consensusOutcome.ClassifierLabel,
		ConsensusLabel:       consensusOutcome.ConsensusLabel,
		ConsensusStatus:      consensusOutcome.Status,
		FinalLabel:           finalLabel,
		FinalLabelSource:     finalLabelSource,
		CurrentLabel:         currentLabel,
		LabelSource:          modelLabelSource,
		HistoryStage:         historyStage,
		HistoryEvidence:      historyEvidence,
	})
	if updateErr != nil {
		log.Printf(
			"event=labeling_save_error submission_id=%d current_label=%q label_source=%q status=%q err=%q",
			sub.ID, currentLabel, modelLabelSource, analysis.ModelLabelStatus, updateErr.Error(),
		)
		return SubmitResponse{}, fmt.Errorf("update submission result: %w", updateErr)
	}

	log.Printf(
		"event=labeling_completed submission_id=%d astnn=%q codebert=%q codeclassifier=%q current_label=%q label_source=%q model_label_status=%q reason=%q ai_service_status=%q",
		updatedSub.ID,
		formatModelPredictionLog(modelPredictions["astnn"]),
		formatModelPredictionLog(modelPredictions["codebert"]),
		formatModelPredictionLog(modelPredictions["codeclassifier"]),
		updatedSub.CurrentLabel,
		updatedSub.LabelSource,
		analysis.ModelLabelStatus,
		analysis.ModelLabelReason,
		svcStatus.AI,
	)

	return SubmitResponse{
		Submission: updatedSub,
		Analysis:   analysis,
		Compiler:   compPtr,
	}, nil
}

func (s *CodeService) GetSubmissionStats(ctx context.Context, userID int64) (repositories.SubmissionStats, error) {
	return s.submissions.StatsByUser(ctx, userID)
}

func (s *CodeService) GetLabeledErrorStats(ctx context.Context, userID int64) (repositories.LabeledErrorStats, error) {
	return s.submissions.LabeledErrorStatsByUser(ctx, userID)
}

func (s *CodeService) GetProblemStatuses(ctx context.Context, userID int64) (repositories.ProblemStatusSummary, error) {
	return s.submissions.ProblemStatusesByUser(ctx, userID)
}

func (s *CodeService) ListSubmissions(
	ctx context.Context,
	userID int64,
	statusFilter string,
	page int,
	limit int,
) ([]models.Submission, int, error) {
	if page < 1 {
		page = 1
	}
	if limit < 1 || limit > 100 {
		limit = 20
	}
	offset := (page - 1) * limit
	return s.submissions.ListByUser(ctx, userID, strings.TrimSpace(statusFilter), limit, offset)
}

func (s *CodeService) GetSubmission(ctx context.Context, submissionID, userID int64) (models.Submission, error) {
	return s.submissions.GetByIDForUser(ctx, submissionID, userID)
}

func (s *CodeService) DeleteSubmission(ctx context.Context, submissionID, userID int64) error {
	return s.submissions.DeleteByIDForUser(ctx, submissionID, userID)
}

func (s *CodeService) AnalyzeSubmission(ctx context.Context, submissionID, userID int64) (SubmissionAIAnalysis, error) {
	if s.errorAnnotations == nil {
		return SubmissionAIAnalysis{}, fmt.Errorf("error annotation repository unavailable")
	}

	unlock := s.lockSubmissionAnalysis(submissionID)
	defer unlock()

	started := time.Now()
	requestID := fmt.Sprintf("owen-%d-%d", submissionID, started.UnixNano())

	sub, err := s.submissions.GetByIDForUser(ctx, submissionID, userID)
	if err != nil {
		return SubmissionAIAnalysis{}, err
	}

	var analysis StructuredAnalysisResult
	if sub.AnalysisResult != nil {
		if err := json.Unmarshal([]byte(*sub.AnalysisResult), &analysis); err != nil {
			return SubmissionAIAnalysis{}, fmt.Errorf("decode submission analysis: %w", err)
		}
	}

	compilerMessage := strings.Join(analysis.Compiler.Diagnostics, "\n")
	if analysis.Compiler.CompilerStderr != "" &&
		!strings.Contains(compilerMessage, analysis.Compiler.CompilerStderr) {
		compilerMessage = strings.TrimSpace(compilerMessage + "\n" + analysis.Compiler.CompilerStderr)
	}
	verdict := strings.TrimSpace(analysis.Compiler.Verdict)
	if verdict == "" {
		verdict = sub.Status
	}

	modelPredictions := make(map[string]ModelPrediction)
	if len(sub.ModelPredictions) > 0 {
		if err := json.Unmarshal(sub.ModelPredictions, &modelPredictions); err != nil {
			return SubmissionAIAnalysis{}, fmt.Errorf("decode saved model predictions: %w", err)
		}
	}

	log.Printf(
		"event=owen_analysis_start request_id=%s submission_id=%d current_label=%q label_source=%q verdict=%q exec_verdict=%q",
		requestID, sub.ID, sub.CurrentLabel, sub.LabelSource, verdict, sub.ExecutionVerdict,
	)

	execVerdict := strings.TrimSpace(sub.ExecutionVerdict)
	if execVerdict == "" {
		execVerdict = strings.TrimSpace(analysis.ExecutionVerdict)
	}
	if execVerdict == "" {
		switch normalizePrimaryLabel(verdict) {
		case "accepted":
			execVerdict = "ACCEPTED"
		case "compile_error":
			execVerdict = "COMPILATION_ERROR"
		case "wrong_answer":
			execVerdict = "WRONG_ANSWER"
		case "presentation_error":
			execVerdict = "PRESENTATION_ERROR"
		case "output_limit_exceeded":
			execVerdict = "OUTPUT_LIMIT_EXCEEDED"
		case "time_limit_exceeded":
			execVerdict = "TIME_LIMIT_EXCEEDED"
		case "memory_limit_exceeded":
			execVerdict = "MEMORY_LIMIT_EXCEEDED"
		case "runtime_error":
			execVerdict = "RUNTIME_ERROR"
		default:
			execVerdict = "UNKNOWN"
		}
	}
	hasEvidence := strings.TrimSpace(compilerMessage) != "" ||
		strings.TrimSpace(analysis.Compiler.Stdout) != "" ||
		strings.TrimSpace(analysis.Compiler.ExpectedStdout) != "" ||
		strings.TrimSpace(analysis.Compiler.OutputDiff) != ""

	if allowed, skipReason := ShouldCallOwen(execVerdict, sub.FinalLabelSource, hasEvidence); !allowed {
		log.Printf(
			"event=owen_analysis_skipped request_id=%s submission_id=%d exec_verdict=%q reason=%q",
			requestID, sub.ID, execVerdict, skipReason,
		)
		savedAnnotations, _ := s.errorAnnotations.ListForSubmission(ctx, sub.ID, userID)
		return SubmissionAIAnalysis{
			Annotations: savedAnnotations,
			OwenReport: map[string]any{
				"analysis_status":       "skipped",
				"classification_status": "skipped",
				"primary_label":         "unknown",
				"skip_reason":           skipReason,
			},
			AnalysisStatus:       "skipped",
			CurrentLabel:         sub.CurrentLabel,
			LabelSource:          sub.LabelSource,
			FinalLabel:           sub.FinalLabel,
			FinalDiagnosticLabel: sub.FinalDiagnosticLabel,
			FinalLabelSource:     sub.FinalLabelSource,
			ConsensusLabel:       sub.ConsensusLabel,
			ConsensusStatus:      sub.ConsensusStatus,
			OwenStatus:           sub.OwenStatus,
			OwenPrediction:       sub.OwenPrediction,
			OwenAnalysisStatus:   "SKIPPED",
			OwenEvidenceSummary:  sub.OwenEvidenceSummary,
			HideModelPredictions: sub.HideModelPredictions,
		}, nil
	}

	var result AIPredictResult
	var analysisErr error
	if s.ai != nil {
		result, analysisErr = s.ai.Predict(ctx, AIPredictRequest{
			Code:              sub.SourceCode,
			CompilerMessage:   compilerMessage,
			CompilerStderr:    analysis.Compiler.CompilerStderr,
			Stdout:            analysis.Compiler.Stdout,
			ExpectedStdout:    analysis.Compiler.ExpectedStdout,
			OutputDiff:        analysis.Compiler.OutputDiff,
			ExitCode:          analysis.Compiler.ExitCode,
			ModelPredictions:  modelPredictions,
			ConsensusLabel:    sub.ConsensusLabel,
			ConsensusStatus:   sub.ConsensusStatus,
			SubmissionID:      fmt.Sprintf("%d", sub.ID),
			Verdict:           verdict,
			SubmissionVerdict: verdict,
			Stage:             "owen",
		})
	} else {
		analysisErr = fmt.Errorf("AI analysis service unavailable")
	}
	if result.OwenRAG == nil {
		result.OwenRAG = make(map[string]any)
	}
	if analysisErr != nil {
		result.OwenRAG["analysis_status"] = "error"
		result.OwenRAG["error"] = analysisErr.Error()
		result.OwenRAG["labels"] = []any{}
	}

	rawAnnotations := make([]models.ErrorAnnotation, 0)
	rawOwenLabel, _ := result.OwenRAG["primary_label"].(string)
	normalizedOwen := NormalizeOwenLabel(rawOwenLabel)
	owenLabel := ""
	if IsValidOwenConclusion(normalizedOwen) && hasValidOwenPrimaryLabel(result.OwenRAG) &&
		isCompatibleWithCompiler(normalizedOwen, verdict) {
		owenLabel = normalizedOwen
	} else {
		normalizedOwen = OwenLabelUnknown
	}
	fallbackLabel := ""
	fallbackSource := ""
	if owenLabel == "" {
		fallbackLabel, fallbackSource = fallbackSubmissionLabel(sub, analysis, verdict, modelPredictions)
	}

	if report, ok := result.OwenRAG["error_annotations"].([]any); ok && owenLabel != "" {
		for _, raw := range report {
			item, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			annotation, valid := validateErrorAnnotation(item, sub.SourceCode)
			if valid && annotation.LabelID == owenLabel {
				rawAnnotations = append(rawAnnotations, annotation)
			}
		}
	}

	owenStatusRaw := strings.ToLower(strings.TrimSpace(fmt.Sprint(result.OwenRAG["analysis_status"])))
	owenFailed := analysisErr != nil || owenStatusRaw == "error"
	owenAnalysisStatus := "unknown"
	owenSemanticStatus := "UNKNOWN"
	if owenFailed {
		owenAnalysisStatus = "unknown"
		owenSemanticStatus = "FAILED"
	} else if owenLabel != "" {
		owenAnalysisStatus = "completed"
		owenSemanticStatus = "COMPLETED"
	}
	modelName := ""
	if result.ModelVersion != nil {
		modelName = result.ModelVersion["owen"]
	}
	pipelineVersion := result.PipelineVersion
	if pipelineVersion == "" {
		pipelineVersion = s.pipelineVersion
	}

	reportJSONStr := ""
	if !(owenFailed && sub.OwenLabel != "") {
		reportJSON, err := json.Marshal(result.OwenRAG)
		if err != nil {
			return SubmissionAIAnalysis{}, fmt.Errorf("marshal Owen report: %w", err)
		}
		reportJSONStr = string(reportJSON)
	}

	owenEvidenceRaw, _ := result.OwenRAG["primary_label_evidence"].(string)
	owenEvidence := TruncateEvidenceSummary(owenEvidenceRaw)
	// Owen's final diagnostic label is strictly its 4-label conclusion (never a taxonomy ID).
	owenDiagnostic := owenLabel

	officialCanonical := normalizePrimaryLabel(execVerdict)
	disagreement := owenLabel != "" && officialCanonical != "" && owenLabel != officialCanonical
	effectiveCanonicalLabel := owenLabel
	if disagreement {
		result.OwenRAG["diagnostic_disagreement"] = true
		result.OwenRAG["official_execution_verdict"] = execVerdict
		// Preserve the authoritative execution verdict for current_label/statistics
		// rather than letting Owen overwrite e.g. TLE with WA.
		effectiveCanonicalLabel = ""
		fallbackLabel = officialCanonical
		if fallbackSource == "" {
			fallbackSource = "judge"
		}
		log.Printf(
			"event=owen_judge_disagreement request_id=%s submission_id=%d official_verdict=%q owen_prediction=%q action=preserve_official_verdict",
			requestID, sub.ID, execVerdict, owenLabel,
		)
	}

	owenStatus := "FAILED"
	if !owenFailed {
		if owenAnalysisStatus == "completed" {
			owenStatus = "SUCCESS"
		} else if classificationStatus, _ := result.OwenRAG["classification_status"].(string); classificationStatus != "" && classificationStatus != "error" {
			owenStatus = "SUCCESS"
		}
	}

	if err := s.errorAnnotations.ApplyOwenPipelineResult(ctx, repositories.OwenPipelineUpdate{
		SubmissionID:       sub.ID,
		UserID:             userID,
		AnalysisStatus:     owenAnalysisStatus,
		ModelName:          modelName,
		PipelineVersion:    pipelineVersion,
		CanonicalLabel:     effectiveCanonicalLabel,
		DiagnosticLabel:    owenDiagnostic,
		OwenPrediction:     normalizedOwen,
		OwenAnalysisStatus: owenSemanticStatus,
		FallbackLabel:      fallbackLabel,
		FallbackSource:     fallbackSource,
		OwenStatus:         owenStatus,
		Evidence:           owenEvidence,
		ReportJSON:         reportJSONStr,
		Annotations:        rawAnnotations,
	}); err != nil {
		log.Printf(
			"event=owen_analysis_end request_id=%s submission_id=%d duration_ms=%d ai_status=%q db_status=error err=%q",
			requestID, sub.ID, time.Since(started).Milliseconds(), owenStatusRaw, err.Error(),
		)
		return SubmissionAIAnalysis{}, err
	}
	savedAnnotations, err := s.errorAnnotations.ListForSubmission(ctx, sub.ID, userID)
	if err != nil {
		return SubmissionAIAnalysis{}, err
	}
	updated, err := s.submissions.GetByIDForUser(ctx, sub.ID, userID)
	if err != nil {
		return SubmissionAIAnalysis{}, err
	}

	ragStatus, _ := result.OwenRAG["rag_status"].(string)
	ollamaStatus, _ := result.OwenRAG["ollama_status"].(string)
	errMsg := ""
	if analysisErr != nil {
		errMsg = analysisErr.Error()
	} else if e, ok := result.OwenRAG["error"].(string); ok {
		errMsg = e
	}
	log.Printf(
		"event=owen_analysis_end request_id=%s submission_id=%d duration_ms=%d ai_status=%q rag_status=%q ollama_status=%q owen_label=%q owen_prediction=%q current_label=%q label_source=%q db_status=ok err=%q",
		requestID, sub.ID, time.Since(started).Milliseconds(), owenStatusRaw, ragStatus, ollamaStatus, owenLabel, normalizedOwen, updated.CurrentLabel, updated.LabelSource, errMsg,
	)

	return SubmissionAIAnalysis{
		Annotations:          savedAnnotations,
		OwenReport:           result.OwenRAG,
		AnalysisStatus:       owenAnalysisStatus,
		CurrentLabel:         updated.CurrentLabel,
		LabelSource:          updated.LabelSource,
		FinalLabel:           updated.FinalLabel,
		FinalDiagnosticLabel: updated.FinalDiagnosticLabel,
		FinalLabelSource:     updated.FinalLabelSource,
		ConsensusLabel:       updated.ConsensusLabel,
		ConsensusStatus:      updated.ConsensusStatus,
		OwenStatus:           updated.OwenStatus,
		OwenPrediction:       updated.OwenPrediction,
		OwenAnalysisStatus:   updated.OwenAnalysisStatus,
		OwenEvidenceSummary:  updated.OwenEvidenceSummary,
		HideModelPredictions: updated.HideModelPredictions,
	}, nil
}

func compilerOutputEvidence(result CompilerResult) (stdout, expected, diff string) {
	stdout = result.Stdout
	for _, test := range result.Tests {
		if test.Status == "PASSED" || test.Status == "ACCEPTED" {
			continue
		}
		if test.Stdout != "" {
			stdout = test.Stdout
		}
		expected = test.ExpectedStdout
		diff = fmt.Sprintf("Test case %d: expected output and actual output differ.", test.Case)
		if len(expected) > 2000 {
			expected = expected[:2000]
		}
		if len(stdout) > 2000 {
			stdout = stdout[:2000]
		}
		return stdout, expected, diff
	}
	if len(stdout) > 2000 {
		stdout = stdout[:2000]
	}
	return stdout, expected, diff
}

func fallbackSubmissionLabel(
	sub models.Submission,
	analysis StructuredAnalysisResult,
	verdict string,
	predictions map[string]ModelPrediction,
) (string, string) {
	// Never overwrite an existing valid current_label when Owen fails or is uncertain.
	if existing := normalizePrimaryLabel(sub.CurrentLabel); models.IsPrimaryLabel(existing) {
		return existing, sub.LabelSource
	}
	official := normalizePrimaryLabel(verdict)
	if official == "" {
		official = normalizePrimaryLabel(sub.Status)
	}
	if analysis.Compiler.Status == "compile_error" ||
		strings.EqualFold(strings.TrimSpace(pointerValue(sub.CompileStatus)), "compile_error") {
		official = "compile_error"
	}
	if official == "wrong_answer" && analysis.Compiler.Stdout != "" &&
		analysis.Compiler.ExpectedStdout != "" &&
		analysis.Compiler.Stdout != analysis.Compiler.ExpectedStdout &&
		strings.Join(strings.Fields(analysis.Compiler.Stdout), "") ==
			strings.Join(strings.Fields(analysis.Compiler.ExpectedStdout), "") {
		official = "presentation_error"
	}
	if official == "" && analysis.Compiler.ExitCode != 0 {
		official = "runtime_error"
	}
	if official != "" && official != "accepted" {
		return official, ""
	}
	if official == "accepted" {
		return "accepted", ""
	}
	if sub.LabelSource == "models" {
		if label := normalizePrimaryLabel(sub.CurrentLabel); models.IsPrimaryLabel(label) {
			return label, "models"
		}
	}
	if label, _ := aggregateModelPredictions(predictions, verdict); label != "" {
		return label, "models"
	}
	return "", ""
}

func formatModelPredictionLog(p ModelPrediction) string {
	if !p.Available {
		if p.Reason != "" {
			return "unavailable:" + p.Reason
		}
		return "unavailable"
	}
	return fmt.Sprintf("%s(%.3f)", p.Label, p.Confidence)
}

func canonicalVerdictSource(executionVerdict string) string {
	switch strings.ToUpper(strings.TrimSpace(executionVerdict)) {
	case "ACCEPTED":
		return "judge"
	case "COMPILATION_ERROR":
		return "compiler"
	case "WRONG_ANSWER", "PRESENTATION_ERROR":
		return "output_checker"
	case "RUNTIME_ERROR", "TIME_LIMIT_EXCEEDED":
		return "runtime_monitor"
	case "MEMORY_LIMIT_EXCEEDED":
		return "memory_monitor"
	case "OUTPUT_LIMIT_EXCEEDED":
		return "output_monitor"
	case "INTERNAL_ERROR":
		return "internal_error"
	default:
		return "unresolved"
	}
}

func pointerValue(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func hasValidOwenPrimaryLabel(report map[string]any) bool {
	classificationStatus, _ := report["classification_status"].(string)
	if classificationStatus != "classified" {
		return false
	}
	insufficientEvidence, hasEvidenceStatus := report["insufficient_evidence"].(bool)
	needsReview, hasReviewStatus := report["needs_review"].(bool)
	if !hasEvidenceStatus || insufficientEvidence || !hasReviewStatus || needsReview {
		return false
	}
	evidence, _ := report["primary_label_evidence"].(string)
	return strings.TrimSpace(evidence) != ""
}

func isCompatibleWithCompiler(label, verdict string) bool {
	official := normalizePrimaryLabel(verdict)
	if official == "compile_error" && label != "compile_error" {
		return false
	}
	if label == "compile_error" && official != "" && official != "compile_error" {
		return false
	}
	return label != "accepted" || official == "accepted"
}

func (s *CodeService) GetErrorAnnotations(ctx context.Context, submissionID, userID int64) ([]models.ErrorAnnotation, error) {
	if s.errorAnnotations == nil {
		return []models.ErrorAnnotation{}, nil
	}
	return s.errorAnnotations.ListForSubmission(ctx, submissionID, userID)
}

func validateErrorAnnotation(item map[string]any, sourceCode string) (models.ErrorAnnotation, bool) {
	labelID, _ := item["label_id"].(string)
	labelID = normalizePrimaryLabel(labelID)
	validLabels := map[string]bool{
		"accepted": true, "wrong_answer": true, "presentation_error": true,
		"runtime_error": true, "time_limit_exceeded": true,
		"memory_limit_exceeded": true, "output_limit_exceeded": true,
	}
	if !validLabels[labelID] {
		return models.ErrorAnnotation{}, false
	}

	source, _ := item["evidence_source"].(string)
	source = strings.ToLower(strings.TrimSpace(source))
	validSources := map[string]bool{
		"compiler": true, "compiler_diagnostic": true, "runtime_test": true,
		"ml_model": true, "llm_explanation": true,
	}
	if !validSources[source] {
		return models.ErrorAnnotation{}, false
	}

	totalLines := len(strings.Split(strings.ReplaceAll(sourceCode, "\r\n", "\n"), "\n"))
	annotation := models.ErrorAnnotation{
		LabelID:        labelID,
		EvidenceSource: source,
		ConfidenceNote: stringValue(item["confidence_note"]),
		Reason:         stringValue(item["reason"]),
		AnalysisStatus: "completed",
	}
	lineStart, okStart := item["line_start"].(float64)
	lineEnd, okEnd := item["line_end"].(float64)
	if okStart && okEnd {
		start, end := int(lineStart), int(lineEnd)
		if start >= 1 && end >= start && end <= totalLines {
			annotation.LineStart = &start
			annotation.LineEnd = &end
		}
	}
	if annotation.Reason == "" {
		return models.ErrorAnnotation{}, false
	}
	return annotation, true
}

func stringValue(value any) string {
	text, _ := value.(string)
	return strings.TrimSpace(text)
}

func (s *CodeService) validateCodeInput(code, language, problemID string, requireProblemID bool) (string, error) {
	if strings.TrimSpace(code) == "" {
		return "", fmt.Errorf("%w: code must not be empty", ErrInvalidInput)
	}
	if len(code) > s.maxCodeBytes {
		return "", fmt.Errorf("%w: code exceeds maximum size (%d bytes)", ErrInvalidInput, s.maxCodeBytes)
	}

	lang := strings.ToLower(strings.TrimSpace(language))
	if lang == "" {
		lang = "cpp"
	}
	if lang != "cpp" && lang != "c++" {
		return "", fmt.Errorf("%w: unsupported language %q (only cpp is supported)", ErrInvalidInput, language)
	}

	pid := strings.TrimSpace(problemID)
	if requireProblemID && pid == "" {
		return "", fmt.Errorf("%w: problem_id is required", ErrInvalidInput)
	}
	if pid != "" && !problemIDRegex.MatchString(pid) {
		return "", fmt.Errorf("%w: invalid problem_id format (expected pXXXXX)", ErrInvalidInput)
	}

	return "cpp", nil
}
