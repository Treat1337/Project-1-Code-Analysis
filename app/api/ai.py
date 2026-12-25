"""
app/api/ai.py — AI/LLM and ML model endpoints.

Extracted from server.py and app/main.py. Preserves:
  POST /api/ai-feedback   (Ollama proxy — from server.py)
  POST /feedback          (Qwen/OpenAI feedback — from app/main.py)
  POST /classify          (CodeClassifier — from app/main.py)
  POST /api/models/predict (all 3 models — from app/main.py)
  POST /learning/trace    (Knowledge tracer — from app/main.py)
  POST /misconceptions/analyze (Misconception detector — from app/main.py)
  GET  /knowledge/search  (Knowledge base search — from app/main.py)
"""
from __future__ import annotations

import re
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import APIRouter, Depends, HTTPException

from app.api.security import require_internal_or_loopback

from app.config import (
    ASTNN_MODEL_DIR,
    CLASSIFIER_MODEL_PATH,
    CODE_NET_METADATA,
    CODEBERT_MODEL_DIR,
    DATASET_DIR,
    NEURAL_MODEL_DIR,
    PROBLEM_DESCRIPTIONS,
    QWEN_BASE_URL,
    QWEN_MODEL,
)
from app.services.problem_constraints import load_problem_metadata_map, resolve_problem_context
from app.services.primary_labels import PRIMARY_LABELS
from app.schemas.schemas import (
    ApiAiRequest,
    ClassifyRequest,
    FeedbackRequest,
    KnowledgeTraceRequest,
    MisconceptionRequest,
)

router = APIRouter()
logger = logging.getLogger(__name__)

_MODEL_NAMES = ("astnn", "codebert", "codeclassifier")
_MODEL_CACHE: dict[str, tuple[Any, list[str], str]] = {}
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_PREDICTION_LOCKS = {name: threading.Lock() for name in _MODEL_NAMES}


def _load_predictor(model_name: str) -> tuple[Any, list[str], str]:
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached

        if model_name == "astnn":
            from app.services.neural_classifier import TrainedCodeClassifier

            model = TrainedCodeClassifier(ASTNN_MODEL_DIR)
            version = str(getattr(model.model, "model_version", ""))
            labels = list(getattr(model.model, "labels", []))
        elif model_name == "codebert":
            from app.services.neural_classifier import TrainedCodeClassifier

            model = TrainedCodeClassifier(CODEBERT_MODEL_DIR)
            version = str(getattr(model.model, "model_version", ""))
            labels = list(getattr(model.model, "labels", []))
        elif model_name == "codeclassifier":
            from app.services.classifier import CodeClassifier

            dataset_path = DATASET_DIR / "codenet_dataset.csv"
            model = CodeClassifier(
                dataset_path,
                neural_model_dir=Path(NEURAL_MODEL_DIR) if NEURAL_MODEL_DIR else None,
                trained_model_path=CLASSIFIER_MODEL_PATH,
            )
            if model.neural_model is not None:
                wrapped = model.neural_model.model
                labels = list(getattr(wrapped, "labels", []))
                version = str(getattr(wrapped, "model_version", ""))
            elif model.pipeline is not None:
                labels = [str(label) for label in model.pipeline.named_steps["classifier"].classes_]
                version = str(CLASSIFIER_MODEL_PATH.name)
            else:
                labels = []
                version = ""
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        loaded = (model, labels, version)
        _MODEL_CACHE[model_name] = loaded
        return loaded


def _predict_single_model(request: ClassifyRequest, model_name: str) -> dict[str, Any]:
    try:
        model, supported_labels, version = _load_predictor(model_name)
        with _MODEL_PREDICTION_LOCKS[model_name]:
            prediction = model.predict(
                request.code,
                request.compiler_message,
                request.problem_description,
                request.sample_input,
                request.sample_output,
                problem_id=request.problem_id,
            ) if model_name != "codeclassifier" else model.predict(
                request.code,
                request.compiler_message,
                request.problem_description,
                request.sample_input,
                request.sample_output,
            )
        result = dict(prediction)
        result["supported_labels"] = supported_labels
        result["model_version"] = result.get("model_version") or version
        raw_label = result.get("label")
        if result.get("available"):
            if not isinstance(raw_label, str) or not raw_label.strip() or any(ch in raw_label for ch in (",", ";", "|", "\n")):
                result = {
                    "available": False,
                    "reason": f"Model returned invalid or multi-label output: {raw_label!r}",
                    "supported_labels": supported_labels,
                    "model_version": version,
                }
            else:
                clean_label = raw_label.strip()
                if supported_labels and clean_label not in supported_labels and clean_label.lower() not in {lbl.lower() for lbl in supported_labels}:
                    result = {
                        "available": False,
                        "reason": f"Model returned label {raw_label!r} outside its supported_labels {supported_labels}",
                        "supported_labels": supported_labels,
                        "model_version": version,
                    }
                elif clean_label not in PRIMARY_LABELS:
                    from app.services.taxonomy import get_valid_label_ids
                    valid_taxonomy = get_valid_label_ids(active_only=True)
                    if clean_label.upper() not in valid_taxonomy:
                        result = {
                            "available": False,
                            "reason": f"Model returned unsupported primary label: {raw_label!r}",
                            "supported_labels": supported_labels,
                            "model_version": version,
                        }
        return result
    except Exception as exc:
        logger.exception("Model inference failed for %s", model_name)
        return {
            "available": False,
            "reason": str(exc),
            "supported_labels": [],
            "model_version": "",
        }


def _extract_plain_text(html_source: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", html_source)
    import html as html_stdlib
    plain = html_stdlib.unescape(re.sub(r"\s+", " ", plain)).strip()
    return plain


# ---------------------------------------------------------------------------
# Ollama proxy (from server.py)
# ---------------------------------------------------------------------------

@router.post("/api/ai-feedback")
def api_ai_feedback(request: ApiAiRequest) -> dict[str, Any]:
    """
    Backend proxy to Ollama at /api/generate.
    Preserved from server.py — logic unchanged.
    """
    ollama_url = f"{QWEN_BASE_URL}/api/generate"
    model_tag = QWEN_MODEL

    plain_desc = _extract_plain_text(request.problem_description)
    if len(plain_desc) > 1500:
        plain_desc = plain_desc[:1500] + "..."

    prompt = (
        "You are an expert programming tutor helping a student understand why their code failed a competitive programming problem.\n"
        "Explain concisely why the solution failed and provide clear, actionable guidance to fix it without revealing the full answer code.\n\n"
        f"### Problem Description:\n{plain_desc}\n\n"
        f"### Verdict: {request.verdict}\n\n"
    )
    if request.failing_input:
        prompt += f"### Failing Input:\n```\n{request.failing_input.strip()[:600]}\n```\n\n"
    if request.expected_output:
        prompt += f"### Expected Output:\n```\n{request.expected_output.strip()[:600]}\n```\n\n"
    if request.actual_output:
        prompt += f"### Actual Output:\n```\n{request.actual_output.strip()[:600]}\n```\n\n"
    if request.stderr:
        prompt += f"### Diagnostics / Stderr:\n```\n{request.stderr.strip()[:800]}\n```\n\n"
    target_lang = "English" if (getattr(request, "output_language", "vi") == "en") else "Vietnamese"
    prompt += (
        f"### User Code ({request.language}):\n```{request.language}\n{request.code[:2000]}\n```\n\n"
        f"Output language: {target_lang}.\n"
        f"Explain the code analysis in {target_lang}. Keep technical identifiers, C++ code, and error labels unchanged.\n"
        "Please provide your explanation structured under these three headings in clean Markdown:\n"
        "### 1. Root Cause\nExplain the underlying logical or runtime error that caused this verdict.\n\n"
        "### 2. Specific Flaw\nPoint out the specific lines of code, faulty conditions, or miscalculations.\n\n"
        "### 3. Actionable Fix\nProvide step-by-step guidance on how to fix the bug (without giving away the full code solution)."
    )

    try:
        response = requests.post(
            ollama_url,
            json={"model": model_tag, "prompt": prompt, "stream": False},
            timeout=60,
        )
    except requests.exceptions.ConnectionError:
        return {
            "available": False,
            "error": f"Could not connect to Ollama at {QWEN_BASE_URL}.",
            "detail": "Ensure Ollama is running (`ollama serve`). Verify at /api/tags.",
        }
    except requests.exceptions.Timeout:
        return {
            "available": False,
            "error": "Ollama request timed out after 60 seconds.",
            "detail": "The local LLM took too long to generate a response. Please try again.",
        }
    except requests.RequestException as exc:
        return {"available": False, "error": f"Ollama request error: {exc}", "detail": str(exc)}

    if response.status_code == 404:
        available_models: list[str] = []
        try:
            tags_resp = requests.get(f"{QWEN_BASE_URL}/api/tags", timeout=5)
            if tags_resp.ok:
                available_models = [m.get("name", "") for m in tags_resp.json().get("models", [])]
        except Exception:
            pass
        return {
            "available": False,
            "error": f"Model '{model_tag}' not found (HTTP 404).",
            "detail": (
                f"Please pull '{model_tag}': ollama pull {model_tag}. "
                f"Available: {', '.join(available_models) if available_models else 'None found'}."
            ),
        }

    if not response.ok:
        return {
            "available": False,
            "error": f"Ollama returned HTTP {response.status_code}.",
            "detail": response.text[:1000],
        }

    try:
        payload = response.json()
        return {"available": True, "response": str(payload.get("response", "")).strip(), "model": model_tag}
    except ValueError as exc:
        return {"available": False, "error": "Ollama returned invalid JSON response.", "detail": str(exc)}


# ---------------------------------------------------------------------------
# LLM feedback (from app/main.py)
# ---------------------------------------------------------------------------

@router.post("/feedback")
def feedback(request: FeedbackRequest) -> dict[str, Any]:
    from app.services.feedback import LLMProviderError, explain
    from app.services.localization import localize_errors
    try:
        return explain(
            request.code,
            request.verdict,
            request.diagnostic,
            static_analysis=request.static_analysis,
            learning_context=request.learning_context,
            model_predictions=request.model_predictions,
            error_location=localize_errors(request.diagnostic, request.static_analysis, []),
        )
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# ML model classification (from app/main.py)
# ---------------------------------------------------------------------------

_PROBLEM_META_CACHE: dict[str, dict[str, Any]] | None = None


def _get_problem_context_for_request(request: ClassifyRequest) -> tuple[str, int | None, int | None]:
    global _PROBLEM_META_CACHE
    if _PROBLEM_META_CACHE is None:
        _PROBLEM_META_CACHE = load_problem_metadata_map(CODE_NET_METADATA)
    desc, tl_ms, ml_kb = resolve_problem_context(
        request.problem_id,
        descriptions_dir=PROBLEM_DESCRIPTIONS,
        metadata_map=_PROBLEM_META_CACHE,
    )
    if request.problem_description and request.problem_description.strip():
        desc = request.problem_description
    return desc, tl_ms, ml_kb


from pydantic import BaseModel, Field

class OwenAnalysisRequest(ClassifyRequest):
    analysis_mode: str = Field(default="error_analysis")
    verdict: str = Field(default="")


@router.post("/api/analysis/owen-rag", dependencies=[Depends(require_internal_or_loopback)])
def api_owen_rag_analysis(request: OwenAnalysisRequest) -> dict[str, Any]:
    """
    On-demand AI Analysis endpoint:
      - error_analysis: Owen + Label-based RAG for failing/unaccepted code
      - potential_issues: Edge cases & potential risks for Accepted code
      - optimize: Time/Space complexity, C++ Best Practices & Algorithm optimization for Accepted code
    """
    from app.services.owen_rag_pipeline import (
        analyze_accepted_optimization,
        analyze_accepted_potential_issues,
        run_owen_rag_analysis,
    )

    desc, _, _ = _get_problem_context_for_request(request)
    mode = (request.analysis_mode or "error_analysis").strip().lower()
    out_lang = (getattr(request, "output_language", "vi") or "vi").strip().lower()

    if mode == "potential_issues":
        report = analyze_accepted_potential_issues(
            code=request.code,
            problem_id=request.problem_id or "",
            problem_description=desc,
            output_language=out_lang,
        )
    elif mode == "optimize":
        report = analyze_accepted_optimization(
            code=request.code,
            problem_id=request.problem_id or "",
            problem_description=desc,
            output_language=out_lang,
        )
    else:
        report = run_owen_rag_analysis(
            code=request.code,
            problem_id=request.problem_id or "",
            original_verdict=request.verdict,
            compiler_diagnostics=request.compiler_stderr or request.compiler_message,
            problem_description=desc,
            output_language=out_lang,
        )
    logger.info(
        "event=api_owen_rag_analysis problem_id=%s mode=%s analysis_status=%s rag_status=%s duration_ms=%s",
        request.problem_id or "",
        mode,
        report.get("analysis_status", ""),
        report.get("rag_status", ""),
        report.get("analysis_time_ms", 0),
    )
    return report


@router.post("/api/models/predict", dependencies=[Depends(require_internal_or_loopback)])
def predict_models(request: ClassifyRequest) -> dict[str, Any]:
    """Run the requested model-labeling or user-triggered Owen analysis stage."""
    if request.stage == "models":
        started = time.monotonic()
        model_names = [request.model_name] if request.model_name else list(_MODEL_NAMES)
        predictions = {
            name: _predict_single_model(request, name)
            for name in model_names
        }
        versions = {
            name: str(prediction.get("model_version") or "")
            for name, prediction in predictions.items()
        }
        response: dict[str, Any] = {
            "model_predictions": predictions,
            "model_version": versions,
            "pipeline_version": "three-model-labeling-v1",
            "analysis_time_ms": round((time.monotonic() - started) * 1000),
        }
        response.update(predictions)
        logger.info(
            "event=models_predict submission_id=%s models=%s duration_ms=%d",
            request.submission_id or "",
            {k: (v.get("label") if v.get("available") else f"unavailable:{v.get('reason','')}") for k, v in predictions.items()},
            response["analysis_time_ms"],
        )
        return response

    from app.services.owen_rag_pipeline import run_owen_rag_analysis

    desc, _, _ = _get_problem_context_for_request(request)
    report = run_owen_rag_analysis(
        code=request.code,
        problem_id=request.problem_id or "",
        submission_id=request.submission_id or "live_analysis",
        original_verdict=request.submission_verdict or request.verdict or "",
        compiler_diagnostics=request.compiler_stderr or request.compiler_message,
        stdout=request.stdout,
        expected_stdout=request.expected_stdout,
        output_diff=request.output_diff,
        exit_code=request.exit_code,
        model_predictions=request.model_predictions,
        consensus_label=request.consensus_label,
        consensus_status=request.consensus_status,
        problem_description=request.problem_description or desc,
        output_language=request.output_language,
    )
    return {
        "owen_rag": report,
        "model_version": {
            "owen": report.get("model_name") or QWEN_MODEL,
            "taxonomy": report.get("taxonomy_version", "v1.0.0"),
        },
        "pipeline_version": report.get("pipeline_version", "owen-rag-v1"),
        "analysis_time_ms": report.get("analysis_time_ms", 0),
    }
