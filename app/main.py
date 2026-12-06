"""
app/main.py — FastAPI application factory.

Responsibilities:
  - Initialize FastAPI instance
  - Configure CORS (with localhost credentials support for session cookies)
  - Initialize Owen Taxonomy & Label-based RAG storage
  - Register API routers (problems, judge, ai, admin_rag)
  - Mount static files & serve index.html
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    AI_API_KEY,
    QWEN_ENABLED,
    QWEN_MODEL,
    STATIC_DIR,
    TAXONOMY_VERSION,
)
from app.services.label_rag import seed_default_rag_docs
from app.services.owen_annotator import check_owen_quota
from app.services.runner import runner_status
from app.services.taxonomy import list_labels, seed_default_taxonomy

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Code Analysis for Programming Education",
    description=(
        "Unified backend: Project_CodeNet dataset, C++ code execution, "
        "Owen static/semantic error classification, and Label-based RAG."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Initialize Taxonomy & Label-based RAG store
# ---------------------------------------------------------------------------
seed_default_taxonomy()
seed_default_rag_docs()

# ---------------------------------------------------------------------------
# Register routers
# ---------------------------------------------------------------------------
from app.api.problems import router as problems_router
from app.api.judge import router as judge_router
from app.api.ai import router as ai_router
from app.api.admin_rag import router as admin_rag_router

app.include_router(problems_router)
app.include_router(judge_router)
app.include_router(ai_router)
app.include_router(admin_rag_router)

# ---------------------------------------------------------------------------
# Static files & root
# ---------------------------------------------------------------------------
_INDEX_HTML = STATIC_DIR / "index.html"
if not _INDEX_HTML.is_file():
    _INDEX_HTML = Path(__file__).resolve().parents[1] / "index.html"


@app.get("/")
def serve_index() -> FileResponse:
    if _INDEX_HTML.is_file():
        return FileResponse(_INDEX_HTML)
    from fastapi import HTTPException
    raise HTTPException(status_code=404, detail="index.html not found")


if (STATIC_DIR / "css").is_dir() or (STATIC_DIR / "js").is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, object]:
    labels = list_labels(active_only=True)
    return {
        "status": "ok",
        "pipeline_version": "owen-rag-v1",
        "taxonomy_version": TAXONOMY_VERSION,
        "active_labels_count": len(labels),
        "runner": runner_status(),
        "llm_enabled": bool(AI_API_KEY) or QWEN_ENABLED,
        "owen": {
            "enabled": QWEN_ENABLED or bool(AI_API_KEY),
            "model": QWEN_MODEL,
            "quota": check_owen_quota(timeout=1.5),
        },
    }
