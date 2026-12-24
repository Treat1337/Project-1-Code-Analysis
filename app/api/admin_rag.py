"""
app/api/admin_rag.py — Admin-protected Taxonomy, Owen Annotation Verification,
and Per-Label RAG Document Management APIs.
"""
from __future__ import annotations

import hmac
import os
from typing import Any, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.config import DATASET_DIR, TAXONOMY_VERSION
from app.services.db_store import resolve_user_from_session_token
from app.services.label_rag import (
    add_or_update_document,
    delete_document,
    extract_text_from_upload,
    list_documents,
    retrieve_for_label,
    seed_default_rag_docs,
)
from app.services.label_verifier import (
    export_verified_dataset,
    get_audit_history,
    list_annotations,
    review_annotation,
)
from app.services.owen_annotator import (
    check_owen_quota,
    inspect_dataset_records,
    load_sample_codenet_records,
    run_batch_annotation,
)
from app.services.taxonomy import get_label, list_labels, upsert_label

router = APIRouter()


def require_admin(request: Request) -> dict[str, Any]:
    """Authenticate caller from session cookie/header, enforce CSRF for cookie writes, and enforce admin role."""
    cookie_token = request.cookies.get("ca_session") or ""
    header_token = request.headers.get("X-Session-Token") or ""
    auth_header = request.headers.get("Authorization", "")
    bearer_token = auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""

    token = cookie_token or header_token or bearer_token
    using_cookie_auth = bool(cookie_token) and not header_token and not bearer_token

    req_method = str(getattr(request, "scope", {}).get("method", "")).upper()
    if using_cookie_auth and req_method in {"POST", "PUT", "PATCH", "DELETE"}:
        csrf_cookie = request.cookies.get("ca_csrf") or ""
        csrf_header = request.headers.get("X-CSRF-Token") or ""
        if not csrf_cookie or not csrf_header or not hmac.compare_digest(csrf_header, csrf_cookie):
            raise HTTPException(status_code=403, detail="Invalid CSRF token")

    user = resolve_user_from_session_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required")
    if str(user.get("role", "user")).lower() != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return user


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class LabelUpsertRequest(BaseModel):
    label_id: str = Field(min_length=2, max_length=80)
    name_en: str = Field(min_length=2, max_length=200)
    name_vi: str = Field(min_length=2, max_length=200)
    group_name: str = Field(default="Custom", max_length=100)
    description: str = Field(min_length=3)
    detection_criteria: str = ""
    bad_example: str = ""
    good_example: str = ""
    common_causes: str = ""
    fix_guide: str = ""
    rag_topics: list[str] = Field(default_factory=list)
    is_active: bool = True
    taxonomy_version: str = TAXONOMY_VERSION


class AnnotationReviewRequest(BaseModel):
    action: Literal["ACCEPT", "REJECT", "EDIT_LABELS", "ADD_LABEL", "MARK_UNCERTAIN"]
    labels: list[dict[str, Any]] | None = None
    note: str = ""


class BatchAnnotateRequest(BaseModel):
    limit: int = Field(default=10, ge=1, le=100)
    batch_size: int = Field(default=5, ge=1, le=20)
    resume: bool = True


class RagDocumentCreateRequest(BaseModel):
    label_id: str = Field(min_length=2)
    filename: str = Field(min_length=1, max_length=200)
    file_type: str = Field(default="md", max_length=20)
    content: str = Field(min_length=1)


class RagDocumentUpdateRequest(BaseModel):
    label_id: str = Field(min_length=2)
    filename: str = Field(min_length=1, max_length=200)
    file_type: str = Field(default="md", max_length=20)
    content: str = Field(min_length=1)


# ---------------------------------------------------------------------------
# Taxonomy Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/taxonomy/labels")
def api_list_taxonomy_labels(active_only: bool = False) -> dict[str, Any]:
    seed_default_rag_docs()
    labels = list_labels(active_only=active_only)
    return {"taxonomy_version": TAXONOMY_VERSION, "labels": labels, "total": len(labels)}


@router.get("/api/taxonomy/labels/{label_id}")
def api_get_taxonomy_label(label_id: str) -> dict[str, Any]:
    seed_default_rag_docs()
    lbl = get_label(label_id)
    if not lbl:
        raise HTTPException(status_code=404, detail=f"Label '{label_id}' not found")
    docs = list_documents(label_id=label_id)
    return {"label": lbl, "documents": docs}


@router.post("/api/admin/taxonomy/labels")
def api_admin_create_label(
    payload: LabelUpsertRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    saved = upsert_label(payload.model_dump(), actor=str(admin["username"]))
    return {"label": saved}


@router.put("/api/admin/taxonomy/labels/{label_id}")
def api_admin_update_label(
    label_id: str,
    payload: LabelUpsertRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    data = payload.model_dump()
    data["label_id"] = label_id
    saved = upsert_label(data, actor=str(admin["username"]))
    return {"label": saved}


# ---------------------------------------------------------------------------
# Owen Annotation & Verification Endpoints (Admin)
# ---------------------------------------------------------------------------

@router.get("/api/admin/annotations")
def api_admin_list_annotations(
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return list_annotations(verification_status=status, limit=limit, offset=offset)


@router.post("/api/admin/annotations/{submission_id}/review")
def api_admin_review_annotation(
    submission_id: str,
    payload: AnnotationReviewRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    try:
        return review_annotation(
            submission_id=submission_id,
            action=payload.action,
            actor=str(admin["username"]),
            labels=payload.labels,
            note=payload.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/admin/annotations/{submission_id}/history")
def api_admin_annotation_history(
    submission_id: str,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return {"submission_id": submission_id, "history": get_audit_history(submission_id)}


@router.post("/api/admin/annotations/export")
def api_admin_export_verified(
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    return export_verified_dataset()


@router.post("/api/admin/annotations/batch")
def api_admin_run_batch(
    payload: BatchAnnotateRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    quota = check_owen_quota()
    if not quota.get("available"):
        raise HTTPException(status_code=503, detail=quota.get("reason", "Owen unavailable"))
    csv_path = DATASET_DIR / "codenet_verdicts_smoke.csv"
    records = load_sample_codenet_records(csv_path, limit=payload.limit)
    inspection = inspect_dataset_records(records)
    summary = run_batch_annotation(
        records,
        batch_size=payload.batch_size,
        resume=payload.resume,
    )
    return {"quota": quota, "inspection": inspection, "summary": summary}


# ---------------------------------------------------------------------------
# Per-Label RAG Document Management (Admin)
# ---------------------------------------------------------------------------

@router.get("/api/admin/rag/documents")
def api_admin_list_rag_docs(
    label_id: str | None = None,
    q: str = "",
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    seed_default_rag_docs()
    docs = list_documents(label_id=label_id, search_query=q)
    return {"documents": docs, "total": len(docs)}


@router.post("/api/admin/rag/documents")
def api_admin_create_rag_doc(
    payload: RagDocumentCreateRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    try:
        doc = add_or_update_document(
            label_id=payload.label_id,
            filename=payload.filename,
            file_type=payload.file_type,
            content=payload.content,
            uploaded_by=str(admin["username"]),
        )
        return {"document": doc}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/admin/rag/documents/upload")
async def api_admin_upload_rag_doc(
    label_id: str = Form(...),
    file: UploadFile = File(...),
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    filename = file.filename or "document.txt"
    try:
        text, ftype = extract_text_from_upload(filename, raw_bytes)
        doc = add_or_update_document(
            label_id=label_id,
            filename=filename,
            file_type=ftype,
            content=text,
            uploaded_by=str(admin["username"]),
        )
        return {"document": doc}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/api/admin/rag/documents/{document_id}")
def api_admin_update_rag_doc(
    document_id: str,
    payload: RagDocumentUpdateRequest,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    try:
        doc = add_or_update_document(
            label_id=payload.label_id,
            filename=payload.filename,
            file_type=payload.file_type,
            content=payload.content,
            uploaded_by=str(admin["username"]),
            document_id=document_id,
        )
        return {"document": doc}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/admin/rag/documents/{document_id}")
def api_admin_delete_rag_doc(
    document_id: str,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    deleted = delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found")
    return {"deleted": True, "document_id": document_id}


@router.get("/api/admin/rag/search")
def api_admin_search_rag(
    label_id: str,
    q: str,
    top_k: int = 3,
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query q must not be empty")
    hits = retrieve_for_label(label_id=label_id, query=q, top_k=top_k)
    return {"label_id": label_id, "query": q, "results": hits}
