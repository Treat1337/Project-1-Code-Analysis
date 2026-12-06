"""
app/services/label_verifier.py — Automated validation and admin verification
workflow for Owen annotations, with audit logging and verified dataset export.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from app.config import OWEN_PIPELINE_DIR
from app.services.db_store import db_session, ensure_schema
from app.services.owen_annotator import OwenAnnotationOutput
from app.services.taxonomy import get_valid_label_ids

VerificationStatus = Literal["VERIFIED", "PENDING_REVIEW", "UNCERTAIN", "REJECTED", "UNKNOWN"]


def auto_verify_annotation(
    *,
    validated: OwenAnnotationOutput,
    source_code: str,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """
    Rule-based verification gate (never treats Owen's self-reported confidence
    as independent proof of correctness).
    """
    issues: list[str] = list(warnings or [])
    total_lines = max(1, len(source_code.splitlines()))
    label_ids = [lbl.label_id for lbl in validated.labels]

    # 1. Contradiction check: QUALITY_NO_ERROR cannot coexist with error labels
    if "QUALITY_NO_ERROR" in label_ids and len(label_ids) > 1:
        issues.append("Contradictory labels: QUALITY_NO_ERROR combined with error labels")

    # 2. Over-broad labeling check
    if len(label_ids) > 4:
        issues.append(f"Potentially over-broad labeling ({len(label_ids)} labels assigned)")

    # 3. Line bounds & evidence substance check
    for lbl in validated.labels:
        if len(lbl.evidence.strip()) < 8:
            issues.append(f"Weak/short evidence for {lbl.label_id}")
        for ln in lbl.suspected_lines:
            if ln < 1 or ln > total_lines:
                issues.append(f"Line {ln} out of bounds for {lbl.label_id}")

    if validated.classification_status == "unknown" or label_ids == ["UNKNOWN_OR_INSUFFICIENT_INFO"]:
        return {"status": "UNKNOWN", "needs_review": True, "issues": issues}

    if validated.insufficient_evidence or validated.classification_status == "uncertain":
        return {"status": "UNCERTAIN", "needs_review": True, "issues": issues}

    if issues or validated.needs_review:
        return {"status": "PENDING_REVIEW", "needs_review": True, "issues": issues}

    # New Owen annotations start as PENDING_REVIEW so an admin verifies ground truth
    return {"status": "PENDING_REVIEW", "needs_review": True, "issues": issues}


def list_annotations(
    *,
    verification_status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: Path | None = None,
) -> dict[str, Any]:
    ensure_schema(db_path)
    with db_session(db_path) as conn:
        where = ""
        params: list[Any] = []
        if verification_status:
            where = "WHERE verification_status = ?"
            params.append(verification_status)
        total = conn.execute(
            f"SELECT COUNT(1) FROM owen_annotations {where}",
            params,
        ).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT * FROM owen_annotations
            {where}
            ORDER BY updated_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()

    items = []
    for r in rows:
        items.append({
            "id": r["id"],
            "submission_id": r["submission_id"],
            "problem_id": r["problem_id"],
            "original_verdict": r["original_verdict"],
            "source_code": r["source_code"],
            "compiler_diagnostics": r["compiler_diagnostics"],
            "classification_status": r["classification_status"],
            "labels": json.loads(r["labels_json"] or "[]"),
            "verified_labels": json.loads(r["verified_labels_json"] or "[]"),
            "verification_status": r["verification_status"],
            "insufficient_evidence": bool(r["insufficient_evidence"]),
            "needs_review": bool(r["needs_review"]),
            "verified_by": r["verified_by"],
            "verified_at": r["verified_at"],
            "review_notes": r["review_notes"],
            "taxonomy_version": r["taxonomy_version"],
            "model_name": r["model_name"],
            "updated_at": r["updated_at"],
        })
    return {"total": total, "items": items}


def review_annotation(
    *,
    submission_id: str,
    action: Literal["ACCEPT", "REJECT", "EDIT_LABELS", "ADD_LABEL", "MARK_UNCERTAIN"],
    actor: str,
    labels: list[dict[str, Any]] | None = None,
    note: str = "",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Admin review action with taxonomy validation and immutable audit log."""
    ensure_schema(db_path)
    valid_ids = get_valid_label_ids(active_only=False, db_path=db_path)

    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM owen_annotations WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Annotation for submission '{submission_id}' not found")

        prev_status = row["verification_status"]
        prev_labels_json = row["verified_labels_json"] if prev_status == "VERIFIED" else row["labels_json"]
        current_labels = json.loads(row["labels_json"] or "[]")

        if action == "ACCEPT":
            new_status = "VERIFIED"
            new_labels = labels if labels is not None else current_labels
        elif action == "REJECT":
            new_status = "REJECTED"
            new_labels = []
        elif action == "MARK_UNCERTAIN":
            new_status = "UNCERTAIN"
            new_labels = current_labels
        elif action in {"EDIT_LABELS", "ADD_LABEL"}:
            if not labels:
                raise ValueError("labels must be provided for EDIT_LABELS / ADD_LABEL")
            for item in labels:
                if item.get("label_id") not in valid_ids:
                    raise ValueError(f"Invalid label_id '{item.get('label_id')}'")
            if action == "ADD_LABEL":
                existing_ids = {x.get("label_id") for x in current_labels}
                new_labels = list(current_labels) + [
                    x for x in labels if x.get("label_id") not in existing_ids
                ]
            else:
                new_labels = labels
            new_status = "VERIFIED"
        else:
            raise ValueError(f"Unsupported review action: {action}")

        new_labels_json = json.dumps(new_labels, ensure_ascii=False)
        verified_json = new_labels_json if new_status == "VERIFIED" else "[]"

        conn.execute(
            """
            UPDATE owen_annotations
            SET verification_status = ?,
                verified_labels_json = ?,
                labels_json = CASE WHEN ? IN ('EDIT_LABELS', 'ADD_LABEL') THEN ? ELSE labels_json END,
                verified_by = ?,
                verified_at = CURRENT_TIMESTAMP,
                needs_review = CASE WHEN ? = 'VERIFIED' THEN 0 ELSE needs_review END,
                review_notes = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE submission_id = ?
            """,
            (
                new_status,
                verified_json,
                action,
                new_labels_json,
                actor,
                new_status,
                note,
                submission_id,
            ),
        )

        conn.execute(
            """
            INSERT INTO annotation_audit_logs (
                submission_id, actor, action, previous_status, new_status,
                previous_labels_json, new_labels_json, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                submission_id,
                actor,
                action,
                prev_status,
                new_status,
                prev_labels_json,
                new_labels_json,
                note,
            ),
        )

    return {
        "submission_id": submission_id,
        "previous_status": prev_status,
        "verification_status": new_status,
        "verified_labels": new_labels if new_status == "VERIFIED" else [],
        "verified_by": actor,
    }


def get_audit_history(submission_id: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    ensure_schema(db_path)
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM annotation_audit_logs
            WHERE submission_id = ?
            ORDER BY id DESC
            """,
            (submission_id,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "submission_id": r["submission_id"],
            "actor": r["actor"],
            "action": r["action"],
            "previous_status": r["previous_status"],
            "new_status": r["new_status"],
            "previous_labels": json.loads(r["previous_labels_json"] or "[]"),
            "new_labels": json.loads(r["new_labels_json"] or "[]"),
            "note": r["note"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def export_verified_dataset(
    output_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Export only VERIFIED annotations into verified_annotations.jsonl and final_labeled_dataset.jsonl."""
    ensure_schema(db_path)
    out_dir = output_dir or OWEN_PIPELINE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    verified_path = out_dir / "verified_annotations.jsonl"
    final_path = out_dir / "final_labeled_dataset.jsonl"

    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM owen_annotations
            WHERE verification_status = 'VERIFIED'
            ORDER BY id ASC
            """
        ).fetchall()

    records: list[dict[str, Any]] = []
    for r in rows:
        verified_labels = json.loads(r["verified_labels_json"] or "[]")
        if not verified_labels:
            continue
        records.append({
            "submission_id": r["submission_id"],
            "problem_id": r["problem_id"],
            "original_verdict": r["original_verdict"],
            "source_code": r["source_code"],
            "labels": verified_labels,
            "verified_by": r["verified_by"],
            "verified_at": r["verified_at"],
            "taxonomy_version": r["taxonomy_version"],
        })

    for target in (verified_path, final_path):
        with target.open("w", encoding="utf-8") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "verified_count": len(records),
        "verified_annotations_path": str(verified_path),
        "final_labeled_dataset_path": str(final_path),
    }
