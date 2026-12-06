"""
app/services/label_rag.py — Per-label Retrieval-Augmented Generation (RAG) store.

Guarantees strict isolation per label_id:
  - Documents and chunks are always scoped by `label_id`.
  - Retrieval for a label_id ONLY queries chunks belonging to that label_id.
  - Content-hash deduplication avoids recomputing embeddings when content is unchanged.
  - Updating or deleting a document updates/removes its chunks cleanly.
  - Supports TXT, MD, DOCX (via stdlib zipfile XML), and PDF (when pypdf/fitz is available).
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from app.services.db_store import db_session, ensure_schema
from app.services.taxonomy import DEFAULT_TAXONOMY, get_label, seed_default_taxonomy

EMBEDDING_DIM = 256
_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#]+|[\u00C0-\u024F\u1E00-\u1EFF]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def compute_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Deterministic L2-normalized feature-hashed embedding over tokens and bigrams."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    if not tokens:
        return vec

    features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def chunk_text(text: str, *, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Split document text into overlapping semantic chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + max_chars)
        if end < len(cleaned):
            newline_pos = cleaned.rfind("\n", start + max_chars // 2, end)
            if newline_pos > start:
                end = newline_pos
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Extract UTF-8 text and normalized file_type from TXT, MD, DOCX, or PDF bytes."""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext in {"txt", "md", "markdown"}:
        return raw_bytes.decode("utf-8", errors="replace"), ext

    if ext == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            paragraphs: list[str] = []
            for elem in root.iter():
                if elem.tag.endswith("}p"):
                    texts = [t.text for t in elem.iter() if t.tag.endswith("}t") and t.text]
                    if texts:
                        paragraphs.append("".join(texts))
            return "\n".join(paragraphs), "docx"
        except Exception as exc:
            raise ValueError(f"Failed to parse DOCX file '{filename}': {exc}") from exc

    if ext == "pdf":
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            return text, "pdf"
        except ImportError:
            raise ValueError(
                "PDF parsing requires 'pypdf' package. Please upload TXT, MD, or DOCX."
            )
        except Exception as exc:
            raise ValueError(f"Failed to parse PDF file '{filename}': {exc}") from exc

    raise ValueError(f"Unsupported file type '.{ext}'. Supported: txt, md, docx, pdf")


def add_or_update_document(
    *,
    label_id: str,
    filename: str,
    file_type: str,
    content: str,
    uploaded_by: str,
    document_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """
    Create or update a RAG document for a specific label_id.
    Skips recomputing embeddings if content_hash is unchanged.
    """
    ensure_schema(db_path)
    seed_default_taxonomy(db_path)
    label = get_label(label_id, db_path=db_path)
    if not label:
        raise KeyError(f"Unknown label_id '{label_id}'")

    clean_content = content.strip()
    if not clean_content:
        raise ValueError("Document content must not be empty")

    content_hash = hashlib.sha256(clean_content.encode("utf-8")).hexdigest()
    doc_id = document_id or f"doc_{label_id.lower()}_{uuid.uuid4().hex[:10]}"

    with db_session(db_path) as conn:
        existing = conn.execute(
            "SELECT * FROM rag_documents WHERE document_id = ?",
            (doc_id,),
        ).fetchone()

        if existing:
            if existing["label_id"] != label_id:
                raise ValueError("Cannot move document to a different label_id")
            if existing["content_hash"] == content_hash and existing["indexing_status"] == "indexed":
                return {
                    "document_id": doc_id,
                    "label_id": label_id,
                    "filename": filename or existing["filename"],
                    "file_type": file_type or existing["file_type"],
                    "document_version": existing["document_version"],
                    "indexing_status": "indexed",
                    "chunk_count": existing["chunk_count"],
                    "reused_existing_embeddings": True,
                }
            new_version = int(existing["document_version"]) + 1
            conn.execute("DELETE FROM rag_chunks WHERE document_id = ?", (doc_id,))
        else:
            # Check duplicate content under same label & filename
            dup = conn.execute(
                "SELECT * FROM rag_documents WHERE label_id = ? AND filename = ? AND content_hash = ?",
                (label_id, filename, content_hash),
            ).fetchone()
            if dup:
                return {
                    "document_id": dup["document_id"],
                    "label_id": label_id,
                    "filename": dup["filename"],
                    "file_type": dup["file_type"],
                    "document_version": dup["document_version"],
                    "indexing_status": dup["indexing_status"],
                    "chunk_count": dup["chunk_count"],
                    "reused_existing_embeddings": True,
                }
            new_version = 1

        chunks = chunk_text(clean_content)
        conn.execute(
            """
            INSERT INTO rag_documents (
                document_id, label_id, filename, file_type, content, content_hash,
                uploaded_by, document_version, indexing_status, chunk_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'indexed', ?)
            ON CONFLICT(document_id) DO UPDATE SET
                filename = excluded.filename,
                file_type = excluded.file_type,
                content = excluded.content,
                content_hash = excluded.content_hash,
                uploaded_by = excluded.uploaded_by,
                uploaded_at = CURRENT_TIMESTAMP,
                document_version = ?,
                indexing_status = 'indexed',
                chunk_count = excluded.chunk_count
            """,
            (
                doc_id,
                label_id,
                filename,
                file_type,
                clean_content,
                content_hash,
                uploaded_by,
                new_version,
                len(chunks),
                new_version,
            ),
        )

        for idx, ch_text in enumerate(chunks):
            chunk_id = f"{doc_id}_c{idx:03d}"
            emb = compute_embedding(ch_text)
            meta = {
                "filename": filename,
                "file_type": file_type,
                "document_version": new_version,
                "chunk_index": idx,
            }
            conn.execute(
                """
                INSERT INTO rag_chunks (
                    chunk_id, document_id, label_id, chunk_index, content, embedding_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    doc_id,
                    label_id,
                    idx,
                    ch_text,
                    json.dumps(emb),
                    json.dumps(meta, ensure_ascii=False),
                ),
            )

    return {
        "document_id": doc_id,
        "label_id": label_id,
        "filename": filename,
        "file_type": file_type,
        "document_version": new_version,
        "indexing_status": "indexed",
        "chunk_count": len(chunks),
        "reused_existing_embeddings": False,
    }


def list_documents(
    *,
    label_id: str | None = None,
    search_query: str = "",
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    ensure_schema(db_path)
    clauses: list[str] = []
    params: list[Any] = []
    if label_id:
        clauses.append("label_id = ?")
        params.append(label_id)
    if search_query.strip():
        clauses.append("(filename LIKE ? OR content LIKE ?)")
        like = f"%{search_query.strip()}%"
        params.extend([like, like])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with db_session(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT document_id, label_id, filename, file_type, content, content_hash,
                   uploaded_by, uploaded_at, document_version, indexing_status, chunk_count
            FROM rag_documents
            {where}
            ORDER BY uploaded_at DESC, filename ASC
            """,
            params,
        ).fetchall()

    return [
        {
            "document_id": r["document_id"],
            "label_id": r["label_id"],
            "filename": r["filename"],
            "file_type": r["file_type"],
            "content": r["content"],
            "content_hash": r["content_hash"],
            "uploaded_by": r["uploaded_by"],
            "uploaded_at": r["uploaded_at"],
            "document_version": r["document_version"],
            "indexing_status": r["indexing_status"],
            "chunk_count": r["chunk_count"],
        }
        for r in rows
    ]


def delete_document(document_id: str, db_path: Path | None = None) -> bool:
    ensure_schema(db_path)
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM rag_chunks WHERE document_id = ?", (document_id,))
        cur = conn.execute("DELETE FROM rag_documents WHERE document_id = ?", (document_id,))
        return cur.rowcount > 0


def retrieve_for_label(
    *,
    label_id: str,
    query: str,
    top_k: int = 3,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve top-k chunks STRICTLY from `label_id`'s RAG store.
    Never retrieves documents belonging to any other label.
    """
    if not label_id or label_id == "UNKNOWN_OR_INSUFFICIENT_INFO":
        return []

    ensure_schema(db_path)
    seed_default_rag_docs(db_path=db_path)

    query_vec = compute_embedding(query)
    query_tokens = set(_tokenize(query))

    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.chunk_id, c.document_id, c.label_id, c.chunk_index, c.content,
                   c.embedding_json, c.metadata_json, d.filename
            FROM rag_chunks c
            JOIN rag_documents d ON d.document_id = c.document_id
            WHERE c.label_id = ? AND d.indexing_status = 'indexed'
            """,
            (label_id,),
        ).fetchall()

    scored: list[dict[str, Any]] = []
    for r in rows:
        emb = json.loads(r["embedding_json"])
        cos = _cosine_similarity(query_vec, emb)
        chunk_tokens = set(_tokenize(r["content"]))
        overlap = (
            len(query_tokens & chunk_tokens) / max(1, len(query_tokens))
            if query_tokens
            else 0.0
        )
        score = round(0.7 * cos + 0.3 * overlap, 4)
        scored.append({
            "chunk_id": r["chunk_id"],
            "document_id": r["document_id"],
            "label_id": r["label_id"],
            "filename": r["filename"],
            "chunk_index": r["chunk_index"],
            "content": r["content"],
            "score": score,
            "metadata": json.loads(r["metadata_json"] or "{}"),
        })

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def retrieve_for_labels(
    *,
    label_ids: list[str],
    query: str,
    top_k_per_label: int = 2,
    db_path: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Retrieve isolated RAG evidence per detected label_id."""
    results: dict[str, list[dict[str, Any]]] = {}
    seen_label_ids: set[str] = set()
    for lbl_id in label_ids:
        if not lbl_id or lbl_id == "UNKNOWN_OR_INSUFFICIENT_INFO" or lbl_id in seen_label_ids:
            continue
        seen_label_ids.add(lbl_id)
        hits = retrieve_for_label(
            label_id=lbl_id,
            query=query,
            top_k=top_k_per_label,
            db_path=db_path,
        )
        if hits:
            results[lbl_id] = hits
    return results


def seed_default_rag_docs(db_path: Path | None = None) -> int:
    """
    Seed one foundational reference document per taxonomy label if that label
    currently has zero documents. Idempotent.
    """
    ensure_schema(db_path)
    seed_default_taxonomy(db_path)
    seeded = 0

    with db_session(db_path) as conn:
        existing_labels = {
            row["label_id"]
            for row in conn.execute("SELECT DISTINCT label_id FROM rag_documents").fetchall()
        }

    for spec in DEFAULT_TAXONOMY:
        if spec.label_id in existing_labels:
            continue
        doc_content = (
            f"# {spec.name_en} ({spec.name_vi})\n\n"
            f"## Mô tả\n{spec.description}\n\n"
            f"## Điều kiện nhận diện\n{spec.detection_criteria}\n\n"
            f"## Nguyên nhân phổ biến\n{spec.common_causes}\n\n"
            f"## Ví dụ code sai\n```cpp\n{spec.bad_example}\n```\n\n"
            f"## Ví dụ code đúng\n```cpp\n{spec.good_example}\n```\n\n"
            f"## Hướng dẫn sửa\n{spec.fix_guide}\n"
        )
        add_or_update_document(
            label_id=spec.label_id,
            filename=f"{spec.label_id.lower()}_guide.md",
            file_type="md",
            content=doc_content,
            uploaded_by="system",
            document_id=f"seed_{spec.label_id.lower()}",
            db_path=db_path,
        )
        seeded += 1
    return seeded
