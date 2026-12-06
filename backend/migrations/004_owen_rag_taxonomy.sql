-- 004_owen_rag_taxonomy.sql: Add fixed error taxonomy, Owen annotations, verification audit logs, and label-based RAG tables.
-- Note: users.role is added idempotently in database.Migrate() because SQLite lacks ADD COLUMN IF NOT EXISTS.

CREATE TABLE IF NOT EXISTS taxonomy_versions (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    created_by TEXT NOT NULL DEFAULT 'system',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS error_labels (
    label_id TEXT PRIMARY KEY,
    name_en TEXT NOT NULL,
    name_vi TEXT NOT NULL,
    group_name TEXT NOT NULL,
    description TEXT NOT NULL,
    detection_criteria TEXT NOT NULL,
    bad_example TEXT NOT NULL,
    good_example TEXT NOT NULL,
    common_causes TEXT NOT NULL,
    fix_guide TEXT NOT NULL,
    rag_topics TEXT NOT NULL DEFAULT '[]',
    is_active INTEGER NOT NULL DEFAULT 1,
    taxonomy_version TEXT NOT NULL DEFAULT 'v1.0.0',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS owen_annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id TEXT NOT NULL UNIQUE,
    problem_id TEXT NOT NULL DEFAULT '',
    original_verdict TEXT NOT NULL DEFAULT '',
    source_code TEXT NOT NULL,
    compiler_diagnostics TEXT NOT NULL DEFAULT '',
    classification_status TEXT NOT NULL,
    raw_owen_json TEXT NOT NULL,
    labels_json TEXT NOT NULL,
    insufficient_evidence INTEGER NOT NULL DEFAULT 0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'PENDING_REVIEW',
    verified_labels_json TEXT NOT NULL DEFAULT '[]',
    verified_by TEXT DEFAULT NULL,
    verified_at DATETIME DEFAULT NULL,
    review_notes TEXT NOT NULL DEFAULT '',
    taxonomy_version TEXT NOT NULL DEFAULT 'v1.0.0',
    model_name TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_owen_annotations_status ON owen_annotations(verification_status);
CREATE INDEX IF NOT EXISTS idx_owen_annotations_problem ON owen_annotations(problem_id);

CREATE TABLE IF NOT EXISTS annotation_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    previous_status TEXT NOT NULL DEFAULT '',
    new_status TEXT NOT NULL DEFAULT '',
    previous_labels_json TEXT NOT NULL DEFAULT '[]',
    new_labels_json TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_audit_submission ON annotation_audit_logs(submission_id);

CREATE TABLE IF NOT EXISTS rag_documents (
    document_id TEXT PRIMARY KEY,
    label_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    uploaded_by TEXT NOT NULL,
    uploaded_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    document_version INTEGER NOT NULL DEFAULT 1,
    indexing_status TEXT NOT NULL DEFAULT 'indexed',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (label_id) REFERENCES error_labels(label_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rag_docs_label ON rag_documents(label_id);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    label_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (document_id) REFERENCES rag_documents(document_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_label ON rag_chunks(label_id);
CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks(document_id);
