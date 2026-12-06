-- Rollback for 004_owen_rag_taxonomy.sql

DROP INDEX IF EXISTS idx_rag_chunks_doc;
DROP INDEX IF EXISTS idx_rag_chunks_label;
DROP TABLE IF EXISTS rag_chunks;

DROP INDEX IF EXISTS idx_rag_docs_label;
DROP TABLE IF EXISTS rag_documents;

DROP INDEX IF EXISTS idx_audit_submission;
DROP TABLE IF EXISTS annotation_audit_logs;

DROP INDEX IF EXISTS idx_owen_annotations_problem;
DROP INDEX IF EXISTS idx_owen_annotations_status;
DROP TABLE IF EXISTS owen_annotations;

DROP TABLE IF EXISTS error_labels;
DROP TABLE IF EXISTS taxonomy_versions;
DELETE FROM schema_migrations WHERE version = '004_owen_rag_taxonomy.sql';
