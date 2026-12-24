-- Recreate error_annotations to allow 'compiler_diagnostic' in evidence_source CHECK constraint.
CREATE TABLE error_annotations_new (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER NOT NULL,
    label_id TEXT NOT NULL,
    line_start INTEGER,
    line_end INTEGER,
    evidence_source TEXT NOT NULL,
    confidence_note TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    analysis_status TEXT NOT NULL DEFAULT 'completed',
    model_name TEXT NOT NULL DEFAULT '',
    pipeline_version TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE,
    CHECK (label_id IN ('accepted','wrong_answer','presentation_error','runtime_error','time_limit_exceeded','memory_limit_exceeded','output_limit_exceeded')),
    CHECK (evidence_source IN ('compiler','compiler_diagnostic','runtime_test','ml_model','llm_explanation')),
    CHECK (
        (line_start IS NULL AND line_end IS NULL)
        OR (line_start IS NOT NULL AND line_end IS NOT NULL AND line_start >= 1 AND line_end >= line_start)
    )
);

INSERT INTO error_annotations_new (
    id, submission_id, label_id, line_start, line_end, evidence_source,
    confidence_note, reason, analysis_status, model_name, pipeline_version,
    created_at, updated_at
)
SELECT
    id, submission_id, label_id, line_start, line_end, evidence_source,
    confidence_note, reason, analysis_status, model_name, pipeline_version,
    created_at, updated_at
FROM error_annotations;

DROP TABLE error_annotations;
ALTER TABLE error_annotations_new RENAME TO error_annotations;

CREATE INDEX IF NOT EXISTS idx_error_annotations_submission
    ON error_annotations(submission_id, updated_at DESC);
