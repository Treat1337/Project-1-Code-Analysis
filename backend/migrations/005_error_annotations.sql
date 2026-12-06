CREATE TABLE IF NOT EXISTS error_annotations (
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
    CHECK (evidence_source IN ('compiler','runtime_test','ml_model','llm_explanation')),
    CHECK (
        (line_start IS NULL AND line_end IS NULL)
        OR (line_start IS NOT NULL AND line_end IS NOT NULL AND line_start >= 1 AND line_end >= line_start)
    )
);

CREATE INDEX IF NOT EXISTS idx_error_annotations_submission
    ON error_annotations(submission_id, updated_at DESC);
