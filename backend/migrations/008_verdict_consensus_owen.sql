-- 008_verdict_consensus_owen.sql: Add explicit Verdict -> 3-Model Consensus -> Owen Override columns and label_history table.

ALTER TABLE submissions
    ADD COLUMN execution_verdict TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN astnn_label TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN codebert_label TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN classifier_label TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN consensus_label TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN consensus_status TEXT NOT NULL DEFAULT 'ABSTAIN'
    CHECK (consensus_status IN ('AGREED', 'DISAGREED', 'ABSTAIN'));

ALTER TABLE submissions
    ADD COLUMN final_label TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN final_label_source TEXT NOT NULL DEFAULT ''
    CHECK (final_label_source IN ('', 'COMPILER/JUDGE', 'CONSENSUS', 'OWEN'));

ALTER TABLE submissions
    ADD COLUMN owen_status TEXT NOT NULL DEFAULT 'NOT_RUN'
    CHECK (owen_status IN ('NOT_RUN', 'SUCCESS', 'FAILED'));

ALTER TABLE submissions
    ADD COLUMN owen_updated_at DATETIME;

CREATE TABLE IF NOT EXISTS submission_label_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id INTEGER NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('COMPILER/JUDGE', 'CONSENSUS', 'OWEN')),
    previous_label TEXT NOT NULL DEFAULT '',
    new_label TEXT NOT NULL DEFAULT '',
    label_source TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_submission_label_history_sub
    ON submission_label_history(submission_id, id DESC);
