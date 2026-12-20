-- 009_owen_four_labels.sql: Track Owen's restricted 4-label conclusion, analysis status, concise evidence summary, and final diagnostic label.
-- Preserves all historical rows, 3-model predictions, and existing CHECK constraints.

ALTER TABLE submissions
    ADD COLUMN owen_prediction TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN owen_analysis_status TEXT NOT NULL DEFAULT 'NOT_RUN';

ALTER TABLE submissions
    ADD COLUMN owen_evidence_summary TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN final_diagnostic_label TEXT NOT NULL DEFAULT '';

-- Backfill existing rows safely without overwriting historical labels or 3-model predictions.
UPDATE submissions
SET owen_prediction = CASE
    WHEN LOWER(TRIM(owen_label)) IN ('wrong_answer', 'runtime_error', 'time_limit_exceeded', 'unknown')
        THEN LOWER(TRIM(owen_label))
    ELSE ''
END,
owen_analysis_status = CASE
    WHEN owen_status = 'SUCCESS' AND LOWER(TRIM(owen_label)) IN ('wrong_answer', 'runtime_error', 'time_limit_exceeded')
        THEN 'COMPLETED'
    WHEN owen_status = 'SUCCESS'
        THEN 'UNKNOWN'
    WHEN owen_status = 'FAILED'
        THEN 'FAILED'
    ELSE 'NOT_RUN'
END,
final_diagnostic_label = CASE
    WHEN final_label_source = 'OWEN' AND LOWER(TRIM(owen_label)) IN ('wrong_answer', 'runtime_error', 'time_limit_exceeded')
        THEN LOWER(TRIM(owen_label))
    WHEN final_label != ''
        THEN final_label
    ELSE current_label
END;
