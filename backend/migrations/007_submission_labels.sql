ALTER TABLE submissions
    ADD COLUMN current_label TEXT NOT NULL DEFAULT ''
    CHECK (current_label IN (
        '', 'accepted', 'compile_error', 'memory_limit_exceeded',
        'output_limit_exceeded', 'presentation_error', 'runtime_error',
        'time_limit_exceeded', 'wrong_answer'
    ));

ALTER TABLE submissions
    ADD COLUMN label_source TEXT NOT NULL DEFAULT ''
    CHECK (label_source IN ('', 'models', 'owen'));

ALTER TABLE submissions
    ADD COLUMN label_updated_at DATETIME;

ALTER TABLE submissions
    ADD COLUMN model_predictions_json TEXT NOT NULL DEFAULT '{}';

ALTER TABLE submissions
    ADD COLUMN owen_label TEXT NOT NULL DEFAULT ''
    CHECK (owen_label IN (
        '', 'accepted', 'compile_error', 'memory_limit_exceeded',
        'output_limit_exceeded', 'presentation_error', 'runtime_error',
        'time_limit_exceeded', 'wrong_answer'
    ));

ALTER TABLE submissions
    ADD COLUMN owen_result_json TEXT NOT NULL DEFAULT '{}';

CREATE INDEX IF NOT EXISTS idx_submissions_user_current_label
    ON submissions(user_id, current_label);
