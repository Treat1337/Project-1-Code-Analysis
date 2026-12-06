CREATE TABLE IF NOT EXISTS error_analysis_runs (
    submission_id INTEGER PRIMARY KEY,
    analysis_status TEXT NOT NULL CHECK (analysis_status IN ('completed', 'unknown')),
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (submission_id) REFERENCES submissions(id) ON DELETE CASCADE
);
