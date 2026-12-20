-- 010_deterministic_judge_fields.sql: Store deterministic judge/monitor metadata
-- separately from AI diagnostic predictions without altering historical records.

ALTER TABLE submissions
    ADD COLUMN judge_status TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN runner_status TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN verdict_source TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN execution_time_ms INTEGER NOT NULL DEFAULT 0;

ALTER TABLE submissions
    ADD COLUMN memory_usage_kb INTEGER NOT NULL DEFAULT 0;

ALTER TABLE submissions
    ADD COLUMN output_size_bytes INTEGER NOT NULL DEFAULT 0;

ALTER TABLE submissions
    ADD COLUMN time_limit_ms INTEGER NOT NULL DEFAULT 0;

ALTER TABLE submissions
    ADD COLUMN memory_limit_kb INTEGER NOT NULL DEFAULT 0;

ALTER TABLE submissions
    ADD COLUMN termination_reason TEXT NOT NULL DEFAULT '';

ALTER TABLE submissions
    ADD COLUMN diagnostic_disagreement INTEGER NOT NULL DEFAULT 0;

-- Safe backfill of verdict_source for existing submissions based on execution_verdict.
UPDATE submissions
SET verdict_source = CASE UPPER(TRIM(execution_verdict))
    WHEN 'ACCEPTED' THEN 'judge'
    WHEN 'COMPILATION_ERROR' THEN 'compiler'
    WHEN 'WRONG_ANSWER' THEN 'output_checker'
    WHEN 'PRESENTATION_ERROR' THEN 'output_checker'
    WHEN 'RUNTIME_ERROR' THEN 'runtime_monitor'
    WHEN 'TIME_LIMIT_EXCEEDED' THEN 'runtime_monitor'
    WHEN 'MEMORY_LIMIT_EXCEEDED' THEN 'memory_monitor'
    WHEN 'OUTPUT_LIMIT_EXCEEDED' THEN 'output_monitor'
    WHEN 'INTERNAL_ERROR' THEN 'internal_error'
    ELSE verdict_source
END
WHERE verdict_source = '' AND execution_verdict != '';
