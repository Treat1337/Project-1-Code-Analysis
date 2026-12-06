package database

import (
	"context"
	"database/sql"
	"fmt"
	"io/fs"
	"sort"
	"strings"
)

// Migrate runs all unapplied *.sql migrations from migrationsFS in lexical order.
// Each migration is executed inside a transaction and recorded in schema_migrations.
func Migrate(ctx context.Context, db *sql.DB, migrationsFS fs.FS) error {
	if _, err := db.ExecContext(ctx, `
		CREATE TABLE IF NOT EXISTS schema_migrations (
			version TEXT PRIMARY KEY,
			applied_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
		);
	`); err != nil {
		return fmt.Errorf("create schema_migrations: %w", err)
	}

	entries, err := fs.ReadDir(migrationsFS, ".")
	if err != nil {
		return fmt.Errorf("read migrations dir: %w", err)
	}

	var files []string
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(entry.Name(), ".sql") {
			files = append(files, entry.Name())
		}
	}
	sort.Strings(files)

	for _, name := range files {
		var exists int
		err := db.QueryRowContext(ctx, "SELECT COUNT(1) FROM schema_migrations WHERE version = ?", name).Scan(&exists)
		if err != nil {
			return fmt.Errorf("check migration %s: %w", name, err)
		}
		if exists > 0 {
			continue
		}

		sqlBytes, err := fs.ReadFile(migrationsFS, name)
		if err != nil {
			return fmt.Errorf("read migration %s: %w", name, err)
		}

		if err := WithTx(ctx, db, func(tx *sql.Tx) error {
			if _, err := tx.ExecContext(ctx, string(sqlBytes)); err != nil {
				return fmt.Errorf("execute migration %s: %w", name, err)
			}
			if _, err := tx.ExecContext(ctx, "INSERT INTO schema_migrations (version) VALUES (?)", name); err != nil {
				return fmt.Errorf("record migration %s: %w", name, err)
			}
			return nil
		}); err != nil {
			return err
		}
	}

	if err := ensureUserRoleColumn(ctx, db); err != nil {
		return err
	}
	if err := ensureErrorLabelColumns(ctx, db); err != nil {
		return err
	}

	return nil
}

func ensureUserRoleColumn(ctx context.Context, db *sql.DB) error {
	rows, err := db.QueryContext(ctx, "PRAGMA table_info(users)")
	if err != nil {
		return fmt.Errorf("inspect users table: %w", err)
	}
	defer rows.Close()

	hasRole := false
	for rows.Next() {
		var cid int
		var name, colType string
		var notNull int
		var dflt sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &colType, &notNull, &dflt, &pk); err != nil {
			return fmt.Errorf("scan users table_info: %w", err)
		}
		if strings.EqualFold(name, "role") {
			hasRole = true
			break
		}
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("iterate users table_info: %w", err)
	}
	if !hasRole {
		if _, err := db.ExecContext(ctx, "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'"); err != nil {
			return fmt.Errorf("add users.role column: %w", err)
		}
	}
	return nil
}

func ensureErrorLabelColumns(ctx context.Context, db *sql.DB) error {
	rows, err := db.QueryContext(ctx, "PRAGMA table_info(users)")
	if err != nil {
		return fmt.Errorf("inspect users table for error label settings: %w", err)
	}
	defer rows.Close()

	hasShow, hasOnly := false, false
	for rows.Next() {
		var cid int
		var name, colType string
		var notNull int
		var dflt sql.NullString
		var pk int
		if err := rows.Scan(&cid, &name, &colType, &notNull, &dflt, &pk); err != nil {
			return fmt.Errorf("scan users table_info: %w", err)
		}
		if name == "show_error_labels" {
			hasShow = true
		}
		if name == "only_with_line_evidence" {
			hasOnly = true
		}
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("iterate users table_info: %w", err)
	}
	if !hasShow {
		if _, err := db.ExecContext(ctx, "ALTER TABLE users ADD COLUMN show_error_labels INTEGER NOT NULL DEFAULT 1"); err != nil {
			return fmt.Errorf("add users.show_error_labels column: %w", err)
		}
	}
	if !hasOnly {
		if _, err := db.ExecContext(ctx, "ALTER TABLE users ADD COLUMN only_with_line_evidence INTEGER NOT NULL DEFAULT 0"); err != nil {
			return fmt.Errorf("add users.only_with_line_evidence column: %w", err)
		}
	}
	return nil
}
