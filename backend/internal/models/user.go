package models

import "time"

// User represents a registered account in the users table.
type User struct {
	ID                   int64     `json:"id"`
	Username             string    `json:"username"`
	Email                *string   `json:"email,omitempty"`
	Role                 string    `json:"role"`
	PasswordHash         string    `json:"-"`
	CreatedAt            time.Time `json:"created_at"`
	ShowErrorLabels      bool      `json:"show_error_labels"`
	OnlyWithLineEvidence bool      `json:"only_with_line_evidence"`
}

// UserResponse is the safe public representation returned to clients.
type UserResponse struct {
	ID                   int64     `json:"id"`
	Username             string    `json:"username"`
	Email                *string   `json:"email,omitempty"`
	Role                 string    `json:"role"`
	CreatedAt            time.Time `json:"created_at"`
	ShowErrorLabels      bool      `json:"show_error_labels"`
	OnlyWithLineEvidence bool      `json:"only_with_line_evidence"`
}

// ToResponse converts User into a sanitized UserResponse without PasswordHash.
func (u User) ToResponse() UserResponse {
	role := u.Role
	if role == "" {
		role = "user"
	}
	return UserResponse{
		ID:                   u.ID,
		Username:             u.Username,
		Email:                u.Email,
		Role:                 role,
		CreatedAt:            u.CreatedAt,
		ShowErrorLabels:      u.ShowErrorLabels,
		OnlyWithLineEvidence: u.OnlyWithLineEvidence,
	}
}
