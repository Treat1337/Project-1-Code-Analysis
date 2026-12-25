"""
app/api/security.py — Access guard for internal FastAPI execution/AI routes.
"""
from __future__ import annotations

import hmac

from fastapi import HTTPException, Request

from app.config import INTERNAL_API_KEY
from app.services.db_store import resolve_user_from_session_token

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def require_internal_or_loopback(request: Request) -> None:
    """Allow requests from loopback, with valid X-Internal-Api-Key, or with valid session cookie."""
    internal_key = request.headers.get("X-Internal-Api-Key", "").strip()
    if INTERNAL_API_KEY and internal_key and hmac.compare_digest(internal_key, INTERNAL_API_KEY):
        return

    client_host = (request.client.host if request.client else "").strip().lower()
    if client_host in _LOOPBACK_HOSTS:
        return

    token = request.cookies.get("ca_session") or ""
    if token and resolve_user_from_session_token(token):
        return

    raise HTTPException(
        status_code=403,
        detail="Forbidden: internal/execution endpoint requires loopback, internal API key, or authenticated session",
    )
