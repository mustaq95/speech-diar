"""FastAPI dependency injection: database sessions and auth."""

import hashlib
from collections.abc import Iterator
from datetime import datetime, timezone

from fastapi import Depends, HTTPException
from fastapi.requests import HTTPConnection
from sqlalchemy.orm import Session

from packages.database.models import AuthSession, User
from packages.database.session import SessionLocal

SESSION_COOKIE = "speechdyn_session"


def get_db() -> Iterator[Session]:
    """Yield a database session per request."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def bearer_token(conn: HTTPConnection) -> str | None:
    """The session token from `Authorization: Bearer` (the iPad app) or the
    session cookie (the browser). `HTTPConnection` rather than `Request` so the
    same dependency guards the live WebSocket routes."""
    header = conn.headers.get("authorization", "")
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip()
    return conn.cookies.get(SESSION_COOKIE) or None


def get_current_user(token: str | None = Depends(bearer_token), db: Session = Depends(get_db)) -> User:
    """Resolve the signed-in user, or 401."""
    if token:
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        session = db.query(AuthSession).filter_by(token_hash=token_hash).one_or_none()
        if session is not None:
            expires_at = session.expires_at
            if expires_at.tzinfo is None:  # SQLite (tests) hands back naive datetimes
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            if expires_at > datetime.now(timezone.utc):
                return db.get(User, session.user_id)
    raise HTTPException(status_code=401, detail="Not signed in", headers={"WWW-Authenticate": "Bearer"})
