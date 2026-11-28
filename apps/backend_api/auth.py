"""Sign-in: password hashing, device sessions, and the /auth routes.

Two clients, one token. `POST /auth/login` returns an opaque random token and
also sets it as an HttpOnly cookie. The browser rides on the cookie, which is
what lets `<audio src>` and the live WebSocket authenticate without JavaScript
touching the token. The iPad app sends it as `Authorization: Bearer <token>`.

Only the SHA-256 of a token is stored (`AuthSession.token_hash`), so a copy of
the database cannot be replayed as a login. Passwords use stdlib scrypt, so no
new dependency.
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy.orm import Session

from apps.backend_api.dependencies import SESSION_COOKIE, bearer_token, get_current_user, get_db
from packages.config.settings import get_settings
from packages.database.models import AuthSession, User
from packages.shared_contracts.schemas import AuthUser, LoginResponse

# scrypt cost: n=2**14, r=8, p=1 (the stdlib example values, ~16 MiB, tens of ms).
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str | None) -> bool:
    if not stored:
        return False
    try:
        scheme, salt_hex, digest_hex = stored.split("$")
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), dklen=32, **_SCRYPT)
    return hmac.compare_digest(digest.hex(), digest_hex)


# Burnt on unknown emails so a miss costs the same time as a wrong password
# and response timing cannot be used to find which accounts exist.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_email(email: str) -> str:
    return email.strip().lower()


class LoginRequest(BaseModel):
    email: str
    password: str


router = APIRouter(prefix="/auth", tags=["auth"])


def _set_cookie(response: Response, token: str, max_age: int) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=max_age,
        httponly=True,
        secure=get_settings().auth_cookie_secure,
        samesite="lax",
        path="/",
    )


@router.post("/login", response_model=LoginResponse, response_model_by_alias=True)
async def login(body: LoginRequest, response: Response, db: Session = Depends(get_db)) -> LoginResponse:
    user = db.query(User).filter_by(email=normalize_email(body.email)).one_or_none()
    # scrypt is deliberately slow: off the event loop, or every login stalls the API.
    ok = await run_in_threadpool(verify_password, body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok:
        # One message for both cases, so the response does not reveal which emails exist.
        raise HTTPException(status_code=401, detail="Incorrect email or password")

    settings = get_settings()
    token = secrets.token_urlsafe(32)
    ttl = timedelta(hours=settings.auth_session_ttl_hours)
    db.add(AuthSession(user_id=user.id, token_hash=token_hash(token), expires_at=datetime.now(timezone.utc) + ttl))
    db.commit()
    _set_cookie(response, token, int(ttl.total_seconds()))
    return LoginResponse(token=token, user=AuthUser(id=user.id, email=user.email))


@router.post("/logout", status_code=204)
def logout(response: Response, token: str | None = Depends(bearer_token), db: Session = Depends(get_db)) -> Response:
    """Ends THIS device's session only. Always 204, signed in or not, so a client
    can call it unconditionally while clearing its own state."""
    if token:
        db.query(AuthSession).filter_by(token_hash=token_hash(token)).delete()
        db.commit()
    response.status_code = 204
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@router.get("/me", response_model=AuthUser, response_model_by_alias=True)
def me(current_user: User = Depends(get_current_user)) -> AuthUser:
    return AuthUser(id=current_user.id, email=current_user.email)
