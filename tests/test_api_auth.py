"""Real sign-in: every route is closed until a device signs in.

Uses `anon_client`, which has no `get_current_user` override, so these go
through the same token check production does.
"""

from datetime import datetime, timedelta, timezone

import pytest
from starlette.websockets import WebSocketDisconnect

from apps.backend_api.auth import hash_password, token_hash, verify_password
from apps.backend_api.dependencies import SESSION_COOKIE
from packages.database.models import AudioFile, AuthSession, User
from packages.database.session import DEV_USER_EMAIL

PASSWORD = "correct horse battery"


@pytest.fixture()
def account(db_session) -> User:
    user = User(email="operator@example.com", password_hash=hash_password(PASSWORD))
    db_session.add(user)
    db_session.commit()
    return user


def _login(client, email="operator@example.com", password=PASSWORD):
    return client.post("/auth/login", json={"email": email, "password": password})


def test_password_hash_round_trips_and_rejects_wrong_password():
    stored = hash_password(PASSWORD)
    assert stored.startswith("scrypt$") and PASSWORD not in stored
    assert verify_password(PASSWORD, stored)
    assert not verify_password("wrong password", stored)
    assert not verify_password(PASSWORD, None)
    assert not verify_password(PASSWORD, "garbage")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/recordings?surface=diarization"),
        ("get", "/models"),
        ("get", "/models/status"),
        ("get", "/evaluations/1"),
        ("get", "/evaluations/1/audio"),
        ("post", "/upload"),
        ("post", "/transcript/session"),
        ("get", "/voice-clone"),
        ("get", "/auth/me"),
    ],
)
def test_every_route_401s_without_a_session(anon_client, method, path):
    response = getattr(anon_client, method)(path)
    assert response.status_code == 401


def test_live_websocket_refuses_without_a_session(anon_client):
    with pytest.raises(WebSocketDisconnect):
        with anon_client.websocket_connect("/transcript/live/some-session/hamsa") as socket:
            socket.receive_text()


def test_health_and_config_stay_public(anon_client):
    assert anon_client.get("/health").status_code == 200
    assert anon_client.get("/config").status_code == 200


def test_wrong_password_and_unknown_email_get_the_same_answer(anon_client, account):
    wrong = _login(anon_client, password="not the password")
    unknown = _login(anon_client, email="nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_the_seeded_dev_user_cannot_sign_in_without_a_password(anon_client):
    assert _login(anon_client, email=DEV_USER_EMAIL, password="").status_code == 401


def test_login_issues_a_bearer_token_and_a_cookie(anon_client, account, db_session):
    response = _login(anon_client, email="  Operator@Example.com ")
    assert response.status_code == 200
    body = response.json()
    assert body["user"] == {"id": account.id, "email": "operator@example.com"}
    token = body["token"]
    assert response.cookies.get(SESSION_COOKIE) == token
    # Only the hash is stored.
    stored = db_session.query(AuthSession).one()
    assert stored.token_hash == token_hash(token) and token not in stored.token_hash

    anon_client.cookies.clear()
    me = anon_client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200 and me.json()["email"] == "operator@example.com"
    assert anon_client.get("/recordings?surface=diarization", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_cookie_alone_authenticates_the_browser(anon_client, account):
    _login(anon_client)  # TestClient keeps the Set-Cookie
    assert anon_client.get("/auth/me").status_code == 200


def test_expired_session_is_refused(anon_client, account, db_session):
    token = _login(anon_client).json()["token"]
    anon_client.cookies.clear()
    row = db_session.query(AuthSession).one()
    row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    db_session.commit()
    assert anon_client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_logout_ends_only_that_session(anon_client, account):
    first = _login(anon_client).json()["token"]
    second = _login(anon_client).json()["token"]
    anon_client.cookies.clear()
    assert anon_client.post("/auth/logout", headers={"Authorization": f"Bearer {first}"}).status_code == 204
    assert anon_client.get("/auth/me", headers={"Authorization": f"Bearer {first}"}).status_code == 401
    assert anon_client.get("/auth/me", headers={"Authorization": f"Bearer {second}"}).status_code == 200


def test_a_user_sees_only_their_own_recordings(anon_client, account, db_session):
    dev = db_session.query(User).filter_by(email=DEV_USER_EMAIL).one()
    db_session.add(AudioFile(owner_id=dev.id, filename="dev.wav", duration_sec=1.0, surface="diarization"))
    db_session.commit()
    token = _login(anon_client).json()["token"]
    rows = anon_client.get("/recordings?surface=diarization", headers={"Authorization": f"Bearer {token}"}).json()
    assert rows == []


def test_reference_clip_route_is_public_but_needs_the_random_suffix(anon_client, monkeypatch):
    """The clone pod has no account, so the URL itself is the credential."""
    seen = []

    def fake_head(key):
        seen.append(key)
        raise FileNotFoundError(key)

    monkeypatch.setattr("apps.backend_api.routers.voice_clone.s3_client.head_object", fake_head)
    # Guessable path (timestamp only): refused before storage is even asked.
    assert anon_client.get("/voice-clone/reference/1/20260101000000000000").status_code == 404
    assert seen == []
    # Well-formed capability path: reaches storage without a session (404 only because the object is fake).
    path = "1/20260101000000000000-" + "a" * 32
    assert anon_client.get(f"/voice-clone/reference/{path}").status_code == 404
    assert seen == [f"voice-clone/uploads/{path}"]
