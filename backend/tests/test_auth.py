"""Accounts: simulated Supabase (no real project needed). Checks who can see what, and that failures never lose an analysis."""
import json
import httpx
import pytest
from app import auth, main
from test_app import client, A_OK, DUEL  # noqa: F401  (shared fixtures)


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code, self._b, self.text = status, body, json.dumps(body)

    def json(self):
        return self._b


def _setup(monkeypatch, required):
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-public-key")
    monkeypatch.setenv("REQUIRE_LOGIN", "true" if required else "false")
    auth._cache.clear()
    calls, rows = [], []

    def fake(method, endpoint, **kw):
        calls.append((method, endpoint, kw))
        tok = kw.get("headers", {}).get("Authorization", "")
        if endpoint == "/auth/v1/user":
            return Resp(200, {"id": "user-1", "email": "a@b.com"}) if tok == "Bearer good" else Resp(401, {"msg": "bad token"})
        if endpoint == "/rest/v1/analyses":
            if method == "POST":
                rows.append(kw["json"]); return Resp(201, {})
            if method == "GET":
                return Resp(200, [{"id": 7, "created_at": "2026-11-09T10:11:12.123456+00:00", "question": "q", "answer": "a", "result": {"summary": {}, "spans": []}}])
            return Resp(204, {})
        return Resp(404, {})
    monkeypatch.setattr(auth, "_http", fake)
    return calls, rows


@pytest.fixture
def sb(monkeypatch):
    """Accounts configured, guests still allowed (REQUIRE_LOGIN=false)."""
    return _setup(monkeypatch, False)


@pytest.fixture
def sbr(monkeypatch):
    """Accounts configured and login compulsory (the real setting)."""
    return _setup(monkeypatch, True)


GOOD = {"Authorization": "Bearer good"}
BAD = {"Authorization": "Bearer expired"}


def guest_rows():
    return main.DB.execute("select count(*) from h").fetchone()[0]


def test_config_off_without_keys(client, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False); monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    assert client.get("/api/config").json() == {"auth": False, "required": False}

def test_config_on_sends_only_the_public_key(client, sb):
    c = client.get("/api/config").json()
    assert c == {"auth": True, "required": False, "supabase_url": "https://proj.supabase.co", "supabase_anon_key": "anon-public-key", "public_url": ""}

@pytest.mark.parametrize("secret", ["sb_secret_abc123",
    "eyJhbGciOiJIUzI1NiJ9." + __import__("base64").urlsafe_b64encode(b'{"role":"service_role"}').decode().rstrip("=") + ".sig"])
def test_secret_keys_are_refused_and_never_sent(client, monkeypatch, secret):
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co"); monkeypatch.setenv("SUPABASE_ANON_KEY", secret)
    r = client.get("/api/config").json()
    assert r == {"auth": False, "required": False} and secret not in json.dumps(r)

def test_anon_jwt_is_accepted(client, monkeypatch):
    anon = "eyJhbGciOiJIUzI1NiJ9." + __import__("base64").urlsafe_b64encode(b'{"role":"anon"}').decode().rstrip("=") + ".sig"
    monkeypatch.setenv("SUPABASE_URL", "https://proj.supabase.co"); monkeypatch.setenv("SUPABASE_ANON_KEY", anon)
    assert client.get("/api/config").json()["auth"] is True

def test_me(client, sb):
    assert client.get("/api/me").json() == {"user": None}
    assert client.get("/api/me", headers=GOOD).json()["user"] == {"id": "user-1", "email": "a@b.com"}
    assert client.get("/api/me", headers=BAD).json() == {"user": None}

def test_signed_in_analysis_is_saved_to_the_users_own_account_not_the_local_file(client, sb):
    calls, rows = sb
    before = guest_rows()
    assert client.post("/api/analyze", json=A_OK, headers=GOOD).status_code == 200
    assert guest_rows() == before and len(rows) == 1
    assert rows[0]["question"] == A_OK["question"] and "summary" in rows[0]["result"]
    post = next(c for c in calls if c[0] == "POST")
    h = post[2]["headers"]
    assert h["apikey"] == "anon-public-key" and h["Authorization"] == "Bearer good"      # the USER's token, so row-level security applies

def test_guest_analysis_still_uses_the_local_file(client, sb):
    calls, rows = sb
    before = guest_rows()
    assert client.post("/api/analyze", json=A_OK).status_code == 200
    assert guest_rows() == before + 1 and rows == []

def test_expired_token_still_lets_the_analysis_run(client, sb):
    before = guest_rows()
    assert client.post("/api/analyze", json=A_OK, headers=BAD).status_code == 200
    assert guest_rows() == before + 1

def test_failed_save_never_loses_the_result(client, sb, monkeypatch):
    monkeypatch.setattr(auth, "save_analysis", lambda *a: (_ for _ in ()).throw(RuntimeError("db down")))
    r = client.post("/api/analyze", json=A_OK, headers=GOOD)
    assert r.status_code == 200 and any("could not be saved" in l for l in r.json()["limitations"])

def test_history_for_a_signed_in_user(client, sb):
    calls, _ = sb
    h = client.get("/api/history", headers=GOOD).json()
    assert h[0]["id"] == 7 and isinstance(h[0]["ts"], float) and h[0]["question"] == "q"
    assert client.delete("/api/history/7", headers=GOOD).status_code == 200
    assert client.delete("/api/history", headers=GOOD).json() == {"deleted": "all"}
    deletes = [c for c in calls if c[0] == "DELETE"]
    assert deletes[0][2]["params"] == {"id": "eq.7"} and deletes[1][2]["params"] == {"user_id": "eq.user-1"}

def test_history_with_an_expired_session_asks_to_sign_in_again(client, sb):
    r = client.get("/api/history", headers=BAD)
    assert r.status_code == 401 and "sign in again" in r.json()["detail"]
    assert client.delete("/api/history", headers=BAD).status_code == 401

def test_account_service_down_is_a_clear_503(client, sb, monkeypatch):
    monkeypatch.setattr(auth, "_http", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    auth._cache.clear()
    r = client.get("/api/history", headers=GOOD)
    assert r.status_code == 503 and "not reachable" in r.json()["detail"]
    assert client.post("/api/analyze", json=A_OK, headers=GOOD).status_code == 200      # analysis still works as a guest

def test_guest_history_is_untouched_by_accounts(client, sb):
    client.post("/api/analyze", json=A_OK)
    assert len(client.get("/api/history").json()) >= 1 and client.delete("/api/history").json()["deleted"] >= 1

def test_token_checks_are_cached(client, sb):
    calls, _ = sb
    client.get("/api/me", headers=GOOD); client.get("/api/me", headers=GOOD); client.get("/api/me", headers=GOOD)
    assert sum(1 for c in calls if c[1] == "/auth/v1/user") == 1

def test_tokens_are_not_trusted_when_accounts_are_off(client, monkeypatch):
    monkeypatch.delenv("SUPABASE_URL", raising=False); monkeypatch.delenv("SUPABASE_ANON_KEY", raising=False)
    assert client.get("/api/me", headers=GOOD).json() == {"user": None}
    assert client.get("/api/history", headers=GOOD).status_code == 200      # treated as a guest, no crash


# ================= login is compulsory =================
PROTECTED = [("post", "/api/analyze", A_OK), ("post", "/api/compare", DUEL), ("post", "/api/ask", {"question": "who is somebody"}),
             ("post", "/api/retrieve/wikipedia", {"question": "somebody"}), ("get", "/api/example", None), ("get", "/api/history", None),
             ("delete", "/api/history", None), ("delete", "/api/history/3", None)]


def call(client, method, path, body=None, headers=None):
    kw = {"headers": headers or {}}
    if body is not None:
        kw["json"] = body
    return getattr(client, method)(path, **kw)


def test_guests_are_turned_away_from_every_feature(client, sbr):
    for m, path, body in PROTECTED:
        r = call(client, m, path, body)
        assert r.status_code == 401 and "sign in" in r.json()["detail"].lower(), (path, r.status_code)

def test_login_is_checked_before_the_input_is_validated(client, sbr):
    assert client.post("/api/analyze", json={}).status_code == 401           # not 422: a guest learns nothing about the API

def test_expired_session_is_a_401_with_a_clear_message(client, sbr):
    for m, path, body in PROTECTED:
        r = call(client, m, path, body, BAD)
        assert r.status_code == 401 and "expired" in r.json()["detail"], path

def test_signed_in_users_can_use_everything(client, sbr):
    calls, rows = sbr
    for m, path, body in PROTECTED:
        assert call(client, m, path, body, GOOD).status_code == 200, path
    assert len(rows) == 1                                                       # the analysis went to their own account

def test_public_endpoints_stay_open_so_the_login_page_can_load(client, sbr):
    for path in ("/api/health", "/api/config", "/api/model/status", "/"):
        assert client.get(path).status_code == 200, path

def test_config_tells_the_page_login_is_required_and_where_the_public_site_is(client, sbr, monkeypatch):
    monkeypatch.setenv("PUBLIC_URL", "https://my-app.hf.space/")
    c = client.get("/api/config").json()
    assert c["required"] is True and c["public_url"] == "https://my-app.hf.space"

def test_login_can_be_switched_off_for_development(client, sb):
    assert client.post("/api/analyze", json=A_OK).status_code == 200

def test_account_service_down_blocks_protected_calls_clearly(client, sbr, monkeypatch):
    monkeypatch.setattr(auth, "_http", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("down")))
    auth._cache.clear()
    r = client.post("/api/analyze", json=A_OK, headers=GOOD)
    assert r.status_code == 503 and "not reachable" in r.json()["detail"]

def test_no_login_wall_when_accounts_are_not_configured(client):
    assert client.post("/api/analyze", json=A_OK).status_code == 200
    assert client.get("/api/config").json() == {"auth": False, "required": False}
