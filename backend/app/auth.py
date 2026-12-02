"""Supabase accounts. The app verifies the user's session token with Supabase and keeps each user's history in a
row-level-secured table, using the USER'S OWN token. Only the public anon key is ever used here.
The service-role / secret key must never be put in this app."""
import base64, datetime, json, logging, os, time

import httpx

log = logging.getLogger("auth")


class AuthUnavailable(Exception):
    """The Supabase service could not be reached."""


def url():
    return os.getenv("SUPABASE_URL", "").strip().rstrip("/")


def key():
    return os.getenv("SUPABASE_ANON_KEY", "").strip()


def looks_secret(k):
    """True for service-role / secret keys, which must never reach a browser."""
    if k.startswith("sb_secret_"):
        return True
    parts = k.split(".")
    if len(parts) == 3:
        try:
            body = parts[1] + "=" * (-len(parts[1]) % 4)
            return json.loads(base64.urlsafe_b64decode(body)).get("role") == "service_role"
        except Exception:
            return False
    return False


def enabled():
    u, k = url(), key()
    if k and looks_secret(k):
        log.error("SUPABASE_ANON_KEY looks like a secret/service-role key. Refusing to use it. Use the public anon key.")
        return False
    return bool(u.startswith(("https://", "http://")) and k)


def _http(method, endpoint, **kw):
    return httpx.request(method, url() + endpoint, timeout=8, **kw)


def bearer(request):
    h = request.headers.get("authorization", "")
    return h[7:].strip() if h.lower().startswith("bearer ") else None


_cache = {}


def user_from_token(token):
    """The signed-in user for this token, None if the token is invalid or expired. Cached for 60 seconds."""
    if not enabled() or not token:
        return None
    hit = _cache.get(token)
    if hit and hit[0] > time.time():
        return hit[1]
    try:
        r = _http("GET", "/auth/v1/user", headers={"apikey": key(), "Authorization": "Bearer " + token})
    except httpx.HTTPError as e:
        raise AuthUnavailable(str(e))
    if r.status_code == 200:
        u = r.json()
        user = {"id": u["id"], "email": u.get("email")}
        if len(_cache) > 500:
            _cache.clear()
        _cache[token] = (time.time() + 60, user)
        return user
    if r.status_code in (401, 403):
        return None
    raise AuthUnavailable(f"auth service answered {r.status_code}")


def _headers(token, **extra):
    return {"apikey": key(), "Authorization": "Bearer " + token, "Content-Type": "application/json", **extra}


def _check(r, what):
    if r.status_code >= 300:
        raise RuntimeError(f"{what} failed ({r.status_code}): {r.text[:200]}")


def _epoch(s):
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return time.time()


def save_analysis(token, question, answer, result):
    _check(_http("POST", "/rest/v1/analyses", headers=_headers(token, Prefer="return=minimal"),
                 json={"question": question, "answer": answer, "result": result}), "save")


def list_analyses(token):
    r = _http("GET", "/rest/v1/analyses", headers=_headers(token),
              params={"select": "id,created_at,question,answer,result", "order": "created_at.desc", "limit": "50"})
    _check(r, "load")
    return [{"id": x["id"], "ts": _epoch(x["created_at"]), "question": x["question"], "answer": x["answer"], "result": x["result"]}
            for x in r.json()]


def delete_analysis(token, hid):
    _check(_http("DELETE", "/rest/v1/analyses", headers=_headers(token), params={"id": f"eq.{int(hid)}"}), "delete")


def clear_analyses(token, user_id):
    _check(_http("DELETE", "/rest/v1/analyses", headers=_headers(token), params={"user_id": f"eq.{user_id}"}), "clear")
