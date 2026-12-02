import pytest
from app import retrieval as R, verifier as V

ACCOUNT_VARS = ("SUPABASE_URL", "SUPABASE_ANON_KEY", "REQUIRE_LOGIN", "PUBLIC_URL")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Tests must never touch the real internet, and must ignore YOUR .env (your real Supabase keys stay untouched)."""
    def blocked(*a, **k):
        raise RuntimeError("network is disabled in tests")
    monkeypatch.setattr(R, "_get", blocked)
    for v in ACCOUNT_VARS:
        monkeypatch.delenv(v, raising=False)
    R.clear_cache()
    saved = dict(V.CFG)                          # your own calibration.json must never change what the tests expect
    V.CFG.clear(); V.CFG.update(V.DEFAULTS); R.SEM_MIN = V.DEFAULTS["sem_min"]; V.clear_cache()
    yield
    V.CFG.clear(); V.CFG.update(saved); R.SEM_MIN = saved["sem_min"]; V.clear_cache()
