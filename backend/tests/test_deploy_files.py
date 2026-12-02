"""Guards the deployment package: the secrets stay home and the image can really start."""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_dockerfile_copies_only_files_that_exist_and_starts_the_app():
    d = (ROOT / "Dockerfile").read_text()
    assert "backend/requirements.txt" in d and (ROOT / "backend" / "requirements.txt").exists()
    assert "tests/tune.py" in d and (ROOT / "backend" / "tests" / "tune.py").exists()
    assert "download_models.py" in d and (ROOT / "backend" / "download_models.py").exists()
    assert "app.main:app" in d and "7860" in d and "HF_HUB_OFFLINE=1" in d and "USER user" in d

def test_secrets_never_reach_the_image_or_git():
    assert {".env", "**/.env"} & set((ROOT / ".dockerignore").read_text().split())
    assert "**/.venv" in (ROOT / ".dockerignore").read_text()
    assert ".env" in (ROOT / ".gitignore").read_text().split()

def test_space_header_in_readme():
    head = (ROOT / "README.md").read_text().split("---")[1]
    assert "sdk: docker" in head and "app_port: 7860" in head

def test_marker_written_at_build_time_matches_what_the_app_expects(monkeypatch):
    import download_models
    from app import main
    assert download_models.signature() == main.SIG

def test_env_example_lists_every_setting_and_holds_no_real_keys():
    t = (ROOT / "backend" / ".env.example").read_text()
    for k in ("SUPABASE_URL=", "SUPABASE_ANON_KEY=", "REQUIRE_LOGIN=", "PUBLIC_URL=", "WIKI_USER_AGENT="):
        assert k in t
    assert not re.search(r"eyJ[A-Za-z0-9_-]{20,}|sb_secret_|sb_publishable_[A-Za-z0-9]{10,}", t)

def test_guides_mention_the_phone_fix():
    assert "PUBLIC_URL" in (ROOT / "DEPLOY.md").read_text() and "Site URL" in (ROOT / "SUPABASE_SETUP.md").read_text()
