import json, random, threading, logging, os, sqlite3, time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _load_env():
    """Read backend/.env (or the project's .env) so keys never need to be typed into the terminal."""
    for p in (Path(__file__).parents[1] / ".env", Path(__file__).parents[2] / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from . import retrieval, verifier, features, embed, auth
from .detector import detector, MODEL as DETECTOR_MODEL
from .examples import CURATED, DUELS, live_example

logging.basicConfig(level=logging.INFO)
for _n in ("httpx", "httpx2", "httpcore"):
    logging.getLogger(_n).setLevel(logging.WARNING)      # keep the console readable
log = logging.getLogger("verity")

# After one complete set-up a marker is written. From then on the models load straight from disk:
# no downloads and no network checks at start-up.
MARK = Path(__file__).parent / ".models_ready"
SIG = "|".join([DETECTOR_MODEL, verifier.NLI, embed.MODEL])
FIRST_RUN = not (MARK.exists() and MARK.read_text() == SIG)
if not FIRST_RUN:
    os.environ["HF_HUB_OFFLINE"] = "1"
state = {"phase": "loading", "detail": "Starting...", "error": None, "first_run": FIRST_RUN, "restart": False}


def _warmup():
    state.update(phase="loading", error=None, restart=False)
    try:
        state["detail"] = "Loading the hallucination detector..."
        detector.load()
        state["detail"] = "Loading the evidence verifier..."
        verifier._load()
        state["detail"] = "Loading semantic search..."
        retrieval.init_nlp()
        embed.load()                                    # optional: keyword ranking is used if this fails
        if embed.ready():
            MARK.write_text(SIG)
        state.update(phase="ready", detail="Ready", first_run=not embed.ready())
    except Exception as e:
        log.exception("model warm-up failed")
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        if offline:
            MARK.unlink(missing_ok=True)                # files are missing: next start will download them
        state.update(phase="error", detail="Model loading failed", error=str(e), restart=offline)


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title="Hallucination Detection and Verification System", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(","),
                   allow_methods=["*"], allow_headers=["*"])
LOCK = threading.Lock()
DB = sqlite3.connect(Path(__file__).parent / "history.db", check_same_thread=False)
DB.execute("create table if not exists h(id integer primary key, ts real, question text, answer text, result text)")

FIELD = {"question": "The question", "answer": "The AI answer", "answer_a": "The first answer", "answer_b": "The second answer",
         "context": "The reference text", "label_a": "The first name", "label_b": "The second name"}


@app.exception_handler(RequestValidationError)
async def _bad_input(request: Request, exc: RequestValidationError):
    """Turn technical validation errors into plain sentences the page can show."""
    msgs = []
    for e in exc.errors():
        name = FIELD.get(str(e["loc"][-1]) if e.get("loc") else "", "The input")
        t, ctx = e.get("type", ""), e.get("ctx", {})
        msgs.append(f"{name} is required." if t == "missing" else
                    f"{name} is too short. It needs at least {ctx.get('min_length')} characters." if t == "string_too_short" else
                    f"{name} is too long. The limit is {ctx.get('max_length')} characters." if t == "string_too_long" else
                    f"{name} is not valid.")
    return JSONResponse(status_code=422, content={"detail": " ".join(dict.fromkeys(msgs))})


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception):
    log.exception("unexpected error")
    return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server. Please try again."})


class Base(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class Q(Base):
    question: str = Field(min_length=3, max_length=500)


class A(Base):
    question: str = Field(min_length=3, max_length=500)
    answer: str = Field(min_length=5, max_length=6000)
    context: str = Field("", max_length=12000)
    use_search: bool = True


class C(Base):
    question: str = Field(min_length=3, max_length=500)
    answer_a: str = Field(min_length=5, max_length=6000)
    answer_b: str = Field(min_length=5, max_length=6000)
    label_a: str = Field("Answer A", max_length=40)
    label_b: str = Field("Answer B", max_length=40)
    context: str = Field("", max_length=12000)
    use_search: bool = True


def _lang_note(*texts):
    letters = [c for t in texts for c in t if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.6:
        return "This system works with English text and English Wikipedia, so results for other languages are unreliable."
    return None


@app.get("/api/health")
def health():
    return {"status": "ok"}


def login_required():
    """Login is compulsory whenever accounts are configured. Set REQUIRE_LOGIN=false only while developing."""
    return auth.enabled() and os.getenv("REQUIRE_LOGIN", "true").strip().lower() not in ("0", "false", "no", "off")


@app.get("/api/config")
def config():
    """Public settings for the page. Only the public anon key is ever sent to the browser."""
    if not auth.enabled():
        return {"auth": False, "required": False}
    return {"auth": True, "required": login_required(), "supabase_url": auth.url(), "supabase_anon_key": auth.key(),
            "public_url": os.getenv("PUBLIC_URL", "").strip().rstrip("/")}


def _who(request: Request, strict=False):
    """(user, token) for a signed-in request, (None, None) for a guest."""
    token = auth.bearer(request)
    if not token or not auth.enabled():          # accounts off: any old token is simply ignored
        return None, None
    try:
        user = auth.user_from_token(token)
    except auth.AuthUnavailable:
        if strict:
            raise HTTPException(503, "The account service is not reachable right now. Please try again.")
        return None, None
    if user is None and strict:
        raise HTTPException(401, "Your session has expired. Please sign in again.")
    return user, token


def _gate(request: Request):
    """Runs before every protected endpoint (before the input is even validated): guests are turned away when login is required."""
    required = login_required()
    user, token = _who(request, strict=required)
    if required and user is None:
        raise HTTPException(401, "Please sign in to use this app.")
    return user, token


def _gate_history(request: Request):
    required = login_required()
    user, token = _who(request, strict=True)
    if required and user is None:
        raise HTTPException(401, "Please sign in to use this app.")
    return user, token


@app.get("/api/me")
def me(request: Request):
    user, _ = _who(request)
    return {"user": user}


def _store(user, token, question, answer, res):
    """Signed-in users: saved to their own Supabase table (row-level security). Guests (only if allowed): local file."""
    if user:
        try:
            auth.save_analysis(token, question, answer, res)
        except Exception:
            log.exception("could not save to account")
            res["limitations"].append("This analysis could not be saved to your account.")
        return
    with LOCK:
        DB.execute("insert into h(ts,question,answer,result) values(?,?,?,?)", (time.time(), question, answer, json.dumps(res)))
        DB.commit()


@app.get("/api/model/status")
def model_status():
    return {**detector.status(), **state, "nli_model": verifier.NLI, "semantic": embed.ready()}


@app.post("/api/model/load")
def model_load():
    """Retry after a failed start-up load."""
    if state["phase"] == "error" and not state["restart"]:
        threading.Thread(target=_warmup, daemon=True).start()
    return state


def _gather(q, a, max_ent=5):
    try:
        return retrieval.gather(q, a, max_ent=max_ent), None
    except Exception as e:
        return [], f"Wikipedia retrieval failed: {e}"


def _require_ready():
    if state["phase"] != "ready":
        raise HTTPException(503, "The system is still starting up. Please wait a moment and try again.")


def _evaluate(question, answer, ctx, sources, limits):
    """Detector spans + claim verification for one answer against shared evidence."""
    try:
        spans = [s for s in detector.detect(ctx, question, answer) if s.get("confidence", 1.0) >= verifier.CFG["det_min"]]
    except Exception as e:
        raise HTTPException(503, f"Detector unavailable: {e}")
    claims = []
    if sources:
        try:
            for pos, c in verifier.extract_claims(answer):
                claims.append({"start": pos, "end": pos + len(c), "text": c.strip(), **verifier.verify(c, sources, answer)})
        except Exception as e:
            limits.append(f"Claim verification failed: {e}")
    else:
        limits.append("No retrieved sources; claim-level verification skipped.")
    for c in claims:
        c["flagged"] = any(s["start"] < c["end"] and s["end"] > c["start"] for s in spans)
    n = lambda l: sum(c["label"] == l for c in claims)
    prio = [c["text"] for c in claims if c["flagged"] and c["label"] != "SUPPORTED"]
    problems = [c for c in claims if c["label"] == "CONTRADICTED" or (c["flagged"] and c["label"] != "SUPPORTED")]
    level = "High" if (n("CONTRADICTED") or prio) else "Medium" if (spans or n("INSUFFICIENT EVIDENCE")) else "Low"
    summary = {"review_level": level, "supported": n("SUPPORTED"), "contradicted": n("CONTRADICTED"),
               "insufficient": n("INSUFFICIENT EVIDENCE"), "priority_claims": prio,
               "problems": len(problems) if claims else len(spans),
               "note": "Review level is a triage aid, not an accuracy probability."}
    limits = limits + ["Flagged spans are suspicious, not confirmed false. lettuce_trust is not a calibrated accuracy probability."]
    return {"summary": summary, "spans": spans, "features": features.extract(answer, " ".join(ctx), spans), "claims": claims,
            "sources": [{k: s[k] for k in ("title", "url", "publisher")} for s in sources], "limitations": limits}


@app.post("/api/retrieve/wikipedia")
def wiki(b: Q, who=Depends(_gate)):
    try:
        return {"sources": retrieval.wikipedia(b.question), "error": None}
    except Exception as e:
        return {"sources": [], "error": f"Wikipedia retrieval failed: {e}"}


@app.post("/api/ask")
def ask(b: Q, who=Depends(_gate)):
    base = {"question": b.question, "type": "extractive summary (not LLM-generated)"}
    none = {"confident": False, "summary": None, "evidence": [], "queries": [], "sources": []}
    note = _lang_note(b.question)
    if note:
        return {**base, **none, "error": note}
    try:
        return {**base, "error": None, **retrieval.answer(b.question)}
    except Exception as e:
        return {**base, **none, "error": f"Wikipedia retrieval failed: {e}"}


def _prepare(question, answer, manual, use_search, max_ent=5):
    limits, sources = [], []
    if use_search:
        sources, err = _gather(question, answer, max_ent)
        if err:
            limits.append(err)
    ctx = retrieval.build_context(question, answer, sources, manual)
    if not ctx:
        raise HTTPException(422, "There is no reference text to check against. " + (" ".join(limits) or "Turn on Wikipedia checking or paste reference text."))
    note = _lang_note(question, answer)
    if note:
        limits.append(note)
    return limits, sources, ctx


@app.post("/api/analyze")
def analyze(b: A, who=Depends(_gate)):
    _require_ready()
    limits, sources, ctx = _prepare(b.question, b.answer, b.context, b.use_search)
    res = _evaluate(b.question, b.answer, ctx, sources, limits)
    _store(*who, b.question, b.answer, res)
    return res


def _metrics(r):
    s = r["summary"]
    return {"problems": s["problems"], "claims": len(r["claims"]), "supported": s["supported"], "contradicted": s["contradicted"],
            "insufficient": s["insufficient"], "flagged_spans": len(r["spans"]), "flagged_pct": round(100 * r["features"]["frac_flagged"])}


def _duel(ra, rb, la, lb):
    ma, mb = _metrics(ra), _metrics(rb)
    key = lambda m: (m["problems"], m["contradicted"], m["flagged_pct"])
    if key(ma) == key(mb):
        winner, head = "tie", "No clear difference between the two answers"
    else:
        winner = "a" if key(ma) < key(mb) else "b"
        head = (la if winner == "a" else lb) + " has fewer problems"
    reasons = [f"{lab}: {la} {ma[k]}, {lb} {mb[k]}" for k, lab in
               (("problems", "Problem claims"), ("contradicted", "Contradicted claims"), ("flagged_pct", "Percent of text flagged")) if ma[k] != mb[k]]
    return {"winner": winner, "headline": head, "reasons": reasons, "a": ma, "b": mb,
            "note": "A problem is a claim the evidence contradicts, or one the detector flagged that the evidence does not support. Both answers were checked against the same sources."}


@app.post("/api/compare")
def compare(b: C, who=Depends(_gate)):
    _require_ready()
    la, lb = b.label_a.strip() or "Answer A", b.label_b.strip() or "Answer B"
    limits, sources, ctx = _prepare(b.question, b.answer_a + " " + b.answer_b, b.context, b.use_search, max_ent=8)
    ra = _evaluate(b.question, b.answer_a, ctx, sources, list(limits))
    rb = _evaluate(b.question, b.answer_b, ctx, sources, list(limits))
    return {"a": ra, "b": rb, "duel": _duel(ra, rb, la, lb), "labels": [la, lb]}


@app.get("/api/history")
def history(who=Depends(_gate_history)):
    user, token = who
    if user:
        try:
            return auth.list_analyses(token)
        except Exception:
            log.exception("could not load account history")
            raise HTTPException(503, "Could not load your history from your account. Please try again.")
    return [{"id": r[0], "ts": r[1], "question": r[2], "answer": r[3], "result": json.loads(r[4])}
            for r in DB.execute("select * from h order by id desc limit 50")]


@app.delete("/api/history/{hid}")
def history_delete(hid: int, who=Depends(_gate_history)):
    user, token = who
    if user:
        try:
            auth.delete_analysis(token, hid)
        except Exception:
            raise HTTPException(503, "Could not delete it from your account. Please try again.")
        return {"deleted": hid}
    with LOCK:
        DB.execute("delete from h where id=?", (hid,))
        DB.commit()
    return {"deleted": hid}


@app.delete("/api/history")
def history_clear(who=Depends(_gate_history)):
    user, token = who
    if user:
        try:
            auth.clear_analyses(token, user["id"])
        except Exception:
            raise HTTPException(503, "Could not clear your account history. Please try again.")
        return {"deleted": "all"}
    with LOCK:
        n = DB.execute("delete from h").rowcount
        DB.commit()
    return {"deleted": n}


@app.get("/api/example")
def example(mode: str = "curated", exclude: int = -1, who=Depends(_gate)):
    if mode == "live":
        try:
            return live_example(retrieval.HDR)
        except Exception as e:
            raise HTTPException(502, "Could not build a live example: " + str(e))
    bank = DUELS if mode == "duel" else CURATED
    i = random.choice([k for k in range(len(bank)) if k != exclude])
    return {**bank[i], "index": i}


app.mount("/", StaticFiles(directory=Path(__file__).parents[2] / "frontend", html=True), name="ui")
