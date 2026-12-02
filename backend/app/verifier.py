import json, logging, os, re
from pathlib import Path
from . import retrieval as R
from .retrieval import STOP, entities, norm, relevant_sentences, sentence_spans, sentences, tok

NLI = os.getenv("NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
log = logging.getLogger("verifier")
# Every decision threshold in one place. Defaults are sensible; `python tests/tune.py` measures your real models and writes
# app/calibration.json, which is loaded here at start-up.
DEFAULTS = {"support": 0.70,    # entailment needed to call a claim supported
            "weak_ent": 0.55,   # ... or this much, if the model also sees almost no contradiction
            "weak_con": 0.05,
            "contra": 0.90,     # contradiction needed (against the combined evidence) to call a claim contradicted
            "lex_on": True,     # accept a claim whose every name and number appears in an evidence sentence the model did not contradict
            "lex_cov": 0.75, "lex_con": 0.50,
            "sem_min": 0.30,    # minimum meaning-similarity for a sentence to count as evidence
            "det_min": 0.50}    # minimum detector confidence for a span to be shown
CAL_FILE = Path(__file__).parent / "calibration.json"
CFG = dict(DEFAULTS)


def load_calibration(path=CAL_FILE):
    CFG.clear()
    CFG.update(DEFAULTS)
    try:
        if Path(path).exists():
            CFG.update({k: v for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items() if k in DEFAULTS})
    except Exception as e:
        log.warning("ignoring unreadable calibration file: %s", e)
    R.SEM_MIN = CFG["sem_min"]


load_calibration()
_NLI_CACHE = {}


def clear_cache():
    _NLI_CACHE.clear()
NAME = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
PRON = {"he", "she", "it", "they", "this", "these", "those", "his", "her", "its", "their"}
AUX = {"was", "is", "were", "are", "has", "had", "have", "will", "can", "could", "would", "did", "does", "do"}
LEAD = {"first", "also", "later", "then", "still", "soon", "initially", "originally", "eventually", "subsequently", "now"}
IRREG = set("""won made wrote began became took gave led ran built found held left met saw sold spent taught thought told brought bought caught
    chose came drew drove fell flew got grew heard kept knew lost paid rose sent set showed sang spoke stood stole threw wore lived died""".split())
NEG = re.compile(r"\b(?:not|never|no|neither|nor|without|cannot)\b|n't", re.I)
_tok = _mod = None


def _load():
    global _tok, _mod
    if _mod is None:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _tok = AutoTokenizer.from_pretrained(NLI)
        _mod = AutoModelForSequenceClassification.from_pretrained(NLI).eval()


def _nli(premise, hypothesis):
    import torch
    x = _tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        p = torch.softmax(_mod(**x).logits, -1)[0]
    d = {_mod.config.id2label[i].lower(): float(p[i]) for i in range(len(p))}
    return d.get("entailment", 0.0), d.get("contradiction", 0.0)


def extract_claims(answer):
    """One claim per sentence (abbreviation-aware), with its position in the answer."""
    return [(a, answer[a:b]) for a, b in sentence_spans(answer) if len(answer[a:b].split()) >= 4]


def resolve_pronoun(claim, answer):
    """Heuristic: replace a leading He/She/His/Her with the first full name in the answer."""
    m = NAME.search(answer)
    if not m:
        return claim
    name, c = m.group(), claim.strip()
    for pro, rep in (("He ", name + " "), ("She ", name + " "), ("His ", name + "'s "), ("Her ", name + "'s ")):
        if c.startswith(pro):
            return rep + c[len(pro):]
    return claim


def resolve_topic(claim, answer):
    """Replace a leading It/Its with the main subject of the answer (usually the first name or topic mentioned)."""
    ents = entities(answer)
    if not ents:
        return claim
    c = claim.strip()
    for pro, rep in (("It ", ents[0] + " "), ("Its ", ents[0] + "'s ")):
        if c.startswith(pro):
            return rep + c[len(pro):]
    return claim


def _is_verb(w):
    w = w.lower().strip(",")
    return w in IRREG or (len(w) > 3 and w.endswith("ed"))


def split_claim(claim):
    """Split 'X was made by A and first released in 1991.' into separate facts. Returns a list of parts; each part is a
    list of alternative wordings (the grammar of the second half is ambiguous), or [] when the claim is a single fact."""
    c = claim.strip().rstrip(".!?")
    m = re.search(r",?\s+and\s+", c)
    if not m:
        return []
    left, right = c[:m.start()], c[m.end():]
    lw, rw = left.split(), right.split()
    if len(lw) < 3 or len(rw) < 2:
        return []
    ai = next((i for i, w in enumerate(lw) if w.lower() in AUX), None)
    vi = next((i for i, w in enumerate(lw) if i > 0 and _is_verb(w)), None)
    k = 1 if rw[0].lower() in LEAD and len(rw) > 2 else 0
    first = rw[k].lower()
    alts = []
    if ai is not None and ai > 0:
        subj, aux = " ".join(lw[:ai]), lw[ai]
        if first in AUX:
            alts = [f"{subj} {right}."]
        elif _is_verb(first):
            alts = ([f"{subj} {aux} {right}."] if first not in IRREG else []) + [f"{subj} {right}."]
    elif vi is not None and _is_verb(first):
        alts = [f"{' '.join(lw[:vi])} {right}."]
    if not alts:
        return []
    return [[left + "."], alts]


def _src(src):
    return {"title": src["title"], "url": src["url"], "publisher": src["publisher"]}


def _squash(t):
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def _verbatim(claim, sources):
    """A claim that appears word for word in a source is supported by definition (no model needed)."""
    c = _squash(claim)
    if len(c) < 20:
        return None
    for s in sources:
        for text in (s.get("full") or "", s["text"]):
            if text and c in _squash(text):
                return next((x for x in sentences(text) if c in _squash(x)), claim.strip()), s
    return None


def _terms(hyp):
    nums = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", hyp)}
    caps = {norm(w.lower()) for w in re.findall(r"\b[A-Z][A-Za-z'-]+", hyp) if len(w) >= 3 and w.lower() not in STOP}
    return nums, caps


def lex_cov(hyp, text):
    """How much of the claim the evidence sentence shares, or None if a name or number is missing or negation differs."""
    if bool(NEG.search(hyp)) != bool(NEG.search(text)):
        return None
    nums, caps = _terms(hyp)
    if not nums and not caps:
        return None
    tn = {n.replace(",", "") for n in re.findall(r"\d[\d,]*", text)}
    tt = tok(text)
    if not nums <= tn or not caps <= tt:
        return None
    ht = tok(hyp)
    return len(ht & tt) / max(len(ht), 1)


def _lexical_support(hyp, text):
    c = lex_cov(hyp, text)
    return c is not None and c >= CFG["lex_cov"]


def _window(src, sent):
    """The sentence together with the one before it, so 'He first released it in 1991' keeps its subject."""
    ss = sentences(src.get("full") or src["text"])
    try:
        i = ss.index(sent)
    except ValueError:
        return sent
    return " ".join(ss[max(0, i - 1): i + 1])


def _supported(ent, con):
    return ent >= CFG["support"] or (ent >= CFG["weak_ent"] and con <= CFG["weak_con"])


def _nli_c(premise, hyp):
    k = (_nli, premise, hyp)                       # keyed by the model function too, so swapping models never reuses old answers
    if k not in _NLI_CACHE:
        _NLI_CACHE[k] = _nli(premise, hyp)
    return _NLI_CACHE[k]


def _decide(rows):
    """rows: one per evidence passage (the last is the combined evidence). First supported passage wins; then the
    term-match fallback; then a clear contradiction of the combined evidence; otherwise not enough evidence."""
    for r in rows:
        if _supported(r["ent"], r["con"]):
            return {"label": "SUPPORTED", "score": r["ent"], "evidence": r["text"], "source": _src(r["src"])}
    if CFG["lex_on"]:
        for r in rows:
            if r["kind"] != "joined" and r["con"] < CFG["lex_con"] and r["lex"] is not None and r["lex"] >= CFG["lex_cov"]:
                return {"label": "SUPPORTED", "score": 0.6, "evidence": r["text"], "source": _src(r["src"])}
    j = rows[-1]
    if j["kind"] == "joined" and j["con"] >= CFG["contra"]:
        return {"label": "CONTRADICTED", "score": j["con"], "evidence": j["text"], "source": _src(j["src"])}
    return {"label": "INSUFFICIENT EVIDENCE", "score": max(r["ent"] for r in rows), "evidence": None, "source": None}


def _judge(hyp, sources):
    cands = relevant_sentences(hyp, sources, 10)[:4]
    if not cands:
        return {"label": "INSUFFICIENT EVIDENCE", "score": 0.0, "evidence": None, "source": None}
    joined = " ".join(c[1] for c in cands)
    premises = []
    for _, sent, src in cands:
        premises.append((sent, src, "single"))
        if sent.split()[0].lower().strip(",") in PRON:
            w = _window(src, sent)
            if w != sent:
                premises.append((w, src, "window"))
    premises.append((joined, cands[0][2], "joined"))
    rows = []
    for text, src, kind in premises:
        ent, con = _nli_c(text, hyp)
        rows.append({"kind": kind, "text": text, "src": src, "ent": ent, "con": con, "lex": None if kind == "joined" else lex_cov(hyp, text)})
        if _supported(ent, con):
            break
    return _decide(rows)


def _atom(claim, sources, answer):
    """One fact, judged as written and with its pronoun resolved, so a wrong guess about who 'He' is cannot create a false alarm."""
    variants = [(claim, False)]
    person, topic = resolve_pronoun(claim, answer), resolve_topic(claim, answer)
    if person != claim:
        variants.append((person, True))
    if topic != claim:
        variants.append((topic, False))
    results = []
    for text, strict in variants:
        r = _judge(text, sources)
        if r["label"] == "SUPPORTED":
            return r
        results.append((r, strict))
    for r, strict in results:
        if r["label"] == "CONTRADICTED" and (not strict or results[0][0]["label"] == "CONTRADICTED"):
            return r
    return {"label": "INSUFFICIENT EVIDENCE", "score": max(r["score"] for r, _ in results), "evidence": None, "source": None}


def _best(alts, sources, answer):
    """Several wordings of the same fact: a supporting one wins, then a contradicting one."""
    rs = [_atom(a, sources, answer) for a in alts]
    for label in ("SUPPORTED", "CONTRADICTED"):
        for r in rs:
            if r["label"] == label:
                return r
    return rs[0]


def verify(claim, sources, answer=""):
    hit = _verbatim(claim, sources)
    if hit:
        return {"label": "SUPPORTED", "score": 1.0, "evidence": hit[0], "source": _src(hit[1]), "parts": []}
    _load()
    whole = _atom(claim, sources, answer)
    parts = split_claim(claim) if whole["label"] == "INSUFFICIENT EVIDENCE" else []
    if not parts:
        return {**whole, "parts": []}
    done = [(alts[0], _best(alts, sources, answer)) for alts in parts]      # (text, result) for each fact
    labels = [r["label"] for _, r in done]
    shown = [{"text": t, "label": r["label"]} for t, r in done]
    if "CONTRADICTED" in labels:
        r = done[labels.index("CONTRADICTED")][1]
        return {**r, "parts": shown}
    if all(l == "SUPPORTED" for l in labels):
        return {**done[0][1], "score": min(r["score"] for _, r in done), "parts": shown}
    return {**whole, "parts": shown}
