"""The measuring and tuning toolkit, checked with simulated models so a 20-minute real run is never wasted on a bug in the tools."""
import json, pathlib, sys
import pytest
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import benchmark_cases as BC
import evalkit as E
from app import main, retrieval as R, verifier as V

SRC = [{"title": "France", "url": "u", "publisher": "W", "text": "The capital city of France is Paris and it is large."}]


# ---------- dataset ----------
def test_every_sentence_is_exactly_one_claim_and_labels_are_valid():
    assert E.check_alignment() == []

def test_dataset_covers_every_weak_spot():
    cats = {c for c, _, _ in BC.CASES}
    assert {"true_simple", "true_numbers", "wrong_name", "wrong_number", "negation_false", "negation_true", "compound", "pronoun",
            "india", "science", "tech", "history_geo", "paraphrase", "vague"} <= cats
    golds = [g for _, _, items in BC.CASES for _, g in items]
    assert len(golds) >= 150 and golds.count("T") > 40 and golds.count("F") > 40 and golds.count("U") >= 5
    assert len(BC.ASK_CASES) >= 30

def test_dataset_has_no_duplicate_questions_with_the_same_answer():
    keys = [(q, tuple(t for t, _ in items)) for _, q, items in BC.CASES]
    assert len(keys) == len(set(keys))


# ---------- scoring ----------
@pytest.mark.parametrize("gold,label,flagged,expected", [
    ("T", "SUPPORTED", False, "ok"), ("T", "SUPPORTED", True, "ok"), ("T", "INSUFFICIENT EVIDENCE", False, "miss"),
    ("T", "INSUFFICIENT EVIDENCE", True, "false_alarm"), ("T", "CONTRADICTED", False, "false_alarm"),
    ("F", "CONTRADICTED", False, "ok"), ("F", "INSUFFICIENT EVIDENCE", True, "ok"), ("F", "INSUFFICIENT EVIDENCE", False, "miss"),
    ("F", "SUPPORTED", True, "dangerous"), ("U", "INSUFFICIENT EVIDENCE", True, "ok"), ("U", "SUPPORTED", False, "ok"), ("U", "CONTRADICTED", False, "false_alarm"),
])
def test_outcome_rules(gold, label, flagged, expected):
    assert E.outcome(gold, label, flagged) == expected

def row(gold, label, flagged=False, cat="c"):
    return {"i": 0, "cat": cat, "claim": "A claim with some words.", "gold": gold, "label": label, "flagged": flagged, "score": .5, "evidence": "Evidence.", "parts": []}

def test_harm_costs_more_than_a_miss():
    ok, miss, harm = row("T", "SUPPORTED"), row("T", "INSUFFICIENT EVIDENCE"), row("T", "CONTRADICTED")
    assert E.utility([ok]) > E.utility([miss]) > E.utility([harm]) and E.utility([]) == 0
    assert E.utility([row("F", "SUPPORTED")]) < E.utility([row("F", "INSUFFICIENT EVIDENCE")])

def test_summary_counts_and_report_text():
    rows = [row("T", "SUPPORTED", cat="a"), row("T", "CONTRADICTED", cat="a"), row("F", "SUPPORTED", cat="b"), row("F", "CONTRADICTED", cat="b"), row("U", "INSUFFICIENT EVIDENCE", cat="b")]
    cats, total = E.summarize(rows)
    assert cats["a"]["ok"] == 1 and cats["a"]["false_alarm"] == 1 and cats["b"]["dangerous"] == 1 and total["n"] == 5
    text = E.report(rows, [{"q": "q1", "hit": False, "confident": True, "score": .5, "got": "x"}, {"q": "q2", "hit": True, "confident": True, "score": .6, "got": "y"}], [1.0, 2.0, 9.0], "SETTINGS")
    assert "CLAIM CHECKING" in text and "SETTINGS" in text and "confident but wrong 1" in text and "median 2.0" in text
    assert text.index("[DANGEROUS]") < text.index("[FALSE_ALARM]")               # most serious first
    assert "none" in E.report([row("T", "SUPPORTED")])

def test_percentile():
    assert E.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], .9) == 9 and E.percentile([], .9) == 0.0


# ---------- evaluate / prepare end to end with simulated models ----------
def test_prepare_and_evaluate_flag_overlapping_spans_and_respect_det_min(monkeypatch):
    monkeypatch.setattr(R, "gather", lambda q, a: SRC)
    monkeypatch.setattr(main.detector, "detect", lambda ctx, q, a: [{"start": 0, "end": 10, "confidence": 0.6}, {"start": 40, "end": 60, "confidence": 0.95}])
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", lambda p, h: (0.05, 0.1))
    cases = [("x", "Where is Paris?", [("Berlin is the capital of France.", "F"), ("Paris sits on the river Seine.", "T")])]
    prep = E.prepare(main, cases, say=lambda *a: None)
    assert prep[0]["gold"] == ["F", "T"] and prep[0]["sources"] == SRC
    rows = E.evaluate(prep)
    assert [r["flagged"] for r in rows] == [True, True] and len(rows) == 2          # both spans overlap something
    V.CFG["det_min"] = 0.8
    assert [r["flagged"] for r in E.evaluate(prep)] == [False, True]                # the 0.6 span is dropped
    assert prep[0]["vsecs"] >= 0

def test_unreachable_wikipedia_is_recorded_not_fatal(monkeypatch):
    monkeypatch.setattr(R, "gather", lambda q, a: (_ for _ in ()).throw(RuntimeError("offline")))
    prep = E.prepare(main, BC.CASES[:2], say=lambda *a: None)
    assert prep[0]["error"] == "offline" and prep[0]["sources"] == []
    assert all(r["label"] == "INSUFFICIENT EVIDENCE" for r in E.evaluate(prep))

def test_ask_eval(monkeypatch):
    monkeypatch.setattr(R, "answer", lambda q: {"summary": "Fleming discovered it in 1928", "confident": True, "score": .7} if "penicillin" in q else (_ for _ in ()).throw(RuntimeError("x")))
    res = E.ask_eval()
    assert res[0]["hit"] is True and res[1]["hit"] is False and "error" in res[1]


# ---------- settings and tuning ----------
def test_settings_change_decisions(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", lambda p, h: (0.6, 0.2))
    V.CFG["lex_on"] = False
    claim = "Paris is France's capital."
    assert V.verify(claim, SRC)["label"] == "INSUFFICIENT EVIDENCE"
    V.CFG["support"] = 0.5
    assert V.verify(claim, SRC)["label"] == "SUPPORTED"

def test_coordinate_ascent_finds_the_threshold_that_fits_the_data(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None)
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.6, 0.2) if "Paris" in h else (0.05, 0.2))
    V.CFG["lex_on"] = False
    prepared = [{"i": 0, "cat": "x", "q": "q", "answer": "Paris is France's capital. Berlin is France's capital.", "gold": ["T", "F"], "sources": SRC, "spans": [], "secs": 0, "vsecs": 0, "error": None}]
    before = E.utility(E.evaluate(prepared))
    cfg, after = E.coordinate_ascent(prepared, {"support": [0.5, 0.6, 0.7], "weak_ent": [0.4, 0.55], "lex_on": [False]}, passes=2, say=lambda *a: None)
    assert after > before and cfg["support"] <= 0.6 and cfg["weak_ent"] <= cfg["support"] and V.CFG == cfg

@pytest.mark.parametrize("target_first,target_held,adopted", [(0.5, 0.5, True), (0.5, 0.9, False)])
def test_new_settings_are_kept_only_if_they_also_help_on_held_back_cases(monkeypatch, target_first, target_held, adopted):
    prepared = [{"i": k} for k in range(8)]
    monkeypatch.setattr(E, "evaluate", lambda prep: prep)
    monkeypatch.setattr(E, "utility", lambda rows: 1.0 - abs(V.CFG["support"] - (target_first if rows[0]["i"] % 2 == 0 else target_held)))
    res = E.tune(prepared, say=lambda *a: None, grid={"support": [0.5, 0.6, 0.7, 0.8, 0.9], "weak_ent": [0.4, 0.5]}, passes=1)
    assert res["adopted"] is adopted
    assert res["cfg"]["support"] == (0.5 if adopted else V.DEFAULTS["support"])
    assert V.CFG == res["cfg"]

def test_calibration_file_round_trip_and_safety(tmp_path):
    f = tmp_path / "calibration.json"
    cfg = dict(V.DEFAULTS, support=0.6, det_min=0.8, sem_min=0.35)
    E.write_calibration(cfg, f)
    V.load_calibration(f)
    assert V.CFG["support"] == 0.6 and V.CFG["det_min"] == 0.8 and R.SEM_MIN == 0.35
    f.write_text(json.dumps({"support": 0.55, "evil": 1}))
    V.load_calibration(f)
    assert V.CFG["support"] == 0.55 and "evil" not in V.CFG and V.CFG["contra"] == V.DEFAULTS["contra"]
    f.write_text("not json{{")
    V.load_calibration(f)
    assert V.CFG == V.DEFAULTS
    V.load_calibration(tmp_path / "missing.json")
    assert V.CFG == V.DEFAULTS

def test_detector_cutoff_applies_in_the_app(monkeypatch):
    monkeypatch.setattr(main.detector, "predict", lambda ctx, q, a: [{"start": 0, "end": 5, "confidence": 0.6, "text": "x"}, {"start": 6, "end": 12, "confidence": 0.95, "text": "y"}])
    ans = "Some words here. More words follow."
    assert len(main._evaluate("question", ans, ["context"], [], [])["spans"]) == 4       # two sentences, judged separately
    V.CFG["det_min"] = 0.8
    assert len(main._evaluate("question", ans, ["context"], [], [])["spans"]) == 2       # the 0.6 spans are dropped


# ---------- the saved copy of Wikipedia ----------
def test_wikipedia_disk_cache_round_trip(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "_DISK", None); monkeypatch.setattr(R, "_CAP", 300)
    f = tmp_path / "wiki.json"
    R.use_disk_cache(f)
    calls = []
    monkeypatch.setattr(R, "_get", lambda params: (calls.append(1), {"query": {"pages": {"1": {"title": "T", "fullurl": "u", "extract": "Some text about T."}}}})[1])
    R.wikipedia("topic"); R.save_disk_cache()
    R.clear_cache()
    monkeypatch.setattr(R, "_get", lambda params: (_ for _ in ()).throw(RuntimeError("network must not be used")))
    R.use_disk_cache(f)
    assert R.wikipedia("topic")[0]["title"] == "T" and len(calls) == 1
