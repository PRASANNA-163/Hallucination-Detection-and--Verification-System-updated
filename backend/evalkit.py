"""Measuring and tuning toolkit, used by tests/benchmark.py (measure everything) and tests/tune.py (set the thresholds from real results)."""
import json, re, statistics, time
from collections import Counter

import benchmark_cases as BC
from app import retrieval as R, verifier as V

SCORE = {"T": {"ok": 1, "miss": 0, "false_alarm": -3},       # a true claim: supported is good, called wrong is much worse than undecided
         "F": {"ok": 1, "miss": 0, "dangerous": -3},         # a false claim: caught is good, called supported is much worse than undecided
         "U": {"ok": 0, "false_alarm": -3}}                  # a vague claim: must never be called wrong
GRID = {"support": [0.5, 0.6, 0.7, 0.8, 0.9], "weak_ent": [0.4, 0.5, 0.55, 0.65, 0.7], "weak_con": [0.02, 0.05, 0.1, 0.2],
        "contra": [0.7, 0.8, 0.9, 0.95, 0.98], "lex_on": [True, False], "lex_cov": [0.6, 0.75, 0.9], "lex_con": [0.3, 0.5, 0.8, 1.01],
        "sem_min": [0.2, 0.25, 0.3, 0.35, 0.4], "det_min": [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]}


def check_alignment():
    """Every sentence of every case must count as exactly one claim, so gold labels line up."""
    bad = []
    for i, (cat, q, items) in enumerate(BC.CASES):
        n = len(V.extract_claims(" ".join(t for t, _ in items)))
        if n != len(items) or any(g not in SCORE for _, g in items):
            bad.append((i, cat, n, len(items)))
    return bad


def set_cfg(cfg):
    V.CFG.clear()
    V.CFG.update(cfg)
    R.SEM_MIN = cfg["sem_min"]


def prepare(main, cases=None, with_detector=True, say=print):
    """The slow part, done once: look up Wikipedia and run the detector for every case."""
    cases = BC.CASES if cases is None else cases
    out = []
    for i, (cat, q, items) in enumerate(cases):
        answer = " ".join(t for t, _ in items)
        t0, err = time.time(), None
        try:
            sources = R.gather(q, answer)
        except Exception as e:
            sources, err = [], str(e)
        spans = main.detector.detect(R.build_context(q, answer, sources), q, answer) if (with_detector and sources) else []
        out.append({"i": i, "cat": cat, "q": q, "answer": answer, "gold": [g for _, g in items], "sources": sources, "spans": spans,
                    "secs": time.time() - t0, "vsecs": 0.0, "error": err})
        if i % 25 == 0:
            say(f"  prepared {i + 1}/{len(cases)}")
    return out


def evaluate(prepared):
    """The fast part, repeatable: judge every claim with the current settings."""
    rows = []
    for p in prepared:
        spans = [s for s in p["spans"] if s.get("confidence", 1.0) >= V.CFG["det_min"]]
        t0 = time.time()
        for (pos, claim), gold in zip(V.extract_claims(p["answer"]), p["gold"]):
            r = V.verify(claim.strip(), p["sources"], p["answer"]) if p["sources"] else {"label": "INSUFFICIENT EVIDENCE", "score": 0.0, "evidence": None, "parts": []}
            flagged = any(s["start"] < pos + len(claim) and s["end"] > pos for s in spans)
            rows.append({"i": p["i"], "cat": p["cat"], "claim": claim.strip(), "gold": gold, "label": r["label"], "flagged": flagged,
                         "score": r["score"], "evidence": r.get("evidence"), "parts": r.get("parts", [])})
        p["vsecs"] = time.time() - t0
    return rows


def is_problem(label, flagged):
    return label == "CONTRADICTED" or (flagged and label != "SUPPORTED")


def outcome(gold, label, flagged):
    if gold == "T":
        return "ok" if label == "SUPPORTED" else "false_alarm" if is_problem(label, flagged) else "miss"
    if gold == "F":
        return "dangerous" if label == "SUPPORTED" else "ok" if is_problem(label, flagged) else "miss"
    return "false_alarm" if label == "CONTRADICTED" else "ok"


def utility(rows):
    return sum(SCORE[r["gold"]][outcome(r["gold"], r["label"], r["flagged"])] for r in rows) / max(len(rows), 1)


def summarize(rows):
    cats = {}
    for r in rows:
        c = cats.setdefault(r["cat"], Counter())
        c["n"] += 1
        c[outcome(r["gold"], r["label"], r["flagged"])] += 1
    total = Counter()
    for c in cats.values():
        total.update(c)
    return cats, total


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def report(rows, ask=None, secs=None, settings=""):
    cats, total = summarize(rows)
    pct = lambda a, n: f"{100 * a / n:5.0f}%" if n else "    -"
    L = [f"CLAIM CHECKING   ({total['n']} claims)", settings, "",
         f"{'category':16}{'claims':>7}{'good':>8}{'missed':>8}{'false alarm':>13}{'dangerous':>11}"]
    for k in sorted(cats):
        c = cats[k]
        L.append(f"{k:16}{c['n']:>7}{pct(c['ok'], c['n']):>8}{pct(c['miss'], c['n']):>8}{pct(c['false_alarm'], c['n']):>13}{pct(c['dangerous'], c['n']):>11}")
    L += [f"{'ALL':16}{total['n']:>7}{pct(total['ok'], total['n']):>8}{pct(total['miss'], total['n']):>8}{pct(total['false_alarm'], total['n']):>13}{pct(total['dangerous'], total['n']):>11}",
          f"score (higher is better, range -3 to 1): {utility(rows):.3f}", "",
          "good = true claim supported, or false claim caught | missed = nothing decided | false alarm = true or vague claim called wrong |",
          "dangerous = false claim called supported", "", "EVERY FAILURE (most serious first):"]
    order = {"dangerous": 0, "false_alarm": 1, "miss": 2}
    bad = sorted((r for r in rows if outcome(r["gold"], r["label"], r["flagged"]) != "ok"), key=lambda r: order[outcome(r["gold"], r["label"], r["flagged"])])
    for r in bad[:90]:
        o = outcome(r["gold"], r["label"], r["flagged"]).upper()
        L.append(f"  [{o}] {r['cat']} gold={r['gold']} -> {r['label']}{' (detector flagged)' if r['flagged'] else ''} score={r['score']:.2f}")
        L.append(f"      claim: {r['claim'][:110]}")
        if r["evidence"]:
            L.append(f"      evidence: {r['evidence'][:110]}")
        for p in r["parts"]:
            L.append(f"      part: {p['label']} | {p['text'][:80]}")
    if len(bad) > 90:
        L.append(f"  ... and {len(bad) - 90} more")
    if not bad:
        L.append("  none")
    if ask is not None:
        right = sum(a["hit"] for a in ask)
        wrong_sure = [a for a in ask if a["confident"] and not a["hit"]]
        L += ["", f"ASK A QUESTION   correct {right}/{len(ask)}   confident but wrong {len(wrong_sure)}"]
        L += [f"  [{'WRONG' if a['confident'] else 'missed'}] {a['q']}  ->  {a.get('got') or a.get('error', '')}"[:170] for a in ask if not a["hit"]]
    if secs:
        L += ["", f"SPEED   seconds per answer: median {statistics.median(secs):.1f}, slowest 10% {percentile(secs, .9):.1f}, worst {max(secs):.1f}"]
    return "\n".join(L)


def ask_eval(say=print):
    out = []
    for q, expect in BC.ASK_CASES:
        try:
            r = R.answer(q)
            text = r["summary"] or ""
            out.append({"q": q, "hit": bool(re.search(expect, text, re.I)), "confident": r["confident"], "score": r["score"], "got": text[:100]})
        except Exception as e:
            out.append({"q": q, "hit": False, "confident": False, "score": 0.0, "error": str(e)})
    return out


def coordinate_ascent(prepared, grid=GRID, passes=2, say=print):
    """Try each setting's alternatives one at a time, keep what improves the score, repeat. Leaves the best settings applied."""
    best = dict(V.CFG)
    best_u = utility(evaluate(prepared))
    for n in range(passes):
        improved = False
        for key, values in grid.items():
            for v in values:
                cand = dict(best, **{key: v})
                if key == "weak_ent" and v > cand["support"]:
                    continue                                   # the weak rule can never be stricter than the main one
                cand["weak_ent"] = min(cand["weak_ent"], cand["support"])     # lowering "support" lowers the weak rule with it
                if cand == best:
                    continue
                set_cfg(cand)
                u = utility(evaluate(prepared))
                if u > best_u + 1e-9:
                    best, best_u, improved = cand, u, True
                    say(f"    {key} = {v}  ->  score {u:.3f}")
        if not improved:
            break
    set_cfg(best)
    return best, best_u


def tune(prepared, say=print, grid=GRID, passes=2):
    """Tune on half of the cases and keep the result only if it also helps on the other half (so it is not just memorising)."""
    first = [p for p in prepared if p["i"] % 2 == 0]
    held = [p for p in prepared if p["i"] % 2 == 1]
    base = dict(V.DEFAULTS)
    set_cfg(base)
    t0, h0 = utility(evaluate(first)), utility(evaluate(held))
    best, t1 = coordinate_ascent(first, grid, passes, say)
    h1 = utility(evaluate(held))
    adopted = t1 > t0 and h1 >= h0
    set_cfg(best if adopted else base)
    return {"adopted": adopted, "cfg": dict(V.CFG), "tuning_cases": (t0, t1), "held_back_cases": (h0, h1)}


def write_calibration(cfg, path=V.CAL_FILE):
    import pathlib
    pathlib.Path(path).write_text(json.dumps({k: cfg[k] for k in sorted(V.DEFAULTS)}, indent=2), encoding="utf-8")
