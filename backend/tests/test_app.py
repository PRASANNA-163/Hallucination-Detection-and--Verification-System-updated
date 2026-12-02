"""Offline test suite: simulated Wikipedia + simulated model scores. Run:  python -m pytest -q"""
import pytest
from fastapi.testclient import TestClient
from app import main, retrieval as R, verifier as V, features, examples

CORPUS = [
    ("Penicillin", "Penicillin is a group of antibiotics. It was discovered in 1928 by Scottish physician Alexander Fleming at St Mary's Hospital in London."),
    ("Alexander Fleming", "Alexander Fleming was a Scottish physician. While working at St Mary's Hospital in London in 1928, he showed that a mould secretes an antibacterial substance named penicillin. He shared the 1945 Nobel Prize in Physiology or Medicine with Howard Florey and Ernst Chain."),
    ("University of Oxford", "The University of Oxford is a collegiate research university in Oxford, England. It is the oldest university in the English-speaking world."),
    ("Nobel Prize", "The Nobel Prizes are awarded annually in Sweden and Norway. The 1945 prizes were presented after the war."),
    ("Python (programming language)", "Python is a high-level programming language. Guido van Rossum began working on Python in the late 1980s at CWI in the Netherlands. He first released it in 1991."),
    ("Guido van Rossum", "Guido van Rossum is a Dutch programmer. He created the Python programming language while working at CWI in the Netherlands."),
    ("Google", "Google LLC is an American technology company. It was founded in 1998 in California."),
    ("Canberra", "Canberra is the capital city of Australia. It is located in the Australian Capital Territory and was chosen as a compromise between Sydney and Melbourne."),
    ("Mount Everest", "Mount Everest is the highest mountain above sea level, in the Himalayas. Its summit is 8,849 metres above sea level. It was first climbed in 1953 by Edmund Hillary and Tenzing Norgay."),
    ("Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was completed in 1889 and is 330 metres tall."),
]
PAGES = [{"title": t, "url": "https://en.wikipedia.org/wiki/" + t.replace(" ", "_"), "publisher": "Wikipedia (Wikimedia Foundation)", "text": x, "relevance": 0} for t, x in CORPUS]


def fake_wiki(q, limit=5):
    qt = R.tok(q)
    scored = sorted(((2 * len(qt & R.tok(p["title"])) + len(qt & R.tok(p["text"])), p) for p in PAGES), key=lambda x: -x[0])
    return [dict(p) for sc, p in scored[:limit] if sc > 0]


WRONG = {"google", "sydney", "pasteur", "gosling", "oxford", "microsystems"}   # stand-in for facts the evidence refutes


def fake_nli(premise, hyp):
    t = R.tok(hyp)
    cov = len(t & R.tok(premise)) / max(len(t), 1)
    if t & WRONG and cov >= 0.3:
        return (0.02, 0.95)
    return (0.9, 0.0) if cov >= 0.7 else (0.1, 0.1)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "_warmup", lambda: None)      # the real model loader must not run during tests
    monkeypatch.setattr(R, "wikipedia", fake_wiki)
    monkeypatch.setattr(R, "fulltext", lambda title: "")
    monkeypatch.setattr(V, "_load", lambda: None)
    monkeypatch.setattr(V, "_nli", fake_nli)
    def predict(ctx, q, a):  # flag the part of the answer after a marker word, else nothing
        i = a.find("Leonardo")
        return [{"start": i, "end": len(a), "confidence": 0.98, "text": a[i:]}] if i >= 0 else []
    monkeypatch.setattr(main.detector, "predict", predict)
    main.state.update(phase="ready", detail="Ready", error=None)
    main.DB.execute("delete from h"); main.DB.commit()
    with TestClient(main.app) as c:
        main.state.update(phase="ready", detail="Ready", error=None)
        yield c

A_OK = {"question": "Who discovered penicillin and when?", "answer": "Penicillin was discovered by Alexander Fleming in 1928. He shared the 1945 Nobel Prize."}


# ---------- basics and status ----------
def test_health_and_status(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    s = client.get("/api/model/status").json()
    assert s["phase"] == "ready" and "device" in s and "nli_model" in s

def test_frontend_served(client):
    h = client.get("/").text
    assert "Hallucination Detection &amp; Verification System" in h and "Answer Duel" in h and "Benchmarks" not in h

def test_models_not_ready_blocks_analysis(client):
    main.state.update(phase="loading", detail="Loading the hallucination detector...")
    assert client.post("/api/analyze", json=A_OK).status_code == 503
    assert client.post("/api/compare", json={"question": "abc", "answer_a": "hello there", "answer_b": "hello again"}).status_code == 503

# ---------- analyze ----------
def test_analyze_with_search_finds_named_entities(client):
    r = client.post("/api/analyze", json=A_OK).json()
    titles = [s["title"] for s in r["sources"]]
    assert "Alexander Fleming" in titles and "Penicillin" in titles
    assert r["claims"] and all(c["label"] in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT EVIDENCE") for c in r["claims"])
    assert any(c["label"] == "SUPPORTED" for c in r["claims"])
    assert r["summary"]["review_level"] in ("Low", "Medium", "High")

def test_analyze_pasted_context_only_flags_span(client):
    r = client.post("/api/analyze", json={"question": "When was the Eiffel Tower completed?", "use_search": False,
        "context": "The Eiffel Tower was completed in 1889.", "answer": "It was completed in 1889. It was designed by Leonardo da Vinci."}).json()
    assert len(r["spans"]) == 1 and r["claims"] == [] and r["summary"]["review_level"] == "Medium"
    assert any("skipped" in l for l in r["limitations"])

@pytest.mark.parametrize("payload", [
    {"question": "ab", "answer": "A valid answer here"},          # question too short
    {"question": "A valid question", "answer": "abc"},            # answer too short
    {"question": "A valid question", "answer": "x" * 6001},       # answer too long
    {"question": "q" * 501, "answer": "A valid answer here"},     # question too long
    {"answer": "A valid answer here"},                            # missing question
    {},                                                           # empty body
])
def test_analyze_rejects_bad_input(client, payload):
    assert client.post("/api/analyze", json=payload).status_code == 422

def test_analyze_no_context_no_search(client):
    r = client.post("/api/analyze", json={**A_OK, "use_search": False})
    assert r.status_code == 422 and "no reference text" in r.json()["detail"]

def test_wikipedia_down_without_context_explains_why(client, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: (_ for _ in ()).throw(RuntimeError("503 Service Unavailable")))
    r = client.post("/api/analyze", json=A_OK)
    assert r.status_code == 422 and "retrieval failed" in r.json()["detail"]

def test_wikipedia_down_with_context_still_works(client, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: (_ for _ in ()).throw(RuntimeError("timeout")))
    r = client.post("/api/analyze", json={**A_OK, "context": "Alexander Fleming discovered penicillin in 1928."}).json()
    assert any("retrieval failed" in l for l in r["limitations"]) and r["claims"] == []

def test_no_wikipedia_results_for_nonsense(client):
    r = client.post("/api/analyze", json={"question": "zzzz qqqq xxxx", "answer": "Blorp frizzles the wumpus daily."})
    assert r.status_code == 422

def test_detector_failure_is_503_not_crash(client, monkeypatch):
    monkeypatch.setattr(main.detector, "predict", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    r = client.post("/api/analyze", json=A_OK)
    assert r.status_code == 503 and "Detector unavailable" in r.json()["detail"]

@pytest.mark.parametrize("answer", [
    "पेनिसिलिन की खोज अलेक्जेंडर फ्लेमिंग ने 1928 में की थी।",       # Hindi
    "పెన్సిలిన్‌ను అలెగ్జాండర్ ఫ్లెమింగ్ 1928లో కనుగొన్నారు.",          # Telugu
    "Penicillin 🧪 was found by Fleming ✔ in 1928.",                  # emoji
    "<script>alert(1)</script> Penicillin was found by Fleming.",    # markup is data, never executed server-side
    "Line one.\n\nLine two with   odd   spacing.\tTabbed.",
])
def test_unusual_text_does_not_crash(client, answer):
    r = client.post("/api/analyze", json={"question": "Who discovered penicillin?", "answer": answer})
    assert r.status_code in (200, 422)

# ---------- history ----------
def test_history_save_view_delete_clear(client):
    for _ in range(3):
        client.post("/api/analyze", json=A_OK)
    h = client.get("/api/history").json()
    assert len(h) == 3 and h[0]["question"] == A_OK["question"] and "summary" in h[0]["result"]
    assert client.delete(f"/api/history/{h[0]['id']}").json()["deleted"] == h[0]["id"]
    assert len(client.get("/api/history").json()) == 2
    assert client.delete("/api/history").json()["deleted"] == 2
    assert client.get("/api/history").json() == []
    assert client.delete("/api/history/99999").status_code == 200   # deleting a missing item is harmless

# ---------- ask a question ----------
def test_ask_confident(client):
    r = client.post("/api/ask", json={"question": "Who discovered penicillin?"}).json()
    assert r["confident"] and "Fleming" in r["summary"] and r["evidence"][0]["url"].startswith("https://")

def test_ask_when_question_prefers_a_year(client):
    r = client.post("/api/ask", json={"question": "When was the Eiffel Tower completed?"}).json()
    assert "1889" in r["summary"]

def test_ask_how_tall_prefers_a_number(client):
    assert "8,849" in client.post("/api/ask", json={"question": "How tall is Mount Everest?"}).json()["summary"]

def test_ask_irrelevant_results_are_not_called_confident(client):
    r = client.post("/api/ask", json={"question": "What is the airspeed velocity of a Fleming Everest?"}).json()
    assert r["confident"] is False or "Fleming" in (r["summary"] or "")

def test_ask_no_results_is_honest(client):
    r = client.post("/api/ask", json={"question": "zzzz qqqq xxxx"}).json()
    assert r["summary"] is None and r["confident"] is False and r["error"] is None

def test_ask_wikipedia_down_returns_error_not_500(client, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: (_ for _ in ()).throw(RuntimeError("no network")))
    r = client.post("/api/ask", json={"question": "Who discovered penicillin?"})
    assert r.status_code == 200 and "retrieval failed" in r.json()["error"] and r.json()["confident"] is False

def test_ask_validation(client):
    assert client.post("/api/ask", json={"question": "?"}).status_code == 422

# ---------- answer duel ----------
DUEL = {"question": "Who created the Python programming language?",
        "answer_a": "Python was created by Guido van Rossum and first released in 1991. He developed it at CWI in the Netherlands.",
        "answer_b": "Python was created by James Gosling at Sun Microsystems in 1995. It was designed by Leonardo da Vinci."}

def test_duel_picks_the_better_answer_with_shared_evidence(client):
    r = client.post("/api/compare", json={**DUEL, "label_a": "Chatbot A", "label_b": "Chatbot B"}).json()
    d = r["duel"]
    assert d["winner"] == "a" and "Chatbot A has fewer problems" == d["headline"]
    assert d["a"]["problems"] < d["b"]["problems"] and d["reasons"]
    assert r["a"]["sources"] == r["b"]["sources"]          # same evidence for both

def test_duel_swapped_order_swaps_winner(client):
    r = client.post("/api/compare", json={**DUEL, "answer_a": DUEL["answer_b"], "answer_b": DUEL["answer_a"]}).json()
    assert r["duel"]["winner"] == "b"

def test_duel_identical_answers_tie(client):
    r = client.post("/api/compare", json={**DUEL, "answer_b": DUEL["answer_a"]}).json()
    assert r["duel"]["winner"] == "tie" and "No clear difference" in r["duel"]["headline"]

def test_duel_blank_labels_get_defaults(client):
    r = client.post("/api/compare", json={**DUEL, "label_a": "  ", "label_b": ""}).json()
    assert r["labels"] == ["Answer A", "Answer B"]

def test_duel_validation_and_no_context(client):
    assert client.post("/api/compare", json={"question": "abc", "answer_a": "x"}).status_code == 422
    assert client.post("/api/compare", json={**DUEL, "use_search": False}).status_code == 422

# ---------- examples ----------
def test_curated_examples_vary_and_are_complete(client):
    seen, last = set(), -1
    for _ in range(25):
        e = client.get(f"/api/example?exclude={last}").json()
        assert e["index"] != last and e["question"] and e["answer"] and "note" in e
        last = e["index"]; seen.add(last)
    assert len(seen) >= 6

def test_duel_examples(client):
    e = client.get("/api/example?mode=duel").json()
    assert e["answer_a"] and e["answer_b"] and e["label_a"]

def test_live_example_follows_redirects_and_alters_a_number(client, monkeypatch):
    seen = {}
    class Resp:
        def raise_for_status(s): pass
        def json(s): return {"title": "Test Town", "extract": "Test Town is a town founded in 1850 in a valley. It has a population of 4200 people. It is known for a festival."}
    monkeypatch.setattr(examples.httpx, "get", lambda *a, **k: (seen.update(k), Resp())[1])
    e = client.get("/api/example?mode=live").json()
    assert seen["follow_redirects"] is True and e["context"] != e["answer"] and "changed" in e["note"]

def test_live_example_failure_is_502(client, monkeypatch):
    monkeypatch.setattr(examples.httpx, "get", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    assert client.get("/api/example?mode=live").status_code == 502

# ---------- retrieval units ----------
def test_entities():
    assert R.entities("Penicillin was discovered by Alexander Fleming in 1928.") == ["Penicillin", "Alexander Fleming"]
    assert R.entities("He won the Nobel Prize in 1945.") == ["Nobel Prize"]
    assert R.entities("Who discovered penicillin and when?") == []
    assert R.entities("") == [] and R.entities("1234 !!! ???") == []
    assert "University of Oxford" in R.entities("He worked at the University of Oxford.")
    assert "O'Brien" in R.entities("Then O'Brien arrived.")

def test_question_queries_strip_question_words():
    qs = R.question_queries("Who discovered penicillin and when?")
    assert qs[0] == "discovered penicillin" and qs[-1] == "Who discovered penicillin and when?"
    assert R.question_queries("What is the capital of Australia?")[0] == "Australia" and "capital Australia" in R.question_queries("What is the capital of Australia?")

def test_tok_drops_stopwords_and_keeps_numbers():
    assert R.tok("Who was the first person on the Moon in 1969?") == {"first", "person", "moon", "1969"}

def test_top_sentences_prefers_rare_name_words():
    src = [PAGES[1], PAGES[2]]
    best = R.top_sentences("Alexander Fleming Nobel Prize 1945", src, 1)[0][1]
    assert "Nobel Prize" in best

def test_refuting_sentence_is_reachable_for_oxford_claim():
    claim = V.resolve_pronoun("He was working at the University of Oxford when he noticed the mold.", "Penicillin was discovered by Alexander Fleming in 1928. He was working at the University of Oxford.")
    q = R.tok(claim)
    cands = [c for c in R.top_sentences(claim, [PAGES[1], PAGES[2], PAGES[3]], 10) if c[0] >= 2 or (c[0] >= 1 and R.tok(c[2]["title"]) & q)]
    assert any("St Mary" in c[1] for c in cands[:4])

# ---------- verifier units ----------
def test_resolve_pronoun():
    a = "Penicillin was discovered by Alexander Fleming in 1928. He won a prize."
    assert V.resolve_pronoun("He won a prize.", a) == "Alexander Fleming won a prize."
    assert V.resolve_pronoun("His work mattered a lot.", a).startswith("Alexander Fleming's")
    assert V.resolve_pronoun("He won a prize.", "no names at all here") == "He won a prize."
    assert V.resolve_pronoun("The tower is tall and old.", a) == "The tower is tall and old."

def test_extract_claims_ignores_fragments():
    cl = V.extract_claims("Yes. Penicillin was discovered by Fleming in 1928. OK! He won a Nobel Prize in 1945.")
    assert [c[1].strip() for c in cl] == ["Penicillin was discovered by Fleming in 1928.", "He won a Nobel Prize in 1945."]
    assert V.extract_claims("") == []

def test_verify_decision_rules(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None)
    a = "Guido van Rossum began working on Python in the late 1980s as a successor to ABC."; b = "Guido van Rossum first released Python in 1991 as version 0.9.0."
    src = {"title": "Python (programming language)", "url": "u", "publisher": "P", "text": a + " " + b}
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.9, 0.0) if (a in p and b in p) else (0.1, 0.3))
    assert V.verify("Python was created by Guido van Rossum and first released in 1991.", [src])["label"] == "SUPPORTED"
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.0, 0.97))
    assert V.verify("Python was developed by Guido van Rossum at Google.", [src])["label"] == "CONTRADICTED"
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.0, 0.6))
    assert V.verify("Python was developed by Guido van Rossum at Google.", [src])["label"] == "INSUFFICIENT EVIDENCE"
    other = {"title": "Other", "url": "u", "publisher": "P", "text": "Many modifications developed by universities were openly shared."}
    monkeypatch.setattr(V, "_nli", lambda p, h: (_ for _ in ()).throw(AssertionError("NLI must not run on irrelevant text")))
    assert V.verify("It was developed at Google in California.", [other])["label"] == "INSUFFICIENT EVIDENCE"
    assert V.verify("Some claim with words.", [])["label"] == "INSUFFICIENT EVIDENCE"

# ---------- features ----------
def test_features():
    f = features.extract("abcdefghij", "one two three", [])
    assert f["lettuce_trust"] == 1.0 and f["n_spans"] == 0 and f["frac_flagged"] == 0
    f = features.extract("abcdefghij", "ctx", [{"start": 0, "end": 4, "confidence": .8}, {"start": 2, "end": 6, "confidence": .6}])
    assert f["n_spans"] == 2 and abs(f["lettuce_trust"] - 0.3) < 1e-9 and f["frac_flagged"] == 0.6 and f["max_span_frac"] == 0.4
    assert features.extract("", "", [])["frac_flagged"] == 0


# ---------- regression: "what is meant by disruption" returned a WhatsApp sentence ----------
def test_stemming_matches_word_forms():
    assert R.tok("disruption") == R.tok("disruptive") == R.tok("disrupted") == R.tok("disrupt")
    assert R.tok("created") == R.tok("create") and R.tok("prizes") == R.tok("prize") and R.tok("1945") == {"1945"}

def test_question_phrasing_words_are_not_topics():
    assert R.tok("what is meant by disruption") == {"disrupt"}
    assert R.question_queries("what is meant by disruption")[0] == "disruption"

def test_meant_by_disruption_regression(client, monkeypatch):
    pages = PAGES + [
        {"title": "WhatsApp", "url": "https://en.wikipedia.org/wiki/WhatsApp", "publisher": "W", "relevance": 0,
         "text": "WhatsApp is a messaging app. The name of the app is meant to sound like what's up."},
        {"title": "Disruptive innovation", "url": "https://en.wikipedia.org/wiki/Disruptive_innovation", "publisher": "W", "relevance": 0,
         "text": "In business theory, disruptive innovation is the process by which a smaller company challenges established businesses. It was defined by Clayton Christensen."}]
    def wiki(q, limit=5):
        qt = R.tok(q)
        sc = sorted(((2 * len(qt & R.tok(p["title"])) + len(qt & R.tok(p["text"])), p) for p in pages), key=lambda x: -x[0])
        return [dict(p) for s, p in sc[:limit] if s > 0]
    monkeypatch.setattr(R, "wikipedia", wiki)
    r = client.post("/api/ask", json={"question": "what is meant by disruption"}).json()
    assert r["confident"] and "disruptive innovation" in r["summary"].lower() and "what's up" not in r["summary"]

def test_one_shared_word_from_an_unrelated_article_is_not_confident(client, monkeypatch):
    page = {"title": "WhatsApp", "url": "u", "publisher": "W", "relevance": 0, "text": "The name of the app is meant to sound like what's up."}
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(page)])
    r = client.post("/api/ask", json={"question": "which ancient empire built the first app"}).json()
    assert r["confident"] is False

def test_definition_question_returns_the_lead_sentence(client, monkeypatch):
    page = {"title": "Machine learning", "url": "u", "publisher": "W", "relevance": 0,
            "text": "Machine learning is a field of study in artificial intelligence concerned with algorithms that learn from data. It is widely used in many applications. Some history of the field follows."}
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(page)])
    r = client.post("/api/ask", json={"question": "What is machine learning?"}).json()
    assert r["confident"] and r["summary"].startswith("Machine learning is a field of study")


# ---------- meaning-based (semantic) ranking, simulated with a synonym-aware fake embedder ----------
import re as _re, zlib as _zlib, numpy as _np
from app import embed as E
SYN = {"invented": "create", "created": "create", "built": "create", "founded": "create", "telephone": "phone", "credited": "create"}


def fake_embed(texts):
    out = []
    for t in texts:
        v = _np.zeros(512)
        for w in _re.findall(r"[a-z0-9]+", t.lower()):
            if w not in R.STOP:
                v[_zlib.crc32(SYN.get(w, w).encode()) % 512] += 1
        n = _np.linalg.norm(v)
        out.append(v / n if n else v)
    return _np.vstack(out)

PHONE = {"title": "Telephone", "url": "https://en.wikipedia.org/wiki/Telephone", "publisher": "W", "relevance": 0,
         "text": "The telephone was invented by Alexander Graham Bell. It transmits speech electrically."}
APP = {"title": "WhatsApp", "url": "https://en.wikipedia.org/wiki/WhatsApp", "publisher": "W", "relevance": 0,
       "text": "The name of the app is meant to sound like what's up."}


@pytest.fixture
def semantic(monkeypatch):
    monkeypatch.setattr(E, "ready", lambda: True)
    monkeypatch.setattr(E, "embed", fake_embed)

def test_semantic_finds_answer_with_no_shared_words(client, semantic, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(PHONE), dict(APP)])
    r = client.post("/api/ask", json={"question": "Who created the phone?"}).json()
    assert r["semantic"] and r["confident"] and "Bell" in r["summary"] and "what's up" not in r["summary"]

def test_semantic_rejects_unrelated_text(client, semantic, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(APP)])
    r = client.post("/api/ask", json={"question": "Who created the phone?"}).json()
    assert r["confident"] is False

def test_claim_evidence_found_by_meaning(semantic):
    cands = R.relevant_sentences("Alexander Graham Bell built the phone.", [PHONE, APP], 10)
    assert cands and "invented by Alexander Graham Bell" in cands[0][1]
    assert not any("what's up" in c[1] for c in cands)

def test_embedder_failure_falls_back_to_keywords(client, monkeypatch):
    monkeypatch.setattr(E, "ready", lambda: True)
    monkeypatch.setattr(E, "embed", lambda t: (_ for _ in ()).throw(RuntimeError("out of memory")))
    r = client.post("/api/ask", json={"question": "Who discovered penicillin?"}).json()
    assert r["semantic"] is False and "Fleming" in r["summary"]

def test_embedding_cache_encodes_each_text_once(monkeypatch):
    calls = []
    monkeypatch.setattr(E, "_cache", {})
    monkeypatch.setattr(E, "_encode", lambda texts: (calls.append(list(texts)), fake_embed(texts))[1])
    E.embed(["alpha one", "beta two", "alpha one"]); E.embed(["alpha one", "gamma"])
    assert calls == [["alpha one", "beta two"], ["gamma"]]

def test_lemmatization_and_stemming():
    assert R.tok("running") == R.tok("run") and R.tok("studies") == R.tok("study")
    if R.LEMMA is None:
        R.init_nlp()
    if R.LEMMA is not None:
        assert R.tok("won") == R.tok("win") and R.tok("wrote") == R.tok("written") == R.tok("write")


# ================= regressions from real use =================
DEEP_TEXT = ("Elon Musk is a businessman and entrepreneur. He is known for his leadership of Tesla and SpaceX. "
             + " ".join(f"Filler sentence number {i} about unrelated history of the region." for i in range(120))
             + " In 2002 he founded SpaceX to reduce the cost of space transportation. He was born in Pretoria, South Africa.")
MUSK = {"title": "Elon Musk", "url": "https://en.wikipedia.org/wiki/Elon_Musk", "publisher": "W", "relevance": 0, "text": DEEP_TEXT[:2000]}


def test_detector_context_contains_facts_from_deep_in_the_article(client, monkeypatch):
    """Bug: Ask read deep text, but the detector only saw the intro, so a correct sentence was flagged 'unsupported'."""
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(MUSK)])
    monkeypatch.setattr(R, "fulltext", lambda title: DEEP_TEXT)
    seen = {}
    monkeypatch.setattr(main.detector, "predict", lambda ctx, q, a: (seen.update(ctx=" ".join(ctx)), [])[1])
    sentence = "In 2002 he founded SpaceX to reduce the cost of space transportation."
    assert sentence not in MUSK["text"]                     # it is beyond the 2000-character introduction
    r = client.post("/api/analyze", json={"question": "Who is Elon Musk?", "answer": sentence})
    assert r.status_code == 200 and sentence in seen["ctx"] and len(seen["ctx"]) <= 6500

def test_ask_answer_round_trips_through_verification(client, monkeypatch):
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(MUSK)])
    monkeypatch.setattr(R, "fulltext", lambda title: DEEP_TEXT)
    ans = client.post("/api/ask", json={"question": "when did elon musk found spacex"}).json()["summary"]
    seen = {}
    monkeypatch.setattr(main.detector, "predict", lambda ctx, q, a: (seen.update(ctx=" ".join(ctx)), [])[1])
    assert client.post("/api/analyze", json={"question": "when did elon musk found spacex", "answer": ans}).status_code == 200
    assert all(s in seen["ctx"] for s in R.sentences(ans))   # every sentence Ask produced is available to the detector

def test_typo_question_uses_wikipedia_suggestion(client, monkeypatch):
    page = {"title": "Elon Musk", "url": "u", "publisher": "W", "relevance": 0, "text": "Elon Musk is a businessman and entrepreneur known for Tesla and SpaceX."}
    monkeypatch.setattr(R, "wikipedia", lambda q, limit=5: [dict(page)] if "elon musk" in q.lower() else [])
    monkeypatch.setattr(R, "_suggest", lambda q: "elon musk")
    r = client.post("/api/ask", json={"question": "who is elonmusk"}).json()
    assert r["summary"] and "Elon Musk" in r["summary"] and r["confident"]

def test_title_forms_match_glued_names():
    assert R.norm("elonmusk") in R.title_forms("Elon Musk")

def test_sentence_splitter_respects_abbreviations_and_initials():
    t = "Dr. Smith moved to the U.S. in 1990. J. K. Rowling wrote the books. Mr. Jones paid 3.5 million dollars. It ended!"
    assert [t[a:b] for a, b in R.sentence_spans(t)] == ["Dr. Smith moved to the U.S. in 1990.", "J. K. Rowling wrote the books.",
                                                       "Mr. Jones paid 3.5 million dollars.", "It ended!"]
    assert R.sentence_spans("") == [] and R.sentence_spans("no punctuation at all") == [(0, 21)]

def test_build_context_budget_and_fallbacks():
    assert R.build_context("q", "a", [], "") == []
    assert R.build_context("q", "a", [], "my text") == ["my text"]
    big = {"title": "T", "url": "u", "publisher": "W", "text": "word " * 400, "full": " ".join(f"Sentence number {i} says something about topic." for i in range(900))}
    ctx = R.build_context("topic", " ".join(f"Sentence number {i} says something." for i in range(30)), [big], "m" * 20000)
    assert sum(len(c) for c in ctx) <= 6100

def test_non_english_text_gets_a_clear_note(client):
    r = client.post("/api/analyze", json={"question": "పెన్సిలిన్ ఎవరు కనుగొన్నారు", "use_search": False, "context": "x y z context text",
                                           "answer": "పెన్సిలిన్‌ను అలెగ్జాండర్ ఫ్లెమింగ్ కనుగొన్నారు."}).json()
    assert any("English" in l for l in r["limitations"])
    a = client.post("/api/ask", json={"question": "పెన్సిలిన్ ఎవరు కనుగొన్నారు"}).json()
    assert "English" in a["error"] and a["summary"] is None


# ================= friendly errors =================
@pytest.mark.parametrize("path,payload,expect", [
    ("/api/analyze", {}, ["question is required", "AI answer is required"]),
    ("/api/analyze", {"question": "   ", "answer": "valid answer text"}, ["question is too short", "at least 3"]),
    ("/api/analyze", {"question": "valid question", "answer": ""}, ["AI answer is too short"]),
    ("/api/analyze", {"question": "valid question", "answer": "x" * 6001}, ["too long", "6000"]),
    ("/api/compare", {"question": "valid question", "answer_a": "first answer here"}, ["second answer is required"]),
    ("/api/ask", {"question": ""}, ["question is too short"]),
])
def test_empty_or_bad_input_explains_the_problem(client, path, payload, expect):
    r = client.post(path, json=payload)
    assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    assert all(e in r.json()["detail"] for e in expect), r.json()["detail"]

def test_unexpected_server_error_is_a_clean_json_message(monkeypatch):
    monkeypatch.setattr(main, "_warmup", lambda: None)
    monkeypatch.setattr(main.features, "extract", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    monkeypatch.setattr(main.detector, "predict", lambda *a: [])
    main.state.update(phase="ready", detail="Ready", error=None)
    with TestClient(main.app, raise_server_exceptions=False) as c:
        main.state.update(phase="ready")
        r = c.post("/api/analyze", json={"question": "valid question", "answer": "valid answer text", "use_search": False, "context": "some context here"})
    assert r.status_code == 500 and r.json() == {"detail": "Something went wrong on the server. Please try again."}


# ================= start-up: download once, then never again =================
def test_warmup_writes_marker_only_after_full_success(monkeypatch, tmp_path):
    real = main.__dict__["_warmup"]
    monkeypatch.setattr(main, "MARK", tmp_path / ".models_ready")
    for obj, name in ((main.detector, "load"), (main.verifier, "_load"), (main.retrieval, "init_nlp"), (main.embed, "load")):
        monkeypatch.setattr(obj, name, lambda *a: None)
    monkeypatch.setattr(main.embed, "ready", lambda: True)
    real()
    assert main.state["phase"] == "ready" and main.MARK.read_text() == main.SIG and main.state["first_run"] is False

def test_missing_files_in_offline_mode_ask_for_restart_and_clear_marker(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MARK", tmp_path / ".models_ready"); main.MARK.write_text(main.SIG)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(main.detector, "load", lambda: (_ for _ in ()).throw(OSError("not in cache")))
    main._warmup()
    assert main.state["phase"] == "error" and main.state["restart"] is True and not main.MARK.exists()
    main.state.update(phase="ready", error=None, restart=False)


# ================= fuzz: nothing may crash, whatever is sent =================
def test_fuzz_endpoints_never_crash(monkeypatch):
    import random, string
    monkeypatch.setattr(main, "_warmup", lambda: None)
    monkeypatch.setattr(R, "wikipedia", fake_wiki); monkeypatch.setattr(R, "fulltext", lambda t: "")
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", fake_nli)
    monkeypatch.setattr(main.detector, "predict", lambda ctx, q, a: [])
    rnd = random.Random(7)
    alphabet = string.printable + "éüñ日本語😀🧪పెన్సిల్హిందी\u200b\u0000<>{}[]\\\"'%$"
    def text(n): return "".join(rnd.choice(alphabet) for _ in range(n))
    with TestClient(main.app, raise_server_exceptions=False) as c:
        main.state.update(phase="ready", detail="Ready", error=None)
        for i in range(150):
            q, a, b = text(rnd.randint(0, 90)), text(rnd.randint(0, 400)), text(rnd.randint(0, 400))
            for path, body in (("/api/analyze", {"question": q, "answer": a, "context": text(rnd.randint(0, 50)), "use_search": rnd.random() < .5}),
                               ("/api/compare", {"question": q, "answer_a": a, "answer_b": b, "use_search": rnd.random() < .5, "context": text(20)}),
                               ("/api/ask", {"question": q}), ("/api/retrieve/wikipedia", {"question": q})):
                r = c.post(path, json=body)
                assert r.status_code in (200, 422, 503), (path, r.status_code, body)
                if r.status_code != 200:
                    assert isinstance(r.json()["detail"], str)
        assert c.post("/api/analyze", content="not json at all", headers={"content-type": "application/json"}).status_code == 422
        assert c.post("/api/analyze", json=["a list"]).status_code == 422


# ================= from the real-model self-check: false alarms on correct answers =================
def test_text_copied_from_a_source_is_supported_without_any_model(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: (_ for _ in ()).throw(AssertionError("models must not load")))
    monkeypatch.setattr(V, "_nli", lambda *a: (_ for _ in ()).throw(AssertionError("NLI must not run")))
    src = {"title": "Elon Musk", "url": "u", "publisher": "W", "relevance": 0,
           "text": "Elon Reeve Musk ( EE-lon; born June 28, 1971) is a businessman known for his leadership of Tesla and SpaceX. He founded SpaceX in 2002."}
    r = V.verify("Elon Reeve Musk (EE-lon; born June 28, 1971) is a businessman known for his leadership of Tesla and SpaceX.", [src])
    assert r["label"] == "SUPPORTED" and r["score"] == 1.0 and "businessman" in r["evidence"]
    assert V.verify("ELON REEVE MUSK ( ee-lon born june 28 1971 ) is a businessman known for his leadership of Tesla and SpaceX!", [src])["label"] == "SUPPORTED"

def test_one_altered_number_is_not_verbatim(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None)
    src = {"title": "T", "url": "u", "publisher": "W", "text": "The Eiffel Tower was completed in 1889 and is a famous landmark in Paris."}
    assert V._verbatim("The Eiffel Tower was completed in 1889 and is a famous landmark in Paris.", [src]) is not None
    assert V._verbatim("The Eiffel Tower was completed in 1925 and is a famous landmark in Paris.", [src]) is None

def test_wrong_pronoun_guess_cannot_cause_a_false_alarm(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None)
    src = {"title": "Gustave Eiffel", "url": "u", "publisher": "W", "text": "He designed the structure and supervised its construction in Paris."}
    # the resolved version ("The Eiffel Tower designed ...") is judged contradicted, the original wording is supported
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.02, 0.97) if h.startswith("The Eiffel") else (0.9, 0.0))
    ans = "The Eiffel Tower is in Paris. He designed the structure and supervised its building in Paris."
    assert V.verify("He designed the structure and supervised its building in Paris.", [src], ans)["label"] == "SUPPORTED"
    monkeypatch.setattr(V, "_nli", lambda p, h: (0.02, 0.97))        # contradicted either way: still a real contradiction
    assert V.verify("He designed the structure and supervised its building in Paris.", [src], ans)["label"] == "CONTRADICTED"

def test_entities_skip_months_nationalities_and_sentence_openers():
    t = "Alexander Fleming was a Scottish physician. As a student he studied in London in June. Notable work followed. Founded in 1998, Google is American. EE-lon Musk."
    ents = R.entities(t)
    assert "Alexander Fleming" in ents and "London" in ents and "Google" in ents
    assert not set(ents) & {"Scottish", "June", "As", "Notable", "Founded", "American", "EE-lon"}
    assert "Earth" in R.entities("Earth's mass is large.") or R.entities("Earth's mass is large.") == []

def test_wikipedia_calls_are_cached(monkeypatch):
    calls = []
    def fake_get(params):
        calls.append(params.get("gsrsearch") or params.get("titles"))
        return {"query": {"pages": {"1": {"title": "T", "fullurl": "u", "extract": "Some text about T."}}}}
    monkeypatch.setattr(R, "_get", fake_get)
    a = R.wikipedia("topic"); a[0]["text"] = "mutated"; b = R.wikipedia("topic"); R.fulltext("T"); R.fulltext("T")
    assert calls == ["topic", "T"] and b[0]["text"] == "Some text about T."      # one call each; callers cannot corrupt the cache


# ================= "Python created by Guido van Rossum ... It was developed at Google": the real failure =================
PY_SRC = {"title": "Python (programming language)", "url": "https://en.wikipedia.org/wiki/Python", "publisher": "W", "relevance": 0,
          "text": "Python is a high-level, general-purpose programming language. Guido van Rossum began working on Python in the late 1980s as a successor to the ABC programming language. He first released it in 1991 as Python 0.9.0.",
          "full": "Python is a high-level, general-purpose programming language. Guido van Rossum began working on Python in the late 1980s as a successor to the ABC programming language. He first released it in 1991 as Python 0.9.0. History. Python was conceived in the late 1980s by Guido van Rossum at Centrum Wiskunde & Informatica (CWI) in the Netherlands."}


def cautious_nli(premise, hyp):
    """Behaves like a strict real model: entails only when every word of the claim is in the premise; contradicts a wrong place."""
    t, p = R.tok(hyp), R.tok(premise)
    if "google" in hyp.lower() and "cwi" in premise.lower():
        return (0.02, 0.95)
    return (0.9, 0.02) if t <= p else (0.12, 0.08)


def test_python_example_reported_by_the_user(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", cautious_nli)
    ans = "Python was created by Guido van Rossum and first released in 1991. It was developed at Google in California."
    c1, c2 = [c for _, c in V.extract_claims(ans)]
    r1, r2 = V.verify(c1.strip(), [PY_SRC], ans), V.verify(c2.strip(), [PY_SRC], ans)
    assert r1["label"] == "SUPPORTED" and r2["label"] == "CONTRADICTED"
    assert "CWI" in r2["evidence"] or "Netherlands" in r2["evidence"]

def test_compound_claim_shows_which_part_lacks_evidence(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", lambda p, h: (0.1, 0.05))
    src = {"title": "Python", "url": "u", "publisher": "W", "text": "He first released it in 1991 as Python 0.9.0. Python is popular."}
    r = V.verify("Python was created by Guido van Rossum and first released in 1991.", [src], "Python was created by Guido van Rossum and first released in 1991.")
    assert r["label"] == "INSUFFICIENT EVIDENCE"
    assert [p["label"] for p in r["parts"]] == ["INSUFFICIENT EVIDENCE", "SUPPORTED"]

@pytest.mark.parametrize("claim,expected", [
    ("Python was created by Guido van Rossum and first released in 1991.", ["Python was created by Guido van Rossum.", "Python was first released in 1991."]),
    ("Fleming discovered penicillin in 1928 and won the Nobel Prize in 1945.", ["Fleming discovered penicillin in 1928.", "Fleming won the Nobel Prize in 1945."]),
    ("Canberra is the capital of Australia and is located in the ACT.", ["Canberra is the capital of Australia.", "Canberra is located in the ACT."]),
    ("Bill Gates and Paul Allen founded Microsoft in 1975.", None),
    ("Salt and pepper are common spices around the world.", None),
    ("The tower is tall and it is very old.", None),
    ("No conjunction in this sentence at all.", None),
])
def test_split_claim(claim, expected):
    parts = V.split_claim(claim)
    if expected is None:
        assert parts == []
    else:
        assert [p[0] for p in parts] == expected

def test_split_claim_offers_both_wordings_when_grammar_is_ambiguous():
    parts = V.split_claim("He was born in 1950 and died in 2000.")
    assert "He died in 2000." in parts[1]

def test_it_is_resolved_to_the_topic_of_the_answer():
    a = "Python was created by Guido van Rossum. It was developed at Google."
    assert V.resolve_topic("It was developed at Google.", a) == "Python was developed at Google."
    assert V.resolve_topic("Its syntax is simple.", a) == "Python's syntax is simple."
    assert V.resolve_topic("It was developed at Google.", "no names at all") == "It was developed at Google."

def test_pronoun_led_evidence_is_read_together_with_the_sentence_before_it(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", cautious_nli)
    src = {"title": "Alexander Fleming", "url": "u", "publisher": "W", "text": "Alexander Fleming was a Scottish physician. He won the prize in 1945 for his work."}
    assert V.verify("Alexander Fleming won the prize in 1945 for his work.", [src], "")["label"] == "SUPPORTED"

@pytest.mark.parametrize("claim,text,ok", [
    ("Python was first released in 1991.", "He first released it in 1991 as Python 0.9.0.", True),
    ("Python was first released in 1925.", "He first released it in 1991 as Python 0.9.0.", False),          # wrong number
    ("Python was first released in 1991 by Pasteur.", "He first released it in 1991 as Python 0.9.0.", False),  # wrong name
    ("Python was not first released in 1991.", "He first released it in 1991 as Python 0.9.0.", False),         # negation mismatch
    ("Mount Everest is 8,849 metres above sea level.", "Its summit on Mount Everest is 8849 metres above sea level.", True),   # 8,849 = 8849
    ("Mount Everest is 8,849 metres tall.", "Its summit is 8849 metres above sea level on Mount Everest.", False),     # different words: stay cautious
    ("A tall tower exists somewhere nearby.", "A tall tower exists somewhere nearby.", False),                    # nothing to anchor on
])
def test_term_match_fallback_rules(claim, text, ok):
    assert V._lexical_support(claim, text) is ok

def test_a_cautious_model_cannot_veto_a_claim_whose_every_name_and_number_matches(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", lambda p, h: (0.2, 0.1))
    src = {"title": "Eiffel Tower", "url": "u", "publisher": "W", "text": "The Eiffel Tower was completed in 1889 for the World's Fair in Paris."}
    assert V.verify("The Eiffel Tower was finished in 1889 in Paris.", [src], "")["label"] == "SUPPORTED"
    assert V.verify("The Eiffel Tower was finished in 1925 in Paris.", [src], "")["label"] == "INSUFFICIENT EVIDENCE"

def test_clear_contradiction_of_the_whole_claim_is_kept(monkeypatch):
    monkeypatch.setattr(V, "_load", lambda: None); monkeypatch.setattr(V, "_nli", lambda p, h: (0.01, 0.97))
    r = V.verify("Python was created by James Gosling and first released in 1995.", [PY_SRC], "")
    assert r["label"] == "CONTRADICTED"

# ---------- detector judges each sentence on its own ----------
def test_detector_runs_per_sentence_and_puts_spans_back_in_place():
    from app.detector import Detector
    d = Detector(); seen = []
    d.predict = lambda ctx, q, a: (seen.append(a), [{"start": 0, "end": len(a), "confidence": .9, "text": a}] if "false" in a else [])[1]
    ans = "First is true. Second is false. Third is true too."
    spans = d.detect(["ctx"], "q", ans)
    assert seen == ["First is true.", "Second is false.", "Third is true too."]
    assert len(spans) == 1 and ans[spans[0]["start"]:spans[0]["end"]] == "Second is false."

def test_detector_never_makes_more_than_eight_calls():
    from app.detector import Detector
    d = Detector(); n = []
    d.predict = lambda ctx, q, a: (n.append(1), [])[1]
    d.detect(["c"], "q", " ".join(f"Sentence number {i} is here." for i in range(30)))
    assert len(n) <= 8
    assert Detector().detect.__doc__ and True
    n.clear(); d.detect(["c"], "q", "one single sentence without a full stop"); assert len(n) == 1
