import os, re, httpx

API = "https://en.wikipedia.org/w/api.php"
HDR = {"User-Agent": os.getenv(
    "WIKI_USER_AGENT",
    "VerityHallucinationChecker/1.0 (student project; contact: yourgmail@gmail.com) httpx/0.28")}
tok = lambda t: set(re.findall(r"[a-z0-9]{3,}", t.lower()))


def wikipedia(query, limit=5):
    p = {"action": "query", "format": "json", "generator": "search", "gsrsearch": query,
         "gsrlimit": limit, "prop": "extracts|info", "exintro": 1, "explaintext": 1,
         "exlimit": "max", "inprop": "url"}
    r = httpx.get(API, params=p, headers=HDR, timeout=10)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {}).values()
    q = tok(query)
    out = []
    for pg in pages:
        text = pg.get("extract", "")
        if not text:
            continue
        score = len(q & tok(pg["title"] + " " + text)) / max(len(q), 1)
        out.append({"title": pg["title"], "url": pg["fullurl"],
                    "publisher": "Wikipedia (Wikimedia Foundation)",
                    "text": text[:2000], "relevance": round(score, 3)})
    return sorted(out, key=lambda x: -x["relevance"])


def sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if len(s.strip()) > 20]


def top_sentences(query, sources, k=3):
    q = tok(query)
    ranked = []
    for s in sources:
        for sent in sentences(s["text"]):
            ranked.append((len(q & tok(sent)), sent, s))
    ranked.sort(key=lambda x: -x[0])
    return ranked[:k]