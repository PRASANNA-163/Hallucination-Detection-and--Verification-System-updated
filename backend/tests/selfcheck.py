"""Full-pipeline self check with the REAL models. Run once the app has been started at least once:
        python tests\\selfcheck.py
It measures two things on real Wikipedia text:
  false alarms : correct answers (taken straight from Wikipedia) that the system wrongly reports as problems
  detection    : the same answers with one fact altered (a number or a name) that the system correctly reports
"""
import logging, pathlib, random, re, sys
logging.disable(logging.INFO)
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from app import main, retrieval as R, embed

main._warmup()
if main.state["phase"] != "ready":
    sys.exit("Models did not load: " + str(main.state["error"]))
print("semantic search:", embed.ready(), "\n")
QUESTIONS = ["Who discovered penicillin?", "When was the Eiffel Tower completed?", "What is the capital of Australia?", "Who created the Python programming language?",
             "Who is Elon Musk?", "What is photosynthesis?", "Who was Mahatma Gandhi?", "What is the Charminar?", "How tall is Mount Everest?",
             "Who painted the Mona Lisa?", "What is machine learning?", "Who invented the telephone?", "Who developed the theory of relativity?",
             "When did India gain independence?", "Who is the founder of Microsoft?"]
SWAPS = ["Napoleon Bonaparte", "Isaac Newton", "Genghis Khan"]
rnd = random.Random(11)


def alter(text):
    m = re.search(r"\b\d{2,4}\b", text)
    if m:
        n = int(m.group()); return text[:m.start()] + str(n + rnd.choice([-1, 1]) * rnd.randint(7, 40)) + text[m.end():]
    names = re.findall(r"(?<=[a-z,] )([A-Z][a-z]+ [A-Z][a-z]+)", text)
    return text.replace(names[0], rnd.choice(SWAPS), 1) if names else None


def run(q, a):
    sources = R.gather(q, a)
    return main._evaluate(q, a, R.build_context(q, a, sources), sources, [])


def why(res):
    return [f"      - [{c['label']}{', flagged' if c['flagged'] else ''}] {c['text'][:90]}" + (f"\n          evidence: {c['evidence'][:110]}" if c["evidence"] else "")
            for c in res["claims"] if c["label"] == "CONTRADICTED" or (c["flagged"] and c["label"] != "SUPPORTED")]


print("PART A: answers copied from Wikipedia (should NOT be flagged) and the same answers with one fact altered (should be flagged)")
fa = fa_n = det = det_n = 0
for q in QUESTIONS:
    r = R.answer(q)
    if not r["summary"]:
        print("skip (no answer):", q); continue
    good = r["summary"]; rg = run(q, good); p_good = rg["summary"]["problems"]; fa_n += 1; fa += p_good > 0
    bad = alter(good); p_bad = run(q, bad)["summary"]["problems"] if bad else None
    if bad:
        det_n += 1; det += p_bad > 0
    print(("OK    " if p_good == 0 else "ALARM ") + q + ("" if bad is None else f" | altered fact flagged: {p_bad > 0}"))
    if p_good:
        print("\n".join(why(rg)))
print(f"\nPART A  false alarms: {fa}/{fa_n}   altered facts detected: {det}/{det_n}")

PAIRS = [("Who discovered penicillin?", "Alexander Fleming discovered penicillin in 1928.", "Louis Pasteur discovered penicillin in 1885."),
 ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa in the early sixteenth century.", "Michelangelo painted the Mona Lisa in 1650."),
 ("What is the capital of Australia?", "Canberra is the capital of Australia.", "Sydney is the capital of Australia."),
 ("Who created the Python programming language?", "Guido van Rossum created the Python programming language.", "James Gosling created the Python programming language."),
 ("When did India become independent?", "India became independent from British rule in 1947.", "India became independent from British rule in 1962."),
 ("Who developed the theory of relativity?", "Albert Einstein developed the theory of relativity.", "Isaac Newton developed the theory of relativity."),
 ("Who founded Microsoft?", "Bill Gates and Paul Allen founded Microsoft in 1975.", "Steve Jobs and Larry Page founded Microsoft in 1985."),
 ("Where is Mount Everest?", "Mount Everest is the highest mountain above sea level and is located in the Himalayas.", "Mount Everest is located in the Andes in South America."),
 ("Where is the Taj Mahal?", "The Taj Mahal is located in Agra, India.", "The Taj Mahal is located in Delhi, Nepal."),
 ("What is photosynthesis?", "Photosynthesis is the process by which plants use sunlight, water and carbon dioxide to produce oxygen and energy.", "Photosynthesis is the process by which plants absorb oxygen and release methane."),
 ("Who invented the telephone?", "Alexander Graham Bell is credited with inventing the telephone.", "Guglielmo Marconi invented the telephone in 1950."),
 ("When was the Eiffel Tower completed?", "The Eiffel Tower was completed in 1889 in Paris.", "The Eiffel Tower was completed in 1925 in London.")]
print("\nPART B: answers written in different words (true ones should pass, false ones should be flagged)")
ok_t = ok_f = 0
for q, t, f in PAIRS:
    rt, rf = run(q, t), run(q, f)
    pt, pf = rt["summary"]["problems"] == 0, rf["summary"]["problems"] > 0
    ok_t += pt; ok_f += pf
    print(("OK   " if pt else "WRONG") + " true  : " + t[:80]); 
    if not pt:
        print("\n".join(why(rt)))
    print(("OK   " if pf else "MISSED") + " false : " + f[:80])
print(f"\nPART B  true answers accepted: {ok_t}/{len(PAIRS)}   false answers caught: {ok_f}/{len(PAIRS)}")
