"""Live check against REAL Wikipedia (needs internet; no AI models needed).
Run from the backend folder:   python tests\\live_check.py
Add your own lines to tests\\my_questions.txt in the form:  question | word that must appear in the answer
"""
import logging, pathlib, re, sys, time
logging.disable(logging.INFO)
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from app import retrieval as R, embed

R.init_nlp()
embed.load()
print('lemmatizer:', R.LEMMA is not None, '| semantic search:', embed.ready(), '|', embed.error or 'ok')
if embed.ready():
    import numpy as np
    for a, b in [('what is meant by disruption', 'Disruptive innovation is the process by which a smaller company challenges established businesses.'),
                 ('what is meant by disruption', 'The name of the app is meant to sound like what\'s up.'),
                 ('who invented the telephone', 'Alexander Graham Bell is credited with creating the first practical telephone.')]:
        print('  similarity %.2f  %s  <->  %s' % (float(embed.embed([a])[0] @ embed.embed([b])[0]), a, b[:55]))

CASES = [
    ("Who discovered penicillin?", "Fleming"), ("When did World War II end?", "1945"),
    ("What is the capital of Australia?", "Canberra"), ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("How tall is Mount Everest?", "8,8"), ("Who painted the Mona Lisa?", "Leonardo"),
    ("What is photosynthesis?", "light"), ("When was the Eiffel Tower completed?", "1889"),
    ("Who was the first person on the Moon?", "Armstrong"), ("What is the speed of light?", "299"),
    ("Who created the Python programming language?", "Guido"), ("What causes earthquakes?", "tectonic|fault|seismic"),
    ("What is the largest planet in the solar system?", "Jupiter"), ("Who developed the theory of relativity?", "Einstein"),
    ("When did India gain independence?", "1947"), ("What is DNA?", "genetic|nucleic"),
    ("Who invented the telephone?", "Bell"), ("What is the Pythagorean theorem?", "triangle"),
    ("Where is the Taj Mahal located?", "Agra"), ("What is machine learning?", "learn"),
    ("Who discovered gravity?", "Newton"), ("What is inflation in economics?", "price"),
    ("Which is the longest river in the world?", "Nile|Amazon"), ("Who is the founder of Microsoft?", "Gates"),
    ("What is the Charminar?", "Hyderabad"), ("Who was Mahatma Gandhi?", "India"),
    ("What is the boiling point of water?", "100"), ("How many bones are in the human body?", "206"),
    ("what is meant by disruption", "innovat|disrupt"), ("define inflation", "price"), ("explain blockchain", "ledger|block"),
    ("what does GDP mean?", "domestic|product"), ("tell me about the Roman Empire", "Rome|Roman"),
]
extra = pathlib.Path(__file__).with_name("my_questions.txt")
if extra.exists():
    for line in extra.read_text(encoding="utf-8").splitlines():
        if "|" in line and not line.startswith("#"):
            q, e = line.split("|", 1)
            CASES.append((q.strip(), e.strip()))

ok = bad_conf = 0
for q, exp in CASES:
    try:
        r = R.answer(q)
        text = (r["summary"] or "")
        hit = bool(re.search(exp, text, re.I))
    except Exception as e:
        print(f"ERROR  {q}  ({e})"); continue
    ok += hit
    bad_conf += (r["confident"] and not hit)
    print(("PASS   " if hit else "FAIL   ") + ("[confident] " if r["confident"] else "[low conf]  ") + "score %.2f  " % r.get("score", 0) + q)
    if not hit:
        print("         expected:", exp, "| got:", (text[:140] or "nothing"), "| searched:", r["queries"])
    time.sleep(0.3)
print(f"\n{ok}/{len(CASES)} answered correctly")
print(f"{bad_conf} were confident but wrong (the dangerous kind)")

print("\nEntity lookup check for the claim verifier:")
for q, a, want in [("Who discovered penicillin?", "Penicillin was discovered by Alexander Fleming in 1928.", "Alexander Fleming"),
                   ("Who created Python?", "Python was created by Guido van Rossum at CWI.", "Guido van Rossum")]:
    titles = [s["title"] for s in R.gather(q, a)]
    print(("PASS   " if want in titles else "FAIL   ") + want, "in", titles)
