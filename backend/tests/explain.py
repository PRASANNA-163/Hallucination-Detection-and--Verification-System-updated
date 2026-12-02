r"""Shows WHY a claim got its verdict, with the real models. Run from the backend folder:
        python tests\explain.py "Who created Python?" "Python was created by Guido van Rossum and first released in 1991. It was developed at Google."
Prints, for every sentence: what the detector flagged, the facts the claim was split into, the evidence sentences found
(with their similarity) and what the language model thought of each (entails / contradicts).
"""
import logging, pathlib, sys
logging.disable(logging.INFO)
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from app import main, retrieval as R, verifier as V

if len(sys.argv) < 3:
    sys.exit('usage: python tests\\explain.py "question" "answer"')
q, a = sys.argv[1], sys.argv[2]
main._warmup()
if main.state["phase"] != "ready":
    sys.exit("Models did not load: " + str(main.state["error"]))
sources = R.gather(q, a)
ctx = R.build_context(q, a, sources)
print("\nSOURCES:", [s["title"] for s in sources])
print("CONTEXT given to the detector: %d characters\n" % sum(len(c) for c in ctx))
spans = main.detector.detect(ctx, q, a)
print("DETECTOR flagged:", [(a[s["start"]:s["end"]], round(s["confidence"], 2)) for s in spans] or "nothing", "\n")
for pos, claim in V.extract_claims(a):
    claim = claim.strip()
    res = V.verify(claim, sources, a)
    print("=" * 100, "\nCLAIM:", claim, "\n  VERDICT:", res["label"], "(score %.2f)" % res["score"])
    for p in res.get("parts", []):
        print("   part:", p["label"], "|", p["text"])
    variants = [claim] + [v for v in (V.resolve_pronoun(claim, a), V.resolve_topic(claim, a)) if v != claim]
    for hyp in variants:
        print("  checked as:", hyp)
        for score, sent, src in R.relevant_sentences(hyp, sources, 10)[:4]:
            ent, con = V._nli(sent, hyp)
            print("     [sim %.2f] entails %.2f | contradicts %.2f | %s: %s" % (score, ent, con, src["title"], sent[:110]))
