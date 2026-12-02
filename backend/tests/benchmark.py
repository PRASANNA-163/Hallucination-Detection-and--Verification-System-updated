r"""Measures the real system on ~170 labelled claims plus 33 questions, in one go. Needs the real models and internet.
Run from the backend folder:
        python tests\benchmark.py            (first run: ~10-20 minutes; reruns use a saved copy of Wikipedia and are much faster)
        python tests\benchmark.py --quick    (about a tenth of the cases)
It writes benchmark_report.md. To copy the whole report to the clipboard:   Get-Content benchmark_report.md | Set-Clipboard
"""
import argparse, logging, pathlib, sys
logging.disable(logging.INFO)
ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import benchmark_cases as BC, evalkit as E
from app import embed, main, retrieval as R, verifier as V

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--no-ask", action="store_true")
args = ap.parse_args()
R.use_disk_cache(ROOT / ".wikicache.json")
print("Loading the AI models...")
main._warmup()
if main.state["phase"] != "ready":
    sys.exit("Models did not load: " + str(main.state["error"]))
settings = f"NLI model: {V.NLI}\nsemantic search: {embed.ready()} | lemmatizer: {R.LEMMA is not None} | settings: {'calibration.json' if V.CAL_FILE.exists() else 'defaults'} {V.CFG}"
cases = BC.CASES[::8] if args.quick else BC.CASES
print(f"Looking up Wikipedia and running the detector for {len(cases)} cases...")
prepared = E.prepare(main, cases)
rows = E.evaluate(prepared)
ask = None
if not args.no_ask:
    print("Checking Ask a Question...")
    ask = E.ask_eval()
R.save_disk_cache()
text = E.report(rows, ask, [p["secs"] + p["vsecs"] for p in prepared], settings)
(ROOT / "benchmark_report.md").write_text(text, encoding="utf-8")
print("\n" + text + "\n\nSaved to benchmark_report.md")
