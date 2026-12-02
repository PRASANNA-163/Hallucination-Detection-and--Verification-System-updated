r"""Sets the decision thresholds from REAL results on this machine, so nobody has to guess them. Needs the real models and internet.
Run from the backend folder:
        python tests\tune.py            (about 10-25 minutes the first time)
It tunes on half of the cases and keeps the new settings only if they also help on the other half. The result is saved in
app\calibration.json, which the app reads at start-up. Delete that file to go back to the defaults.
"""
import logging, pathlib, sys
logging.disable(logging.INFO)
ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import evalkit as E
from app import main, retrieval as R, verifier as V

R.use_disk_cache(ROOT / ".wikicache.json")
print("Loading the AI models...")
main._warmup()
if main.state["phase"] != "ready":
    sys.exit("Models did not load: " + str(main.state["error"]))
print("Looking up Wikipedia and running the detector (the slow part, done once)...")
prepared = E.prepare(main)
R.save_disk_cache()
if sum(1 for p in prepared if p["error"]) > len(prepared) // 2:
    sys.exit("Wikipedia could not be reached for most cases. Check the internet connection and run again.")
print("Trying settings...")
res = E.tune(prepared)
if res["adopted"]:
    E.write_calibration(res["cfg"])
    print(f"\nNew settings adopted and saved to app\\calibration.json\n  score on the tuning half: {res['tuning_cases'][0]:.3f} -> {res['tuning_cases'][1]:.3f}"
          f"\n  score on the held-back half: {res['held_back_cases'][0]:.3f} -> {res['held_back_cases'][1]:.3f}")
    print("  changed:", {k: v for k, v in res["cfg"].items() if v != V.DEFAULTS[k]} or "nothing")
else:
    print(f"\nThe default settings are already the best on your data (held-back score {res['held_back_cases'][0]:.3f}). Nothing was changed.")
print("\nNow run:  python tests\\benchmark.py   to see the full report.")
