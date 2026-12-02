---
title: Hallucination Detection and Verification System
emoji: 🛡
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Hallucination Detection and Verification System

Paste an AI answer. The system marks the parts its source does not support (LettuceDetect), looks up every name in the answer on
Wikipedia, judges each claim with an NLI model trained on FEVER, and shows a review level, a trust ring, an evidence map and sources.

## Run (Windows PowerShell)
Use Python 3.12 (or 3.11).
```powershell
cd halluc\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```
Open http://localhost:8000. Every later start needs only these three lines (from the `backend` folder):
```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --port 8000
```

## First start and every start after
The first start downloads the AI models once (about 1.7 GB) and says "Setting up for the first time". A marker file
(`backend/app/.models_ready`) then records that everything is on disk, and later starts load from disk with no downloads.

## Features
- Explore & Verify: flagged spans, claim-by-claim verdicts, trust ring, evidence map, sources, export, Save as PDF, Ctrl+Enter
- Ask a Question: Wikipedia answers by meaning (with an honest confidence flag)
- Answer Duel: compare two chatbot answers against the same evidence
- History: per account when signed in, on this computer for guests
- Accounts: login is compulsory. Email sign up and sign in, Google sign in, password reset (see SUPABASE_SETUP.md)

## Accounts and the login wall
Follow `SUPABASE_SETUP.md`. Copy `backend/.env.example` to `backend/.env`, fill in the two Supabase lines, restart.
Only the public anon key is used. The app refuses a service-role / secret key. Once the Supabase keys are present, visitors must sign in before anything works, and the server enforces it too.

## Deploy
See `DEPLOY.md` (free hosting on Hugging Face Spaces, so password-reset links open on phones).

## Tests
```powershell
cd halluc\backend
pip install -r requirements-dev.txt
python -m pytest -q tests            # offline, takes seconds, includes fuzzing and a simulated Supabase
node tests\ui_smoke.js               # optional (needs Node.js): runs the page logic with a fake browser
python tests\tune.py                # real models: measures them and sets the decision thresholds automatically (app\calibration.json)
python tests\benchmark.py           # real models: ONE full report on ~170 labelled claims and 33 questions (benchmark_report.md)
python tests\selfcheck.py            # real models: false alarms on correct answers, detection of altered facts
python tests\live_check.py           # real Wikipedia: 33 questions
python tests\explain.py "question" "answer"   # shows WHY each claim got its verdict (real models)
```

## Notes
- Put a real contact email in `WIKI_USER_AGENT` in `.env` (Wikimedia requires it). Remove personal details before publishing to GitHub.
- English text and English Wikipedia only.

## Accuracy: measure, tune, repeat
Decision thresholds (how sure the model must be to say supported or contradicted) are not guessed. `python tests\tune.py` measures the real models
on `backend/benchmark_cases.py`, tunes on half of the cases, keeps the new settings only if they also help on the other half, and saves them to
`backend/app/calibration.json`. `python tests\benchmark.py` then prints one report covering every category of claim. Add your own cases to
`benchmark_cases.py`; the offline tests check they are well formed. The Docker build runs the tuner automatically.
