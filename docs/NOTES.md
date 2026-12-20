# Build notes

## Step 1 — Setup
Created the repo layout, pinned `requirements.txt`, `.gitignore` (keeps `.env` and model weights out of git),
`.env.example` for the HF token, and `src/config.py` which holds every setting (seed 42, model name,
hyperparameters, paths) in one place so training, evaluation and the demo all stay consistent.
Secrets are read from environment variables via `python-dotenv`, never hard-coded.
