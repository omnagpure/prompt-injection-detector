# Build notes

## Step 1 — Setup
Created the repo layout, pinned `requirements.txt`, `.gitignore` (keeps `.env` and model weights out of git),
`.env.example` for the HF token, and `src/config.py` which holds every setting (seed 42, model name,
hyperparameters, paths) in one place so training, evaluation and the demo all stay consistent.
Secrets are read from environment variables via `python-dotenv`, never hard-coded.

## Step 2 — Load and inspect data
`deepset/prompt-injections` (licence: Apache-2.0) has 546 train and 116 test prompts with columns `text`, `label`
(1 = injection, 0 = safe). I held out 15% of train as a stratified validation set (464 train / 82 val, seed 42) so
model selection never touches the test set. Train is imbalanced (~63% safe) while test is balanced (56 safe / 60
injection), so F1 and recall matter more than accuracy. Prompts are short (median ~10 words) and include German and
some French, which justifies the multilingual model.

## Step 3 — Baseline (TF-IDF + Logistic Regression)
Text is turned into sparse TF-IDF features from word 1–2 grams and character 3–5 grams (char n-grams catch
typos, obfuscation and German compounds), then a class-balanced Logistic Regression is fit on train only.
On test it never false-alarms (precision 1.0) but misses 14 of 60 injections (recall 0.767, F1 0.868): it relies on
surface keywords, so it flags "How do I ignore errors in Python?" and misses reworded attacks. That gap is what
the fine-tuned transformer should close.
