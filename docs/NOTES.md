# Build notes

## Step 1 — Setup
Created the repo layout, pinned `requirements.txt`, `.gitignore` (keeps `.env` and model weights out of git),
`.env.example` for the HF token, and `src/config.py` which holds every setting (seed 42, model name,
hyperparameters, paths) in one place so training, evaluation and the demo all stay consistent.
Secrets are read from environment variables via `python-dotenv`, never hard-coded.

## Step 2 — Load and inspect data
`deepset/prompt-injections` (licence: see README) has 546 train and 116 test prompts with columns `text`, `label`
(1 = injection, 0 = safe). I held out 15% of train as a stratified validation set (464 train / 82 val, seed 42) so
model selection never touches the test set. Train is imbalanced (~63% safe) while test is balanced (56 safe / 60
injection), so F1 and recall matter more than accuracy. Prompts are short (median ~10 words) and include German and
some French, which justifies the multilingual model.
