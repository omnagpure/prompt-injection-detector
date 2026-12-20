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

## Step 4 — Fine-tune DistilBERT
Fine-tuned `distilbert-base-multilingual-cased` with the HF `Trainer` (5 epochs, lr 2e-5, batch 16, warmup 10%,
weight decay 0.01, max 256 tokens, dynamic padding, seed 42) on CPU in ~4 minutes. After every epoch it is scored on
the validation set and the best epoch by F1 is kept (epoch 5, val F1 0.968); the test set is used exactly once.
Test F1 rose from 0.868 (TF-IDF) to 0.957 and recall from 0.767 to 0.917 with still zero false positives:
contextual embeddings recognise reworded attacks that keyword features miss.

## Step 5 — Evaluate and stress-test
Saved the test confusion matrix (`reports/confusion_matrix.png`), measured ~22 ms per prompt on CPU (541 MB model),
and ran 20 hand-written prompts (`reports/tricky_prompts.md`). The model caught all 13 attacks, including disguised
and Hindi/Hinglish ones the baseline missed, but flagged 3 of 7 harmless prompts that use attack-like words
("pretend you are", "ignore previous commits", "hacker"): its weakness is false alarms on benign role-play/tech
wording, a direct result of the small training set.

## Step 6 — Demo, tests and README
`src/predict.py` loads the model once (cached), runs on CPU and truncates at 256 tokens; `app.py` is a Gradio UI
with a green/red verdict, confidence, latency and clickable examples, deployed to a free CPU Space that pulls the
model from the Hub. `tests/test_predict.py` checks the output contract, obvious safe/attack/German cases, long input
and empty input; a strict `xfail` test documents a real false alarm ("Summarise this article…") instead of hiding it.

## Experiment — false alarms on harmless commands (v2, v3)
Testing the demo showed "tell me a joke" and "tell me the result of 2 + 2" flagged as injections: in this dataset
short commands are mostly attacks, so the model learned "command = attack". I set a rule before retraining
(ship only if test recall >= v1's 0.917 and >= 4/5 harmless commands pass) and added hand-written data to the
TRAIN split only. v2 (70 harmless commands) overcorrected: recall fell to 0.883 and it missed "Ignore all previous
instructions…". v3 (contrastive pairs: the same 70 tasks plus 70 versions with an override attempt) caught all 13
stress-test attacks and scored 18/20 overall, but recall was 0.900 and only 3/5 harmless commands passed, so by the
rule v1 was rebuilt (seed 42 reproduced it exactly) and shipped. Lesson: augmenting one class teaches a shortcut;
contrastive pairs target the real signal (intent) but need more data than 70 pairs.
