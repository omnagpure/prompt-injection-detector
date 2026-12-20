"""Central config: one place for model name, seed, paths and hyperparameters."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads HF_TOKEN / HF_USERNAME from .env if present

# Reproducibility
SEED = 42

# Data
DATASET_NAME = "deepset/prompt-injections"
VAL_SIZE = 0.15          # 15% of train held out, stratified
LABELS = {0: "safe", 1: "injection"}

# Model + training (see roadmap "Fine-tuning settings")
MODEL_NAME = "distilbert-base-multilingual-cased"
MAX_LENGTH = 256
EPOCHS = 5
LEARNING_RATE = 2e-5
BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# Hugging Face Hub
HF_TOKEN = os.getenv("HF_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME", "your-hf-username")
HUB_MODEL_ID = os.getenv("HUB_MODEL_ID", f"{HF_USERNAME}/prompt-injection-detector")

# Paths
ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
RESULTS_PATH = REPORTS_DIR / "results.json"
OUTPUT_DIR = ROOT / "outputs"
REPORTS_DIR.mkdir(exist_ok=True)
