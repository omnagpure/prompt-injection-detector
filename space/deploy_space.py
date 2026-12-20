"""Deploy the Gradio demo to a free CPU Hugging Face Space: python space/deploy_space.py"""
from pathlib import Path

from huggingface_hub import HfApi, create_repo

from src import config

ROOT = Path(__file__).resolve().parent.parent
SPACE_ID = f"{config.HF_USERNAME}/prompt-injection-detector"

create_repo(SPACE_ID, repo_type="space", space_sdk="gradio", token=config.HF_TOKEN, exist_ok=True)
api = HfApi(token=config.HF_TOKEN)
for local, remote in [
    ("app.py", "app.py"),
    ("src/__init__.py", "src/__init__.py"),
    ("src/predict.py", "src/predict.py"),
    ("reports/results.json", "reports/results.json"),
    ("space/requirements.txt", "requirements.txt"),
    ("space/README.md", "README.md"),
]:
    api.upload_file(path_or_fileobj=str(ROOT / local), path_in_repo=remote, repo_id=SPACE_ID, repo_type="space")
print(f"Space: https://huggingface.co/spaces/{SPACE_ID}")
