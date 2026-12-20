"""Fine-tune multilingual DistilBERT for safe (0) vs injection (1) classification.

Usage:
    python -m src.train          # train, pick best epoch by validation F1, evaluate once on test
    python -m src.train --push   # push the saved best model + tokenizer to the HF Hub (needs HF_TOKEN)
"""
import argparse
import time

import numpy as np

from src import config
from src.data import load_splits, save_results
from src.evaluate import compute_metrics

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

BEST_DIR = config.OUTPUT_DIR / "best_model"


def _trainer_metrics(eval_pred):
    """Called by Trainer after each epoch on the validation set."""
    logits, labels = eval_pred
    m = compute_metrics(labels, np.argmax(logits, axis=-1))
    m.pop("confusion_matrix")  # Trainer logs only scalars
    return m


def train() -> dict:
    set_seed(config.SEED)  # seeds python, numpy and torch
    splits = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # Truncate to 256 tokens; padding is done per batch (dynamic) -> much faster on CPU for short prompts
    tokenized = splits.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=config.MAX_LENGTH),
        batched=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=2,
        id2label=config.LABELS,
        label2id={v: k for k, v in config.LABELS.items()},
    )

    args = TrainingArguments(
        output_dir=str(config.OUTPUT_DIR / "checkpoints"),
        num_train_epochs=config.EPOCHS,
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_ratio=config.WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,       # keep the epoch with the best validation F1
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),    # fp16 only on GPU (Colab); full precision on CPU
        seed=config.SEED,
        data_seed=config.SEED,
        logging_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=_trainer_metrics,
    )

    start = time.time()
    trainer.train()
    train_minutes = round((time.time() - start) / 60, 2)

    # Per-epoch validation history (for the notes / interview)
    history = [
        {k: log[k] for k in ("epoch", "eval_f1", "eval_recall", "eval_precision", "eval_loss")}
        for log in trainer.state.log_history if "eval_f1" in log
    ]
    best_epoch = max(history, key=lambda h: h["eval_f1"])["epoch"]

    # Evaluate ONCE on the untouched test set with the best model
    val_pred = trainer.predict(tokenized["validation"])
    test_pred = trainer.predict(tokenized["test"])
    results = {
        "model": config.MODEL_NAME,
        "best_epoch": best_epoch,
        "train_minutes": train_minutes,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "val_history": history,
        "validation": compute_metrics(val_pred.label_ids, val_pred.predictions.argmax(-1)),
        "test": compute_metrics(test_pred.label_ids, test_pred.predictions.argmax(-1)),
    }
    save_results("finetuned", results)

    trainer.save_model(str(BEST_DIR))
    tokenizer.save_pretrained(str(BEST_DIR))

    print("\nValidation history:")
    for h in history:
        print(f"  epoch {h['epoch']:.0f}: f1={h['eval_f1']} recall={h['eval_recall']} loss={h['eval_loss']:.4f}")
    print(f"Best epoch: {best_epoch:.0f} | train time: {train_minutes} min")
    for split in ("validation", "test"):
        m = results[split]
        print(f"[{split}] " + " ".join(f"{k}={v}" for k, v in m.items() if k != "confusion_matrix"))
        print(f"          confusion={m['confusion_matrix']}")
    print(f"Saved best model to {BEST_DIR}")
    return results


def push_to_hub() -> None:
    """Upload the saved best model + tokenizer to <HF_USERNAME>/prompt-injection-detector."""
    if not config.HF_TOKEN:
        raise SystemExit("HF_TOKEN missing: add it to .env (see .env.example)")
    tokenizer = AutoTokenizer.from_pretrained(str(BEST_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BEST_DIR))
    model.push_to_hub(config.HUB_MODEL_ID, token=config.HF_TOKEN)
    tokenizer.push_to_hub(config.HUB_MODEL_ID, token=config.HF_TOKEN)
    # Sanity check: the model loads back from the Hub
    AutoModelForSequenceClassification.from_pretrained(config.HUB_MODEL_ID, token=config.HF_TOKEN)
    print(f"Pushed and reloaded: https://huggingface.co/{config.HUB_MODEL_ID}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="push saved model to the HF Hub")
    if parser.parse_args().push:
        push_to_hub()
    else:
        train()
