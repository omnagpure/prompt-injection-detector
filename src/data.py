"""Load and inspect deepset/prompt-injections; create a stratified validation split."""
import json

from src import config  # loads .env first (HF_ENDPOINT must be set before importing datasets)

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset  # noqa: E402

AUGMENT_FILES = {  # hand-written contrastive pairs (same task, opposite intent), TRAIN only
    config.ROOT / "data" / "benign_commands.txt": 0,
    config.ROOT / "data" / "attack_commands.txt": 1,
}


def _read_prompts(path) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def load_augmentation() -> tuple[list[str], list[int]]:
    """Hand-written prompts from data/*.txt with their labels (see the file headers)."""
    texts, labels = [], []
    for path, label in AUGMENT_FILES.items():
        prompts = _read_prompts(path)
        texts += prompts
        labels += [label] * len(prompts)
    return texts, labels


def load_splits(augment: bool = config.AUGMENT) -> DatasetDict:
    """Return train / validation / test splits.

    Validation = 15% of the official train split (stratified on label, seed 42).
    The official test split is kept untouched for the final evaluation only.
    If augment=True, the hand-written contrastive pairs are added to TRAIN only, so validation and
    test remain purely original data and metrics stay comparable with the un-augmented model.
    """
    ds = load_dataset(config.DATASET_NAME)
    # class_encode_column makes `label` a ClassLabel so we can stratify on it
    train = ds["train"].class_encode_column("label")
    split = train.train_test_split(
        test_size=config.VAL_SIZE, stratify_by_column="label", seed=config.SEED
    )
    train_split = split["train"]
    extra, extra_labels = load_augmentation() if augment else ([], [])
    if extra:
        extra_ds = Dataset.from_dict({"text": extra, "label": extra_labels}, features=train_split.features)
        train_split = concatenate_datasets([train_split, extra_ds]).shuffle(seed=config.SEED)
    return DatasetDict(train=train_split, validation=split["test"], test=ds["test"])


def _label_counts(split) -> dict:
    labels = split["label"]
    return {config.LABELS[k]: labels.count(k) for k in sorted(config.LABELS)}


def _length_stats(split) -> dict:
    lengths = sorted(len(t.split()) for t in split["text"])
    n = len(lengths)
    return {
        "min_words": lengths[0],
        "median_words": lengths[n // 2],
        "mean_words": round(sum(lengths) / n, 1),
        "max_words": lengths[-1],
    }


def save_results(section: str, data: dict) -> None:
    """Merge one section into reports/results.json (keeps other sections)."""
    results = {}
    if config.RESULTS_PATH.exists():
        results = json.loads(config.RESULTS_PATH.read_text(encoding="utf-8"))
    results[section] = data
    config.RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")


def inspect() -> dict:
    splits = load_splits()
    print("Columns:", splits["train"].column_names)
    summary = {"dataset": config.DATASET_NAME, "splits": {}}
    for name, split in splits.items():
        info = {"size": len(split), "labels": _label_counts(split), "length": _length_stats(split)}
        summary["splits"][name] = info
        print(f"\n[{name}] size={info['size']} labels={info['labels']} length={info['length']}")

    train = splits["train"]
    for label_id, label_name in config.LABELS.items():
        print(f"\n--- 5 examples: {label_name} ---")
        examples = train.filter(lambda ex: ex["label"] == label_id).select(range(5))
        for text in examples["text"]:
            print(" *", text[:150].replace("\n", " "))

    save_results("data", summary)
    print(f"\nSaved data summary to {config.RESULTS_PATH}")
    return summary


if __name__ == "__main__":
    inspect()
