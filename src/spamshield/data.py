"""Dataset download, parsing, de-duplication, splitting and leakage checks."""

from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from spamshield import config


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(dest_dir: Path) -> Path:  # pragma: no cover - needs network
    """Download the UCI SMS Spam Collection and return the path of the extracted file."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "sms_spam_collection.zip"
    urllib.request.urlretrieve(config.DATASET_URL, zip_path)  # noqa: S310 - fixed https URL
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(config.DATASET_MEMBER, dest_dir)
    return dest_dir / config.DATASET_MEMBER


def load_raw(path: Path) -> pd.DataFrame:
    """Parse the tab-separated `label<TAB>text` file into columns label, text, y."""
    content = None
    for enc in ("utf-8", "latin-1"):
        try:
            content = Path(path).read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if content is None:  # pragma: no cover - latin-1 never fails
        raise ValueError("Could not decode dataset file")
    rows = []
    for line in content.split("\n"):
        label, _, text = line.rstrip("\r").partition("\t")
        label = label.strip().lower()
        if label in ("ham", "spam") and text.strip():
            rows.append((label, text.strip()))
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def clean_and_dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop messages whose normalised text has conflicting labels, then exact duplicates."""
    df = df.copy()
    df["key"] = df["text"].map(norm_key)
    n_raw = len(df)
    n_labels = df.groupby("key")["y"].nunique()
    conflicts = set(n_labels[n_labels > 1].index)
    df = df[~df["key"].isin(conflicts)]
    n_dups = int(df.duplicated("key").sum())
    df = df.drop_duplicates("key").reset_index(drop=True)
    info = {
        "n_raw": int(n_raw),
        "n_conflicting_keys": len(conflicts),
        "n_exact_duplicates_removed": n_dups,
        "n_unique": int(len(df)),
        "n_spam": int(df["y"].sum()),
        "n_ham": int((df["y"] == 0).sum()),
        "spam_rate": float(df["y"].mean()),
    }
    return df, info


def split_data(
    df: pd.DataFrame, seed: int = config.SEED, val_size: float = 0.2, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / validation / test split (60/20/20 by default)."""
    rest, test = train_test_split(df, test_size=test_size, stratify=df["y"], random_state=seed)
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size), stratify=rest["y"], random_state=seed)
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def leakage_report(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Exact-overlap, near-duplicate and shortcut checks."""
    keys = {n: {norm_key(t) for t in d["text"]} for n, d in (("tr", train), ("va", val), ("te", test))}
    prefixes_train = {k[:30] for k in keys["tr"]}
    test_near = sum(norm_key(t)[:30] in prefixes_train for t in test["text"])
    length_auc = roc_auc_score(train["y"], train["text"].str.len())
    return {
        "train_val_overlap": len(keys["tr"] & keys["va"]),
        "train_test_overlap": len(keys["tr"] & keys["te"]),
        "val_test_overlap": len(keys["va"] & keys["te"]),
        "test_near_duplicate_fraction": test_near / max(len(test), 1),
        "length_only_roc_auc": float(length_auc),
    }
