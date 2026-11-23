"""Error analysis: false positives / negatives and performance slices."""

from __future__ import annotations

import numpy as np
import pandas as pd

_SLICES = {
    "length <= 40 chars": lambda s: s.str.len() <= 40,
    "length 41-100 chars": lambda s: s.str.len().between(41, 100),
    "length 101-160 chars": lambda s: s.str.len().between(101, 160),
    "length > 160 chars": lambda s: s.str.len() > 160,
    "contains URL": lambda s: s.str.contains(r"(?i)https?://|www\.", regex=True),
    "contains 5+ digit number": lambda s: s.str.contains(r"\d{5,}", regex=True),
    "mostly upper case": lambda s: s.map(
        lambda t: sum(c.isupper() for c in t) / max(sum(c.isalpha() for c in t), 1) > 0.5
    ),
}


def error_analysis(df: pd.DataFrame, p, threshold: float, n_examples: int = 15) -> dict:
    """Return slice metrics (no raw text) plus a DataFrame of worst errors (for reports/)."""
    d = df.reset_index(drop=True).assign(p_spam=np.asarray(p, dtype=float))
    d["pred"] = (d["p_spam"] >= threshold).astype(int)
    fn = d[(d["y"] == 1) & (d["pred"] == 0)].sort_values("p_spam")
    fp = d[(d["y"] == 0) & (d["pred"] == 1)].sort_values("p_spam", ascending=False)
    slices = []
    for name, fn_mask in _SLICES.items():
        mask = fn_mask(d["text"])
        sub = d[mask]
        spam, ham = sub[sub["y"] == 1], sub[sub["y"] == 0]
        slices.append(
            {
                "slice": name,
                "n": int(len(sub)),
                "n_spam": int(len(spam)),
                "spam_recall": float((spam["pred"] == 1).mean()) if len(spam) else None,
                "n_ham": int(len(ham)),
                "ham_block_rate": float((ham["pred"] == 1).mean()) if len(ham) else None,
            }
        )
    examples = pd.concat(
        [
            fp.head(n_examples).assign(error="false_positive"),
            fn.head(n_examples).assign(error="false_negative"),
        ]
    )[["error", "p_spam", "text"]]
    summary = {"n_false_positives": int(len(fp)), "n_false_negatives": int(len(fn)), "slices": slices}
    return {"summary": summary, "examples": examples}


def explain_summary_words(model, top_k: int = 15) -> list[dict]:
    """Global view: words with the largest average positive/negative weight in the vocabulary."""
    w, _ = model._weights()
    mask = model.feature_kinds == "word"
    labels, weights = model.feature_labels[mask], w[mask]
    order = np.argsort(-np.abs(weights))[:top_k]
    return [{"feature": str(labels[i]), "weight": float(weights[i])} for i in order]
