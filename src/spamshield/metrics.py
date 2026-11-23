"""Metrics, bootstrap confidence intervals, calibration and threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

METRIC_KEYS = ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "brier", "ece")


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def reliability_table(y, p, n_bins: int = 10) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            rows.append(
                {
                    "bin": b,
                    "n": int(mask.sum()),
                    "mean_predicted": float(p[mask].mean()),
                    "fraction_spam": float(y[mask].mean()),
                }
            )
    return rows


def point_metrics(y, p, threshold: float) -> dict:
    """Spam is the positive class. `fpr` = share of legitimate messages blocked."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    both = len(np.unique(y)) == 2
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def bootstrap_ci(y, p, threshold: float, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Percentile bootstrap confidence intervals for every metric in METRIC_KEYS."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {k: [] for k in METRIC_KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        m = point_metrics(y[idx], p[idx], threshold)
        for k in METRIC_KEYS:
            samples[k].append(m[k])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v else [None, None] for k, v in samples.items()
    }


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def pick_threshold(y, p, max_fpr: float, floor: float = 0.3) -> float:
    """Lowest probability threshold whose legitimate-message block rate is <= max_fpr.

    The lowest feasible threshold maximises spam recall under the business constraint.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    ham = np.sort(p[y == 0])[::-1]
    allowed = int(np.floor(max_fpr * len(ham)))
    thr = float(np.nextafter(ham[allowed], 1.0)) if allowed < len(ham) else 0.0
    return max(thr, floor)
