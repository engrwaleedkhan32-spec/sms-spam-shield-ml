"""Privacy-preserving prediction logging, drift measurement (PSI) and alerting.

Raw message text is NEVER logged: only length, digit ratio, vocabulary-novelty (OOV rate),
spam probability and label.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from spamshield import config

logger = logging.getLogger("spamshield.monitoring")
FEATURES = ("n_chars", "digit_ratio", "oov_rate", "p_spam")
WARN_PSI = 0.10
ALERT_PSI = 0.20
MIN_SAMPLES = 30


def _props(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, x, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return counts / counts.sum()


def build_reference(df: pd.DataFrame, n_bins: int = 10) -> dict:
    """Reference distribution (quantile bins) for each monitored feature."""
    ref = {}
    for f in FEATURES:
        x = np.asarray(df[f], dtype=float)
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
        ref[f] = {
            "edges": [float(e) for e in edges],
            "props": _props(x, edges).tolist(),
            "mean": float(x.mean()),
        }
    return ref


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate shift, >0.2 major shift."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_record(model_version: str, stats: dict, oov_rate: float, p_spam: float, label: str) -> dict:
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": model_version,
        "n_chars": float(stats["n_chars"]),
        "digit_ratio": float(stats["digit_ratio"]),
        "oov_rate": float(oov_rate),
        "p_spam": float(p_spam),
        "label": label,
    }


def log_prediction(record: dict, path: Path | None = None) -> None:
    path = Path(path or config.log_path())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:  # logging must never break inference
        logger.warning("could not write prediction log: %s", exc)


def read_log(path: Path | None = None, last_n: int = 500) -> pd.DataFrame:
    path = Path(path or config.log_path())
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[-last_n:]:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return pd.DataFrame(rows, columns=["ts", "model_version", *FEATURES, "label"])


def clear_log(path: Path | None = None) -> None:
    path = Path(path or config.log_path())
    if path.exists():
        path.unlink()


def _status(value: float) -> str:
    return "alert" if value >= ALERT_PSI else "warning" if value >= WARN_PSI else "ok"


def compute_drift(reference: dict, log_df: pd.DataFrame, min_n: int = MIN_SAMPLES) -> dict:
    """PSI per feature between the reference (validation) data and recent traffic."""
    n = len(log_df)
    if n < min_n:
        return {"n": n, "min_n": min_n, "status": "insufficient_data", "features": {}}
    features, worst = {}, "ok"
    order = {"ok": 0, "warning": 1, "alert": 2}
    for f in FEATURES:
        ref = reference[f]
        x = log_df[f].to_numpy(dtype=float)
        value = psi(ref["props"], _props(x, np.asarray(ref["edges"])))
        status = _status(value)
        features[f] = {
            "psi": value,
            "status": status,
            "reference_mean": ref["mean"],
            "current_mean": float(x.mean()),
        }
        if order[status] > order[worst]:
            worst = status
    return {"n": n, "min_n": min_n, "status": worst, "features": features}


def raise_alert(drift: dict, path: Path | None = None, min_interval_s: int = 300) -> bool:
    """Write an alert record (and a log warning) when drift is critical; throttled."""
    if drift.get("status") != "alert":
        return False
    path = Path(path or config.alert_path())
    now = time.time()
    try:
        if path.exists() and now - path.stat().st_mtime < min_interval_s:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        bad = {k: round(v["psi"], 3) for k, v in drift["features"].items() if v["status"] == "alert"}
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "psi": bad}
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        logger.warning("DRIFT ALERT: %s", bad)
    except OSError as exc:
        logger.warning("could not write alert: %s", exc)
        return False
    return True


def simulate_drifted_messages(n: int, seed: int = 0) -> list[str]:
    """Synthetic long, number-heavy promotional traffic for demonstrating the alert."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        digits = "".join(str(d) for d in rng.integers(0, 10, size=int(rng.integers(20, 60))))
        out.append(
            f"EXCLUSIVE offer ref {digits}: upgrade your handset today and claim bonus credits "
            f"on account {digits[:12]}. Quote code {digits[12:20]} before expiry. "
            "Terms apply, see operator portal for the full conditions of this promotion."
        )
    return out
