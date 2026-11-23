"""Paths and project-wide constants."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATASET_MEMBER = "SMSSpamCollection"
SEED = 42
MAX_FPR = 0.005  # business constraint: block at most ~0.5% of legitimate messages
LATENCY_BUDGET_S = 0.100  # p95 inference budget enforced in CI


def models_dir() -> Path:
    return Path(os.environ.get("SPAMSHIELD_MODELS_DIR", ROOT / "models"))


def log_path() -> Path:
    return Path(os.environ.get("SPAMSHIELD_LOG_PATH", ROOT / "logs" / "predictions.jsonl"))


def alert_path() -> Path:
    return log_path().with_name("alerts.jsonl")
