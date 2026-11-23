"""Single entry point used by the app, the scripts and the latency benchmark."""

from __future__ import annotations

import time

from spamshield import monitoring
from spamshield.text import message_stats, validate_message


def analyse(
    model,
    text: str,
    *,
    explain: bool = True,
    top_k: int = 8,
    log: bool = True,
    model_version: str = "unknown",
) -> dict:
    """Validate, classify, explain and (optionally) log one message. Raises InputError."""
    clean = validate_message(text)
    start = time.perf_counter()
    p_spam = float(model.predict_proba([clean])[0])
    is_spam = p_spam >= model.threshold
    result = {
        "text": clean,
        "is_spam": bool(is_spam),
        "label": "spam" if is_spam else "ham",
        "p_spam": p_spam,
        "confidence": p_spam if is_spam else 1.0 - p_spam,
        "threshold": float(model.threshold),
    }
    if explain:
        kinds = ("word", "char") if model.has_char_features else ("word",)
        exp = model.explain_kinds(clean, top_k, kinds)
        result["explanation"] = {k: exp[k] for k in kinds}
        result["score"] = exp["score"]
    result["latency_ms"] = (time.perf_counter() - start) * 1000
    if log:
        record = monitoring.build_record(
            model_version, message_stats(clean), model.oov_rate(clean), p_spam, result["label"]
        )
        monitoring.log_prediction(record)
    return result
