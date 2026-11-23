import json

import numpy as np
import pandas as pd

from spamshield import monitoring
from spamshield.text import message_stats


def _frame(n, n_chars_mean, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "n_chars": rng.normal(n_chars_mean, 15, n).clip(2),
            "digit_ratio": rng.beta(1, 15, n),
            "oov_rate": rng.beta(2, 8, n),
            "p_spam": rng.beta(1, 6, n),
        }
    )


def test_psi_zero_for_identical_and_positive_for_shift():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert monitoring.psi(p, p) == 0
    assert monitoring.psi(p, np.array([0.7, 0.1, 0.1, 0.1])) > 0.2


def test_drift_detection_stable_vs_shifted():
    ref = monitoring.build_reference(_frame(2000, 80))
    stable = monitoring.compute_drift(ref, _frame(300, 80, seed=1))
    assert stable["status"] == "ok"
    shifted = monitoring.compute_drift(ref, _frame(300, 300, seed=2))
    assert shifted["status"] == "alert"
    assert shifted["features"]["n_chars"]["status"] == "alert"


def test_insufficient_data_status():
    ref = monitoring.build_reference(_frame(500, 80))
    assert monitoring.compute_drift(ref, _frame(5, 80))["status"] == "insufficient_data"


def test_log_has_no_message_text_and_round_trips(tmp_path):
    path = tmp_path / "log.jsonl"
    secret = "my pin is 4417 call 07123456789"
    rec = monitoring.build_record("v1", message_stats(secret), 0.2, 0.1, "ham")
    monitoring.log_prediction(rec, path)
    monitoring.log_prediction(rec, path)
    path.write_text(path.read_text() + "not json\n")
    raw = path.read_text()
    assert "4417" not in raw and "pin" not in raw
    df = monitoring.read_log(path)
    assert len(df) == 2
    assert set(json.loads(raw.splitlines()[0])) == {"ts", "model_version", *monitoring.FEATURES, "label"}
    monitoring.clear_log(path)
    assert monitoring.read_log(path).empty


def test_alert_is_written_once_per_interval(tmp_path):
    drift = {"status": "alert", "features": {"n_chars": {"psi": 0.9, "status": "alert"}}}
    path = tmp_path / "alerts.jsonl"
    assert monitoring.raise_alert(drift, path) is True
    assert monitoring.raise_alert(drift, path) is False
    assert monitoring.raise_alert({"status": "ok"}, path) is False
    assert len(path.read_text().splitlines()) == 1


def test_simulated_traffic_triggers_alert_with_real_reference(artefact, tmp_path):
    model, meta = artefact
    from spamshield import service

    for msg in monitoring.simulate_drifted_messages(40, seed=1):
        res = service.analyse(model, msg, explain=False, log=False)
        rec = monitoring.build_record(
            "v1",
            {"n_chars": len(msg), "digit_ratio": sum(c.isdigit() for c in msg) / len(msg)},
            model.oov_rate(msg),
            res["p_spam"],
            res["label"],
        )
        monitoring.log_prediction(rec, tmp_path / "l.jsonl")
    drift = monitoring.compute_drift(meta["reference_stats"], monitoring.read_log(tmp_path / "l.jsonl"))
    assert drift["status"] == "alert"
