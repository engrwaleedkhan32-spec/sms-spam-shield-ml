import numpy as np
import pytest

from spamshield import metrics


def test_point_metrics_known_values():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    m = metrics.point_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["fpr"] == 0.5


def test_point_metrics_single_class_has_no_auc():
    m = metrics.point_metrics([0, 0], [0.1, 0.2], 0.5)
    assert m["roc_auc"] is None
    assert m["f1"] == 0.0


def test_ece_perfect_and_bad():
    y = np.array([0] * 50 + [1] * 50)
    assert metrics.expected_calibration_error(y, np.array([0.0] * 50 + [1.0] * 50)) == pytest.approx(0)
    assert metrics.expected_calibration_error(y, np.full(100, 0.95)) > 0.4
    assert len(metrics.reliability_table(y, np.linspace(0, 1, 100))) > 5


def test_wilson_interval():
    lo, hi = metrics.wilson_interval(5, 100)
    assert lo < 0.05 < hi
    assert metrics.wilson_interval(0, 0) == (0.0, 1.0)
    assert metrics.wilson_interval(0, 50)[0] == 0.0


def test_pick_threshold_respects_fpr_cap():
    rng = np.random.default_rng(0)
    y = np.array([0] * 1000 + [1] * 200)
    p = np.concatenate([rng.beta(1, 8, 1000), rng.beta(6, 2, 200)])
    thr = metrics.pick_threshold(y, p, max_fpr=0.01)
    assert (p[y == 0] >= thr).mean() <= 0.01
    assert thr >= 0.3


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y = np.array([0] * 300 + [1] * 60)
    p = np.concatenate([rng.beta(1, 8, 300), rng.beta(6, 2, 60)])
    point = metrics.point_metrics(y, p, 0.5)
    ci = metrics.bootstrap_ci(y, p, 0.5, n_boot=100, seed=0)
    for key in metrics.METRIC_KEYS:
        lo, hi = ci[key]
        assert lo <= hi
    assert ci["recall"][0] <= point["recall"] <= ci["recall"][1]
