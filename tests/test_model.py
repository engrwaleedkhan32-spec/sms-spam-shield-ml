import numpy as np
import pytest

from spamshield.model import VARIANTS

SPAM = "WINNER!! You have won a 1000 pound prize. Call 09061701461 now to claim your reward"
HAM = "ok see you at the station tonight, thanks for dinner"


def test_model_separates_obvious_cases(artefact):
    model, _ = artefact
    p = model.predict_proba([SPAM, HAM])
    assert p[0] > model.threshold > p[1]
    assert model.predict([SPAM, HAM]).tolist() == [1, 0]
    assert np.all((p >= 0) & (p <= 1))


def test_explanation_is_additive_and_signed(artefact):
    model, _ = artefact
    full = model.explain(SPAM, top_k=10_000, kind=None)
    total = sum(f["contribution"] for f in full["features"]) + full["bias"]
    assert total == pytest.approx(full["score"])
    assert total == pytest.approx(model.raw_scores([SPAM])[0], abs=1e-6)
    words = model.explain(SPAM, top_k=5)["features"]
    assert 0 < len(words) <= 5
    assert all(f["kind"] == "word" for f in words)
    assert max(words, key=lambda f: abs(f["contribution"]))["contribution"] > 0


def test_explanation_of_unknown_text_is_empty(artefact):
    model, _ = artefact
    assert model.explain("\u4e2d\u6587\u6587\u672c", kind="word")["features"] == []


def test_oov_rate_bounds(artefact):
    model, _ = artefact
    assert model.oov_rate("") == 0.0
    assert model.oov_rate("zzzqx qqqwv") == 1.0
    assert model.oov_rate(HAM) < 0.5


def test_all_variants_trained(trained):
    assert set(trained["meta"]["variants"]) == set(VARIANTS)
    assert trained["meta"]["selected_variant"] != "svm_wordchar_raw"
