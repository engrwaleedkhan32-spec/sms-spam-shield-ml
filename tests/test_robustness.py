import pytest

from spamshield import robustness
from spamshield.text import normalise

SPAM = "WINNER!! You have won a free prize. Call now to claim your reward"


@pytest.mark.parametrize("attack", robustness.ATTACKS)
def test_every_attack_changes_text(attack):
    out = robustness.perturb_text(SPAM, attack, mode="random", seed=1, rate=1.0)
    assert out != SPAM


def test_perturbation_is_deterministic_and_handles_no_words():
    a = robustness.perturb_text(SPAM, "typo", seed=5)
    assert a == robustness.perturb_text(SPAM, "typo", seed=5)
    assert robustness.perturb_text("1234 !!", "leetspeak") == "1234 !!"


def test_normalisation_reverses_unicode_and_spacing_tricks():
    for attack in ("homoglyph", "zero_width", "dot_split", "leetspeak"):
        out = robustness.perturb_text("free cash prize", attack, mode="random", rate=1.0)
        assert normalise(out).lower() == "free cash prize"


def test_targeted_attack_hits_model_selected_words(artefact):
    model, _ = artefact
    targets = robustness.spam_target_words(model, SPAM, k=3)
    assert 0 < len(targets) <= 3
    out = robustness.perturb_text(SPAM, "dot_split", mode="targeted", model=model)
    assert out != SPAM


def test_evaluate_robustness_rows(artefact):
    model, _ = artefact
    spam = [SPAM, "URGENT! Call now to claim your free prize voucher", "Free entry! Text WIN to 80086"]
    rows = robustness.evaluate_robustness(model, spam, seed=0)
    assert len(rows) == 2 * (len(robustness.ATTACKS) - 1) + 1
    for r in rows:
        assert 0 <= r["attack_success_rate"] <= 1
        assert r["asr_ci"][0] <= r["attack_success_rate"] <= r["asr_ci"][1] + 1e-9


def test_normalisation_defence_beats_raw_model(trained):
    v = trained["meta"]["variants"]

    def asr(name):
        rows = [r for r in v[name]["robustness"] if r["attack"] in ("homoglyph", "zero_width")]
        return sum(r["attack_success_rate"] for r in rows) / len(rows)

    assert asr("svm_wordchar") <= asr("svm_wordchar_raw")
