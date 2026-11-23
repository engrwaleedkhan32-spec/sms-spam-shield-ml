import json

import pandas as pd
import pytest

from spamshield import train
from spamshield.analysis import error_analysis, explain_summary_words


def test_training_writes_reports_and_cards(trained):
    root = trained["root"]
    for name in ("test_metrics.csv", "robustness.csv", "reliability.csv", "error_analysis.csv"):
        assert (root / "reports" / name).exists()
    assert "SYNTHETIC" in (root / "docs" / "DATA_CARD.md").read_text()
    card = (root / "docs" / "MODEL_CARD.md").read_text()
    assert "Robustness" in card and "Expected calibration error" in card
    meta = json.loads((trained["models_dir"] / "v1" / "metadata.json").read_text())
    for key in ("leakage", "variants", "reference_stats", "reliability", "error_analysis", "robustness"):
        assert key in meta
    assert meta["leakage"]["train_test_overlap"] == 0


def test_metrics_csv_has_confidence_intervals(trained):
    df = pd.read_csv(trained["root"] / "reports" / "test_metrics.csv")
    assert {"ci_low", "ci_high"} <= set(df.columns)
    assert df["variant"].nunique() == 4


def test_error_analysis_and_global_weights(artefact, synthetic_df):
    model, _ = artefact
    sample = synthetic_df.head(300)
    out = error_analysis(sample, model.predict_proba(sample["text"].tolist()), model.threshold)
    assert {"slices", "n_false_positives", "n_false_negatives"} <= set(out["summary"])
    assert set(out["examples"].columns) == {"error", "p_spam", "text"}
    assert explain_summary_words(model, 5)


def test_cli_requires_dataset_or_flag(tmp_path, capsys):
    code = train.main(["--data", str(tmp_path / "missing"), "--models-dir", str(tmp_path)])
    assert code == 2
    assert "--download" in capsys.readouterr().err


def test_cli_synthetic_end_to_end(tmp_path, capsys):
    code = train.main(
        ["--synthetic", "--n-boot", "20", "--models-dir", str(tmp_path / "m"),
         "--reports-dir", str(tmp_path / "r"), "--docs-dir", str(tmp_path / "d")]
    )  # fmt: skip
    assert code == 0
    assert "Saved v1" in capsys.readouterr().out


def test_leakage_aborts_training(synthetic_df, tmp_path, monkeypatch):
    monkeypatch.setattr(
        train, "leakage_report", lambda *a: {"train_val_overlap": 3, "train_test_overlap": 0, "val_test_overlap": 0}
    )
    with pytest.raises(RuntimeError, match="leakage"):
        train.run_training(synthetic_df, models_dir=tmp_path, reports_dir=tmp_path, n_boot=5)
