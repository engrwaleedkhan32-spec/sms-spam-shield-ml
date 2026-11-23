import pandas as pd

from spamshield.data import clean_and_dedupe, leakage_report, load_raw, sha256_file, split_data


def test_load_raw_parses_tab_separated(tmp_path):
    f = tmp_path / "SMSSpamCollection"
    f.write_text("ham\tHello there\r\nspam\tWIN a prize now\n\nbad line\nham\t\n", encoding="utf-8")
    df = load_raw(f)
    assert df["label"].tolist() == ["ham", "spam"]
    assert df["y"].tolist() == [0, 1]
    assert len(sha256_file(f)) == 64


def test_load_raw_falls_back_to_latin1(tmp_path):
    f = tmp_path / "x"
    f.write_bytes("ham\tcaf\xe9 \xa3 5\n".encode("latin-1"))
    assert "£" in load_raw(f)["text"][0]


def test_clean_and_dedupe_removes_duplicates_and_conflicts():
    df = pd.DataFrame(
        {
            "label": ["ham", "ham", "spam", "ham", "spam"],
            "text": ["Hi  there", "hi there", "win now", "win now", "unique spam"],
            "y": [0, 0, 1, 0, 1],
        }
    )
    out, info = clean_and_dedupe(df)
    assert info["n_conflicting_keys"] == 1
    assert info["n_exact_duplicates_removed"] == 1
    assert sorted(out["text"]) == ["Hi  there", "unique spam"]


def test_split_is_stratified_and_leak_free(synthetic_df):
    df, _ = clean_and_dedupe(synthetic_df)
    train, val, test = split_data(df, seed=3)
    assert len(train) + len(val) + len(test) == len(df)
    assert abs(train["y"].mean() - test["y"].mean()) < 0.03
    report = leakage_report(train, val, test)
    assert report["train_test_overlap"] == report["train_val_overlap"] == report["val_test_overlap"] == 0
    assert 0.0 <= report["test_near_duplicate_fraction"] <= 1.0
