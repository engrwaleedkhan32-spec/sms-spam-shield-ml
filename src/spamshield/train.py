"""Training pipeline: data -> leakage checks -> variants -> evaluation -> versioned artefact."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn

from spamshield import __version__, config, docs, monitoring, registry
from spamshield.analysis import error_analysis
from spamshield.data import (
    clean_and_dedupe,
    download_dataset,
    leakage_report,
    load_raw,
    sha256_file,
    split_data,
)
from spamshield.metrics import METRIC_KEYS, bootstrap_ci, point_metrics, reliability_table
from spamshield.model import VARIANTS, fit_variant
from spamshield.robustness import evaluate_robustness
from spamshield.synthetic import make_synthetic_sms
from spamshield.text import message_stats


def _git_sha() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:12]
    try:  # pragma: no cover - depends on environment
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"


def _split_summary(df: pd.DataFrame) -> dict:
    return {"n": int(len(df)), "spam_rate": float(df["y"].mean())}


def _reference_frame(model, val: pd.DataFrame, p_val) -> pd.DataFrame:
    rows = []
    for text, p in zip(val["text"], p_val, strict=True):
        s = message_stats(text)
        rows.append({**s, "oov_rate": model.oov_rate(text), "p_spam": float(p)})
    return pd.DataFrame(rows)


def run_training(
    df_raw: pd.DataFrame,
    *,
    models_dir: Path,
    reports_dir: Path,
    docs_dir: Path | None = None,
    seed: int = config.SEED,
    max_fpr: float = config.MAX_FPR,
    n_boot: int = 1000,
    data_info: dict | None = None,
    version: str | None = None,
) -> dict:
    """Train all variants, select one on validation data, evaluate on test, save artefacts."""
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    df, dedupe = clean_and_dedupe(df_raw)
    train, val, test = split_data(df, seed)
    leak = leakage_report(train, val, test)
    if leak["train_val_overlap"] or leak["train_test_overlap"] or leak["val_test_overlap"]:
        raise RuntimeError(f"Data leakage between splits: {leak}")

    results, models = {}, {}
    spam_test = test.loc[test["y"] == 1, "text"].tolist()
    for name, spec in VARIANTS.items():
        model = fit_variant(name, train, val, seed, max_fpr)
        p_val = model.predict_proba(val["text"].tolist())
        p_test = model.predict_proba(test["text"].tolist())
        models[name] = (model, p_val, p_test)
        results[name] = {
            "baseline": bool(spec.get("baseline")),
            "ablation": bool(spec.get("ablation")),
            "threshold": float(model.threshold),
            "hyperparameter": model.hyperparameter,
            "val_metrics": point_metrics(val["y"], p_val, model.threshold),
            "test_metrics": point_metrics(test["y"], p_test, model.threshold),
            "test_ci": bootstrap_ci(test["y"], p_test, model.threshold, n_boot, seed),
            "robustness": evaluate_robustness(model, spam_test, seed),
        }

    candidates = [n for n, r in results.items() if not r["ablation"]]
    selected = max(
        candidates,
        key=lambda n: (results[n]["val_metrics"]["recall"], results[n]["val_metrics"]["pr_auc"] or 0),
    )
    model, p_val, p_test = models[selected]
    analysis = error_analysis(test, p_test, model.threshold)
    reference = monitoring.build_reference(_reference_frame(model, val, p_val))

    synthetic = (data_info or {}).get("source") == "synthetic"
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "git_sha": _git_sha(),
        "selected_variant": selected,
        "selection_rule": "highest validation spam recall at the false-positive cap (candidates exclude ablations)",
        "threshold": float(model.threshold),
        "max_fpr": max_fpr,
        "seed": seed,
        "n_boot": n_boot,
        "hyperparameter": model.hyperparameter,
        "data": {
            **(data_info or {}),
            **dedupe,
            "licence": "CC BY 4.0",
            "synthetic": synthetic,
            "splits": {k: _split_summary(d) for k, d in (("train", train), ("val", val), ("test", test))},
        },
        "leakage": leak,
        "variants": results,
        "test_metrics": results[selected]["test_metrics"],
        "test_ci": results[selected]["test_ci"],
        "reliability": reliability_table(test["y"], p_test),
        "error_analysis": analysis["summary"],
        "robustness": results[selected]["robustness"],
        "reference_stats": reference,
    }

    version = version or registry.next_version(models_dir)
    registry.save_artefact(model, metadata, models_dir, version)
    metadata = json.loads((models_dir / version / "metadata.json").read_text())

    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, r in results.items():
        for k in METRIC_KEYS:
            lo, hi = r["test_ci"][k]
            rows.append({"variant": name, "metric": k, "value": r["test_metrics"][k], "ci_low": lo, "ci_high": hi})
    pd.DataFrame(rows).to_csv(reports_dir / "test_metrics.csv", index=False)
    rob = [{"variant": n, **row} for n, r in results.items() for row in r["robustness"]]
    pd.DataFrame(rob).to_csv(reports_dir / "robustness.csv", index=False)
    pd.DataFrame(metadata["reliability"]).to_csv(reports_dir / "reliability.csv", index=False)
    analysis["examples"].to_csv(reports_dir / "error_analysis.csv", index=False)
    if docs_dir is not None:
        docs_dir = Path(docs_dir)
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "DATA_CARD.md").write_text(docs.build_data_card(metadata))
        (docs_dir / "MODEL_CARD.md").write_text(docs.build_model_card(metadata))
    return metadata


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train SMS Spam Shield ML and save a versioned artefact")
    ap.add_argument("--data", default=str(config.ROOT / "data" / "raw" / config.DATASET_MEMBER))
    ap.add_argument("--download", action="store_true", help="download the UCI dataset first")
    ap.add_argument("--synthetic", action="store_true", help="offline demo on synthetic data")
    ap.add_argument("--models-dir", default=str(config.models_dir()))
    ap.add_argument("--reports-dir", default=str(config.ROOT / "reports"))
    ap.add_argument("--docs-dir", default=str(config.ROOT / "docs"))
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--max-fpr", type=float, default=config.MAX_FPR)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)

    if args.synthetic:
        df, info = make_synthetic_sms(4000, args.seed), {"source": "synthetic"}
    else:
        path = Path(args.data)
        if args.download or not path.exists():
            if not args.download:
                print(f"Dataset not found at {path}. Re-run with --download.", file=sys.stderr)
                return 2
            path = download_dataset(path.parent)  # pragma: no cover
        df = load_raw(path)
        info = {"source": config.DATASET_URL, "file": path.name, "sha256": sha256_file(path)}
    meta = run_training(
        df,
        models_dir=Path(args.models_dir),
        reports_dir=Path(args.reports_dir),
        docs_dir=Path(args.docs_dir),
        seed=args.seed,
        max_fpr=args.max_fpr,
        n_boot=args.n_boot,
        data_info=info,
    )
    tm = meta["test_metrics"]
    print(
        f"Saved {meta['version']} ({meta['selected_variant']}): test F1={tm['f1']:.3f} "
        f"recall={tm['recall']:.3f} ham-blocked={tm['fpr']:.4f} ROC-AUC={tm['roc_auc']:.3f}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
