"""CI quality gate: fail the pipeline if the committed model artefact is not good enough."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spamshield import registry  # noqa: E402

GATES = {  # metric: (comparison, limit)
    "f1": (">=", 0.90),
    "recall": (">=", 0.85),
    "fpr": ("<=", 0.01),
    "roc_auc": (">=", 0.97),
    "ece": ("<=", 0.06),
}


def main() -> int:
    try:
        _, meta = registry.load_artefact()  # also verifies the SHA-256
    except registry.ArtefactError as exc:
        print(f"GATE FAILED: {exc}")
        return 1
    failures = []
    if meta["data"].get("synthetic"):
        failures.append("artefact was trained on synthetic data")
    leak = meta["leakage"]
    if leak["train_test_overlap"] or leak["train_val_overlap"] or leak["val_test_overlap"]:
        failures.append(f"data leakage detected: {leak}")
    for name, (op, limit) in GATES.items():
        value = meta["test_metrics"][name]
        ok = value >= limit if op == ">=" else value <= limit
        print(f"{'PASS' if ok else 'FAIL'}  {name} = {value:.4f} (need {op} {limit})")
        if not ok:
            failures.append(f"{name}={value:.4f} violates {op} {limit}")
    if failures:
        print("GATE FAILED:\n - " + "\n - ".join(failures))
        return 1
    print(f"All gates passed for {meta['version']} ({meta['selected_variant']}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
