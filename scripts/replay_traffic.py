"""Replay held-out test messages (normal) or synthetic promo traffic (drifted) into the log.

python scripts/replay_traffic.py --kind normal --data data/raw/SMSSpamCollection
python scripts/replay_traffic.py --kind drifted
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spamshield import monitoring, registry, service  # noqa: E402
from spamshield.data import clean_and_dedupe, load_raw, split_data  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["normal", "drifted"], default="normal")
    ap.add_argument("--data", default="data/raw/SMSSpamCollection")
    ap.add_argument("-n", type=int, default=200)
    args = ap.parse_args()
    model, meta = registry.load_artefact()
    if args.kind == "drifted":
        texts = monitoring.simulate_drifted_messages(args.n)
    else:
        df, _ = clean_and_dedupe(load_raw(Path(args.data)))
        _, _, test = split_data(df, meta["seed"])
        texts = test["text"].sample(min(args.n, len(test)), random_state=0).tolist()
    for t in texts:
        service.analyse(model, t, explain=False, model_version=meta["version"])
    drift = monitoring.compute_drift(meta["reference_stats"], monitoring.read_log())
    print(f"logged {len(texts)} {args.kind} predictions -> drift status: {drift['status']}")
    for f, v in drift["features"].items():
        print(f"  {f:12s} PSI={v['psi']:.3f} {v['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
