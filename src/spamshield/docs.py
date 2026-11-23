"""Generate the data card and model card from artefact metadata (no hand-typed numbers)."""

from __future__ import annotations


def _ci(m: dict, ci: dict, key: str, pct: bool = False) -> str:
    v, (lo, hi) = m[key], ci[key]
    if v is None or lo is None:
        return "n/a"
    f = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(v)} (95% CI {f(lo)} to {f(hi)})"


def build_data_card(meta: dict) -> str:
    d, leak = meta["data"], meta["leakage"]
    sp = d["splits"]
    warning = (
        "\n> **WARNING: this artefact was trained on SYNTHETIC data for a demo. Not for evaluation.**\n"
        if d.get("synthetic")
        else ""
    )
    return f"""# Data card: UCI SMS Spam Collection
{warning}
## Summary
- **Source:** {d.get("source", "n/a")} (UCI Machine Learning Repository, dataset 228)
- **Licence:** CC BY 4.0 (attribute Almeida, Gomez Hidalgo and Yamakami, 2011)
- **Raw messages:** {d["n_raw"]:,}; after removing {d["n_exact_duplicates_removed"]:,} exact duplicates and \
{d["n_conflicting_keys"]} conflicting-label texts: **{d["n_unique"]:,}** ({d["n_spam"]:,} spam, {d["n_ham"]:,} ham, \
{d["spam_rate"]:.1%} spam)
- **File SHA-256:** `{d.get("sha256", "n/a")}`
- **Task:** binary classification, spam = positive class

## Splits (stratified, seed {meta["seed"]})
| split | messages | spam rate |
|---|---|---|
| train | {sp["train"]["n"]:,} | {sp["train"]["spam_rate"]:.1%} |
| validation | {sp["val"]["n"]:,} | {sp["val"]["spam_rate"]:.1%} |
| test | {sp["test"]["n"]:,} | {sp["test"]["spam_rate"]:.1%} |

Duplicates are removed **before** splitting so identical messages cannot appear in two splits.

## Leakage and shortcut checks
- Exact overlap train/val: {leak["train_val_overlap"]}; train/test: {leak["train_test_overlap"]}; val/test: {leak["val_test_overlap"]}
- Near-duplicate rate (same first 30 normalised characters as a training message): \
{leak["test_near_duplicate_fraction"]:.1%} of test messages. Spam campaigns are templated, so test scores are \
somewhat optimistic for genuinely novel campaigns.
- Message length alone gives ROC-AUC {leak["length_only_roc_auc"]:.3f} on the training set: a known shortcut \
(spam is longer). The model must beat this trivial baseline to be useful.
- Vectorisers and calibrators are fitted on training/validation data only; the test set is used once for reporting.

## Provenance and known biases
- Compiled from four sources: the Grumbletext UK consumer-complaints site (spam), the NUS SMS Corpus \
(Singapore university volunteers, ham), a UK PhD thesis corpus (ham) and the SMS Spam Corpus v0.1 Big.
- **Geography and language:** UK and Singapore English only; no other languages or scripts.
- **Age:** collected roughly 2002 to 2012; modern spam (phishing links, delivery scams, crypto) is under-represented.
- **Class imbalance:** about 13% spam in the raw data, so accuracy is misleading; we report recall at a fixed ham-block rate.
- **Selection bias:** spam comes from user complaints; ham from volunteers who knew their messages would be published.
- **Personal data:** messages may contain names or numbers. The app never stores message text; training text is not redistributed beyond the UCI file.
"""


def build_model_card(meta: dict) -> str:
    m, ci = meta["test_metrics"], meta["test_ci"]
    variants = meta["variants"]
    rows = "\n".join(
        f"| {n}{' (baseline)' if v['baseline'] else ' (ablation)' if v['ablation'] else ''} | "
        f"{v['test_metrics']['f1']:.3f} | {v['test_metrics']['recall']:.3f} | {v['test_metrics']['fpr']:.4f} | "
        f"{v['test_metrics']['roc_auc'] or float('nan'):.3f} | {v['test_metrics']['ece']:.3f} |"
        for n, v in variants.items()
    )
    rob = "\n".join(
        f"| {r['attack']} | {r['mode']} | {r['recall_attacked']:.1%} | {r['attack_success_rate']:.1%} "
        f"({r['asr_ci'][0]:.1%} to {r['asr_ci'][1]:.1%}) |"
        for r in meta["robustness"]
    )
    ea = meta["error_analysis"]
    slices = "\n".join(
        f"| {s['slice']} | {s['n']} | "
        f"{'n/a' if s['spam_recall'] is None else format(s['spam_recall'], '.1%')} | "
        f"{'n/a' if s['ham_block_rate'] is None else format(s['ham_block_rate'], '.1%')} |"
        for s in ea["slices"]
    )
    warning = "> **WARNING: trained on SYNTHETIC data (demo only).**\n\n" if meta["data"].get("synthetic") else ""
    return f"""# Model card: SMS Spam Shield ML {meta["version"]}

{warning}## Model details
- **Selected variant:** `{meta["selected_variant"]}` (TF-IDF features + {"linear SVM" if "svm" in meta["selected_variant"] else "multinomial naive Bayes"}), \
hyper-parameter {meta["hyperparameter"]}, Platt-scaled probabilities, input normalisation (de-obfuscation, URL/phone redaction)
- **Decision rule:** block when P(spam) >= **{meta["threshold"]:.3f}**, the lowest threshold whose validation \
ham-block rate is <= {meta["max_fpr"]:.1%}
- **Trained:** {meta["created_utc"]} | git `{meta["git_sha"]}` | scikit-learn {meta["sklearn"]} | Python {meta["python"]}
- **Artefact integrity:** SHA-256 `{meta["model_sha256"]}`

## Intended use
Pre-filtering of English SMS for a telecom operator, with a human-reviewable explanation of each decision.
**Out of scope:** non-English text, MMS/RCS, automated account actions, or use as the only fraud control.

## Test performance (n = {meta["data"]["splits"]["test"]["n"]}, spam is the positive class)
| metric | value |
|---|---|
| Spam recall | {_ci(m, ci, "recall", True)} |
| Spam precision | {_ci(m, ci, "precision", True)} |
| F1 | {_ci(m, ci, "f1")} |
| **Legitimate messages blocked (FPR)** | {_ci(m, ci, "fpr", True)} |
| ROC-AUC | {_ci(m, ci, "roc_auc")} |
| PR-AUC | {_ci(m, ci, "pr_auc")} |
| Brier score | {_ci(m, ci, "brier")} |
| Expected calibration error | {_ci(m, ci, "ece")} |

### Model comparison (test set)
| variant | F1 | recall | FPR | ROC-AUC | ECE |
|---|---|---|---|---|---|
{rows}

## Robustness to adversarial text perturbation
Attack success rate (ASR) = share of correctly detected spam that evades after perturbation (Wilson 95% CI). \
"random" mutates words at random (black-box); "targeted" mutates the 3 words with the largest spam contribution (white-box).

| attack | mode | recall under attack | ASR |
|---|---|---|---|
{rob}

## Error analysis
{ea["n_false_positives"]} legitimate messages blocked and {ea["n_false_negatives"]} spam messages missed on the test set.

| slice | messages | spam recall | ham blocked |
|---|---|---|---|
{slices}

## Limitations and risks
- Trained on 2002 to 2012 UK/Singapore English; expect degradation on modern scams, other languages and slang.
- Normalisation maps Cyrillic/Greek look-alikes to Latin letters, so genuine Cyrillic/Greek text is distorted.
- Blocking legitimate messages (e.g. bank alerts, delivery codes) is the costly error; monitor FPR with human review samples.
- Intervals are bootstrap estimates on a small test set and do not cover distribution shift.

## Monitoring
Predictions are logged without message text. Population Stability Index is computed on length, digit ratio, \
out-of-vocabulary rate and spam probability against validation data (warning >= 0.10, alert >= 0.20).
"""
