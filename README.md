# 🛡️ SMS Spam Shield ML

A telecom operator wants to **filter spam without blocking real customer messages**. This project trains a
TF-IDF + linear SVM / naive Bayes filter on the UCI SMS Spam Collection, tunes the decision threshold to a
**maximum legitimate-message block rate (0.5%)**, tests it against **adversarial text perturbations**, and serves it
in a Streamlit app with explanations, drift monitoring and CI/CD (including a **p95 < 100 ms latency gate**).

**Graduate element:** robustness (adversarial perturbation test), plus calibration and explainability.

## Quick start

    python -m venv .venv && source .venv/bin/activate
    make install                  # pinned dependencies + editable package
    make train                    # downloads UCI data, trains, writes models/v1, reports/, docs/*_CARD.md
    make app                      # http://localhost:8501
    make cov                      # tests + >=70% coverage (incl. Streamlit AppTest)
    make latency                  # p95 < 100 ms gate (pytest-benchmark)
    make gates                    # metric / leakage / integrity gates used by CI

No network? `make demo-model` trains on **synthetic** data so you can preview the app. The app, the cards and
`make gates` all flag such an artefact. Never commit or deploy it.

**Commit `models/` after `make train`.** The app only loads a versioned artefact (`models/vN/model.joblib` +
`metadata.json`, SHA-256 verified); it never trains at start-up.

## Repository layout

    src/spamshield/   text.py (normalise, validate)   data.py (download, dedupe, split, leakage)
                      model.py (variants, calibration, explanations)   metrics.py (CIs, ECE, threshold)
                      robustness.py (attacks)   analysis.py (error slices)   monitoring.py (log, PSI, alert)
                      registry.py (versioned artefacts)   service.py (one entry point)   train.py (CLI)   docs.py
    app/              streamlit_app.py  (Predict | Explain | Model & monitoring)
    tests/            unit tests, AppTest smoke test, latency gate
    scripts/          check_gates.py   replay_traffic.py   smoke_url.py
    models/           versioned artefacts (committed)      reports/  CSV outputs      docs/  cards, report outline, demo script
    deploy/huawei/    Track B (ECS or CCE)                 .github/workflows/  ci.yml, retrain.yml

## Method (maps to the mandatory requirements)

| Req | Where |
|---|---|
| 1 Problem + data | `docs/DATA_CARD.md` (generated): licence CC BY 4.0, size, biases. Exact duplicates removed **before** splitting; leakage report (exact overlap, near-duplicates, length shortcut AUC) aborts training if overlap > 0. |
| 2 Modelling | Baseline `nb_word`; stronger `svm_word`, `svm_wordchar`; ablation `svm_wordchar_raw`. Hyper-parameters on validation, Platt calibration on validation, threshold = lowest value with validation ham-block rate <= 0.5%. Test: precision/recall/F1/FPR/ROC-AUC/PR-AUC/Brier/ECE with **1,000-resample bootstrap 95% CIs**; error analysis by slice; **robustness** with Wilson CIs. |
| 3 Code quality | ruff, pinned deps, coverage gate 70%, `tests/test_app.py` (AppTest). |
| 4 App | 3 tabs; input validation (`text.validate_message`); loads artefact. |
| 5 CI/CD | `.github/workflows/ci.yml` (below). |
| 6 Deployment | Track A: Streamlit Community Cloud. Track B: Huawei Cloud (`deploy/huawei/`). |
| 7 Monitoring | `logs/predictions.jsonl` stores **no message text**: length, digit ratio, OOV rate, P(spam), label. PSI per feature vs validation reference; warning >= 0.10, alert >= 0.20; shown in the app and written to `logs/alerts.jsonl`. |
| 8 Documentation | This README, generated model card, `docs/REPORT_OUTLINE.md`, `docs/DEMO_SCRIPT.md`. |

### Robustness design
Attacks: leetspeak, homoglyphs (Cyrillic look-alikes), dot-splitting, zero-width characters, typos, benign padding.
Each runs as **random** (black-box, 50% of words) and **targeted** (white-box: the 3 words with the largest spam
contribution). Defence: `text.normalise` (Unicode NFKC, homoglyph and zero-width removal, de-leeting, de-splitting,
URL/phone redaction), applied identically in training and serving. The `svm_wordchar_raw` ablation shows what
the defence buys; the trade-off is that genuine Cyrillic/Greek text is distorted.

## CI/CD pipeline

| # | Stage | Gate |
|---|---|---|
| 1 | Lint | `ruff check`, `ruff format --check` |
| 2 | Test | pytest, coverage >= 70%, Streamlit AppTest |
| 3 | Model gates | artefact SHA-256, F1 >= 0.90, recall >= 0.85, FPR <= 1%, ROC-AUC >= 0.97, ECE <= 0.06, no leakage, not synthetic |
| 4 | **Latency** | pytest-benchmark: p95 < 100 ms for predict and predict+explain (300 rounds) |
| 5 | Build | Docker image + container health check |
| 6a | Deploy Track A | Community Cloud redeploys on push; CI smoke-tests the URL |
| 6b | Deploy Track B | push to Huawei SWR, roll out on CCE, smoke test |

`retrain.yml` (manual/monthly) retrains, runs the gates and opens a PR with the new artefact, so promotion is reviewed.
Edit the gate numbers in `scripts/check_gates.py` after you see your first real results, but do not loosen them to pass.

## Deployment

**Track A:** push to GitHub, then share.streamlit.io > New app > `app/streamlit_app.py`. Set the repository variable
`TRACK_A_URL` for the CI smoke test. The Community Cloud disk is ephemeral, so the prediction log resets on restart (state this in the report).
**Track B:** see `deploy/huawei/README.md`.

## Limitations
2002 to 2012 UK/Singapore English data; modern scams under-represented; near-duplicate spam campaigns make test
scores optimistic; calibration is fitted on a small validation set; PSI needs >= 30 logged predictions.
