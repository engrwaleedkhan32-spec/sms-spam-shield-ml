# Report outline (6 to 8 pages)

Fill every number from `docs/MODEL_CARD.md`, `docs/DATA_CARD.md` and `reports/*.csv`. Do not retype by hand from memory.

| Page | Section | Content | Evidence |
|---|---|---|---|
| 1 | Problem and constraints | Operator scenario; cost asymmetry (blocked legitimate message vs missed spam); success criterion: recall at <= 0.5% ham blocked; latency budget p95 < 100 ms | one-paragraph framing, requirement table |
| 1.5 | Data | UCI SMS Spam Collection, CC BY 4.0, size, class balance, sources, biases, duplicate removal, splits | data card, split table |
| 0.5 | Leakage checks | dedupe before split, overlap = 0, near-duplicate rate, length-only AUC | leakage table |
| 1.5 | Modelling | features, baseline vs stronger models, tuning on validation, calibration, threshold rule; metrics with bootstrap CIs; model comparison | metrics table, reliability plot |
| 1.5 | Robustness (graduate element) | attack list, random vs targeted, ASR with Wilson CIs, effect of normalisation (ablation), trade-offs | robustness table, 1 chart |
| 0.5 | Error analysis | false positives / negatives, slice table, examples (no personal data), what to do about them | error slice table |
| 1 | Engineering | architecture diagram, repository layout, tests/coverage, CI/CD stages incl. latency gate and benchmark result | CI screenshot, coverage %, p95 numbers |
| 0.5 | Deployment | Track A and Track B evidence, URLs, costs | screenshots |
| 0.5 | Monitoring | what is logged (no text), PSI design, alert demo (simulated drift) | monitoring screenshot |
| 0.5 | Limitations and ethics | dated data, language scope, normalisation side-effects, human review of blocks | |

Tip: pick 3 to 4 figures only (reliability diagram, robustness bar chart, drift table, architecture).
