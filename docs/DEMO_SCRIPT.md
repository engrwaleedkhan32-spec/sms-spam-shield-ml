# 10-minute demonstration script

| Time | Show | Say |
|---|---|---|
| 0:00 | Repo + README table | Scenario and the one number that matters: legitimate messages blocked <= 0.5%. |
| 1:00 | `docs/DATA_CARD.md` | Licence, size, biases, dedupe-before-split, leakage table. |
| 2:00 | `docs/MODEL_CARD.md` | Baseline vs SVM with CIs; calibration; threshold rule. |
| 3:30 | App > Predict | Legitimate example, spam example, then the **tricky bank alert** (shows the FP/FN trade-off). Point out inference time. |
| 5:00 | App > Explain | Word contributions; then **Robustness probe**: apply leetspeak/homoglyph to a spam and watch the decision hold. Mention the raw-model ablation numbers. |
| 6:30 | App > Model & monitoring | Metrics, robustness table, error slices. Click **Simulate drifted traffic**: PSI table turns red, alert banner appears; `logs/alerts.jsonl`. |
| 7:30 | GitHub Actions run | Six stages; open the latency job: p95 in ms vs 100 ms budget. Show a failing gate by lowering the budget locally if time allows. |
| 8:30 | Track A + Track B URLs | Same image, two environments; show `/_stcore/health` and the Huawei console. |
| 9:30 | Limitations | Dated data, language scope, human review. |

Rehearse once with the log cleared (`Clear prediction log`) so the drift demo starts from zero.
