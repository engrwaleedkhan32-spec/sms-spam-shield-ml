# Model card: SMS Spam Shield ML v2

## Model details
- **Selected variant:** `svm_wordchar` (TF-IDF features + linear SVM), hyper-parameter 1.0, Platt-scaled probabilities, input normalisation (de-obfuscation, URL/phone redaction)
- **Decision rule:** block when P(spam) >= **0.300**, the lowest threshold whose validation ham-block rate is <= 0.5%
- **Trained:** 2027-01-01T03:50:32+00:00 | git `5ccb11828d00` | scikit-learn 1.5.2 | Python 3.12.16
- **Artefact integrity:** SHA-256 `fee17089c168d7772b5d3e8ef887a569acdcf5d44dc81e9a8b9c2061c7fde173`

## Intended use
Pre-filtering of English SMS for a telecom operator, with a human-reviewable explanation of each decision.
**Out of scope:** non-English text, MMS/RCS, automated account actions, or use as the only fraud control.

## Test performance (n = 1032, spam is the positive class)
| metric | value |
|---|---|
| Spam recall | 96.1% (95% CI 92.2% to 99.2%) |
| Spam precision | 98.4% (95% CI 95.9% to 100.0%) |
| F1 | 0.972 (95% CI 0.949 to 0.991) |
| **Legitimate messages blocked (FPR)** | 0.2% (95% CI 0.0% to 0.6%) |
| ROC-AUC | 1.000 (95% CI 0.999 to 1.000) |
| PR-AUC | 0.997 (95% CI 0.992 to 1.000) |
| Brier score | 0.007 (95% CI 0.004 to 0.011) |
| Expected calibration error | 0.013 (95% CI 0.010 to 0.019) |

### Model comparison (test set)
| variant | F1 | recall | FPR | ROC-AUC | ECE |
|---|---|---|---|---|---|
| nb_word (baseline) | 0.949 | 0.945 | 0.0066 | 0.988 | 0.005 |
| svm_word | 0.955 | 0.922 | 0.0011 | 0.998 | 0.016 |
| svm_wordchar | 0.972 | 0.961 | 0.0022 | 1.000 | 0.013 |
| svm_wordchar_raw (ablation) | 0.968 | 0.953 | 0.0022 | 0.998 | 0.012 |

## Robustness to adversarial text perturbation
Attack success rate (ASR) = share of correctly detected spam that evades after perturbation (Wilson 95% CI). "random" mutates words at random (black-box); "targeted" mutates the 3 words with the largest spam contribution (white-box).

| attack | mode | recall under attack | ASR |
|---|---|---|---|
| leetspeak | random | 96.1% | 0.0% (0.0% to 3.0%) |
| leetspeak | targeted | 94.5% | 1.6% (0.4% to 5.7%) |
| homoglyph | random | 96.1% | 0.0% (0.0% to 3.0%) |
| homoglyph | targeted | 96.1% | 0.0% (0.0% to 3.0%) |
| dot_split | random | 96.1% | 0.0% (0.0% to 3.0%) |
| dot_split | targeted | 96.1% | 0.0% (0.0% to 3.0%) |
| zero_width | random | 96.1% | 0.0% (0.0% to 3.0%) |
| zero_width | targeted | 96.1% | 0.0% (0.0% to 3.0%) |
| typo | random | 90.6% | 5.7% (2.8% to 11.3%) |
| typo | targeted | 92.2% | 4.1% (1.7% to 9.2%) |
| pad_benign | append | 89.1% | 7.3% (3.9% to 13.3%) |

## Error analysis
2 legitimate messages blocked and 5 spam messages missed on the test set.

| slice | messages | spam recall | ham blocked |
|---|---|---|---|
| length <= 40 chars | 336 | 100.0% | 0.3% |
| length 41-100 chars | 386 | 90.9% | 0.3% |
| length 101-160 chars | 262 | 96.3% | 0.0% |
| length > 160 chars | 48 | 100.0% | 0.0% |
| contains URL | 14 | 100.0% | n/a |
| contains 5+ digit number | 101 | 99.0% | n/a |
| mostly upper case | 25 | 100.0% | 0.0% |

## Limitations and risks
- Trained on 2002 to 2012 UK/Singapore English; expect degradation on modern scams, other languages and slang.
- Normalisation maps Cyrillic/Greek look-alikes to Latin letters, so genuine Cyrillic/Greek text is distorted.
- Blocking legitimate messages (e.g. bank alerts, delivery codes) is the costly error; monitor FPR with human review samples.
- Intervals are bootstrap estimates on a small test set and do not cover distribution shift.

## Monitoring
Predictions are logged without message text. Population Stability Index is computed on length, digit ratio, out-of-vocabulary rate and spam probability against validation data (warning >= 0.10, alert >= 0.20).
