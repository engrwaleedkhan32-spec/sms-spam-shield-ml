# Data card: UCI SMS Spam Collection

## Summary
- **Source:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip (UCI Machine Learning Repository, dataset 228)
- **Licence:** CC BY 4.0 (attribute Almeida, Gomez Hidalgo and Yamakami, 2011)
- **Raw messages:** 5,574; after removing 415 exact duplicates and 0 conflicting-label texts: **5,159** (642 spam, 4,517 ham, 12.4% spam)
- **File SHA-256:** `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`
- **Task:** binary classification, spam = positive class

## Splits (stratified, seed 42)
| split | messages | spam rate |
|---|---|---|
| train | 3,095 | 12.4% |
| validation | 1,032 | 12.5% |
| test | 1,032 | 12.4% |

Duplicates are removed **before** splitting so identical messages cannot appear in two splits.

## Leakage and shortcut checks
- Exact overlap train/val: 0; train/test: 0; val/test: 0
- Near-duplicate rate (same first 30 normalised characters as a training message): 4.2% of test messages. Spam campaigns are templated, so test scores are somewhat optimistic for genuinely novel campaigns.
- Message length alone gives ROC-AUC 0.872 on the training set: a known shortcut (spam is longer). The model must beat this trivial baseline to be useful.
- Vectorisers and calibrators are fitted on training/validation data only; the test set is used once for reporting.

## Provenance and known biases
- Compiled from four sources: the Grumbletext UK consumer-complaints site (spam), the NUS SMS Corpus (Singapore university volunteers, ham), a UK PhD thesis corpus (ham) and the SMS Spam Corpus v0.1 Big.
- **Geography and language:** UK and Singapore English only; no other languages or scripts.
- **Age:** collected roughly 2002 to 2012; modern spam (phishing links, delivery scams, crypto) is under-represented.
- **Class imbalance:** about 13% spam in the raw data, so accuracy is misleading; we report recall at a fixed ham-block rate.
- **Selection bias:** spam comes from user complaints; ham from volunteers who knew their messages would be published.
- **Personal data:** messages may contain names or numbers. The app never stores message text; training text is not redistributed beyond the UCI file.
