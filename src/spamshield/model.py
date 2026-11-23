"""Model variants (baseline + stronger models), calibration, thresholding and explanations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from spamshield import config
from spamshield.metrics import pick_threshold
from spamshield.text import TOKEN_PATTERN, normalise

VARIANTS: dict[str, dict] = {
    "nb_word": {"features": "word", "clf": "nb", "normalise": True, "baseline": True},
    "svm_word": {"features": "word", "clf": "svm", "normalise": True},
    "svm_wordchar": {"features": "wordchar", "clf": "svm", "normalise": True},
    # ablation: same as svm_wordchar but without the normalisation defence
    "svm_wordchar_raw": {"features": "wordchar", "clf": "svm", "normalise": False, "ablation": True},
}
HYPERPARAMETERS = {"nb": (0.03, 0.1, 0.3, 1.0), "svm": (0.1, 0.3, 1.0, 3.0)}


def build_features(kind: str) -> FeatureUnion:
    parts = [
        (
            "word",
            TfidfVectorizer(
                lowercase=True,
                token_pattern=TOKEN_PATTERN,
                ngram_range=(1, 2),
                sublinear_tf=True,
            ),
        )
    ]
    if kind == "wordchar":
        parts.append(
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
            )
        )
    return FeatureUnion(parts)


def _make_classifier(kind: str, hyperparameter: float, seed: int):
    if kind == "nb":
        return MultinomialNB(alpha=hyperparameter)
    return LinearSVC(C=hyperparameter, dual="auto", max_iter=10000, random_state=seed)


def _raw_scores(clf, X) -> np.ndarray:
    if hasattr(clf, "decision_function"):
        return np.asarray(clf.decision_function(X)).ravel()
    log_proba = clf.predict_log_proba(X)
    return log_proba[:, 1] - log_proba[:, 0]


@dataclass
class SpamShieldModel:
    """Self-contained, picklable model: normaliser + TF-IDF + linear classifier + calibrator."""

    variant: str
    features: FeatureUnion
    clf: Any
    calibrator: LogisticRegression
    threshold: float
    normalise: bool = True
    hyperparameter: float = 0.0
    feature_kinds: np.ndarray = field(default_factory=lambda: np.array([]))
    feature_labels: np.ndarray = field(default_factory=lambda: np.array([]))
    word_vocab: frozenset = field(default_factory=frozenset)

    # ----- prediction -----
    def _prep(self, texts) -> list[str]:
        return [normalise(t) if self.normalise else t for t in texts]

    def raw_scores(self, texts) -> np.ndarray:
        return _raw_scores(self.clf, self.features.transform(self._prep(texts)))

    def predict_proba(self, texts) -> np.ndarray:
        scores = self.raw_scores(texts)
        return self.calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts) >= self.threshold).astype(int)

    @property
    def has_char_features(self) -> bool:
        return bool((self.feature_kinds == "char").any())

    # ----- explanation (exact for linear models: contribution = tf-idf value x weight) -----
    def _weights(self) -> tuple[np.ndarray, float]:
        if isinstance(self.clf, MultinomialNB):
            w = self.clf.feature_log_prob_[1] - self.clf.feature_log_prob_[0]
            b = self.clf.class_log_prior_[1] - self.clf.class_log_prior_[0]
            return np.asarray(w), float(b)
        return np.asarray(self.clf.coef_).ravel(), float(np.asarray(self.clf.intercept_).ravel()[0])

    def explain_kinds(self, text: str, top_k: int = 8, kinds=("word", "char")) -> dict:
        """Top-k feature contributions per kind. Positive = pushes towards spam."""
        X = self.features.transform(self._prep([text])).tocsr()
        w, bias = self._weights()
        idx, contrib = X.indices, X.data * w[X.indices]
        result: dict = {"bias": bias, "score": float(contrib.sum() + bias)}
        for kind in kinds:
            sel = np.arange(len(idx)) if kind is None else np.flatnonzero(self.feature_kinds[idx] == kind)
            sel = sel[np.argsort(-np.abs(contrib[sel]))][:top_k]
            result[kind] = [
                {
                    "feature": str(self.feature_labels[idx[j]]),
                    "kind": str(self.feature_kinds[idx[j]]),
                    "contribution": float(contrib[j]),
                }
                for j in sel
            ]
        return result

    def explain(self, text: str, top_k: int = 8, kind: str | None = "word") -> dict:
        out = self.explain_kinds(text, top_k, (kind,))
        return {"bias": out["bias"], "score": out["score"], "features": out[kind]}

    # ----- drift helper -----
    def oov_rate(self, text: str) -> float:
        prepared = normalise(text) if self.normalise else text
        tokens = re.findall(r"(?u)\b\w+\b", prepared.lower())
        if not tokens:
            return 0.0
        return sum(t not in self.word_vocab for t in tokens) / len(tokens)


def fit_variant(
    name: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    seed: int = config.SEED,
    max_fpr: float = config.MAX_FPR,
) -> SpamShieldModel:
    """Fit on train, tune the hyper-parameter on validation, calibrate and set the threshold."""
    spec = VARIANTS[name]
    prep = normalise if spec["normalise"] else (lambda t: t)
    train_text = [prep(t) for t in train["text"]]
    val_text = [prep(t) for t in val["text"]]
    y_train, y_val = train["y"].to_numpy(), val["y"].to_numpy()

    features = build_features(spec["features"])
    X_train = features.fit_transform(train_text)
    X_val = features.transform(val_text)

    best = None
    for hp in HYPERPARAMETERS[spec["clf"]]:
        clf = _make_classifier(spec["clf"], hp, seed).fit(X_train, y_train)
        ap = average_precision_score(y_val, _raw_scores(clf, X_val))
        if best is None or ap > best[0]:
            best = (ap, hp, clf)
    _, hp, clf = best

    val_scores = _raw_scores(clf, X_val)
    calibrator = LogisticRegression(C=1.0).fit(val_scores.reshape(-1, 1), y_val)
    p_val = calibrator.predict_proba(val_scores.reshape(-1, 1))[:, 1]
    threshold = pick_threshold(y_val, p_val, max_fpr)

    names = features.get_feature_names_out()
    word_vec = features.transformer_list[0][1]
    return SpamShieldModel(
        variant=name,
        features=features,
        clf=clf,
        calibrator=calibrator,
        threshold=threshold,
        normalise=spec["normalise"],
        hyperparameter=float(hp),
        feature_kinds=np.array([n.partition("__")[0] for n in names]),
        feature_labels=np.array([n.partition("__")[2] for n in names]),
        word_vocab=frozenset(k for k in word_vec.vocabulary_ if " " not in k),
    )
