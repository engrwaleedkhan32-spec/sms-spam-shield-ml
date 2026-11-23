"""Adversarial text-perturbation tests (graduate element: robustness)."""

from __future__ import annotations

import re

import numpy as np

from spamshield import config
from spamshield.metrics import wilson_interval

ATTACKS = ("leetspeak", "homoglyph", "dot_split", "zero_width", "typo", "pad_benign")
_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
_HOMOGLYPH = {
    "a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440",
    "c": "\u0441", "x": "\u0445", "y": "\u0443", "i": "\u0456",
}  # fmt: skip
PAD = " Thanks, see you at home tomorrow, love you lots"
_WORD = re.compile(r"[A-Za-z]{3,}")


def _mutate_word(word: str, attack: str, rng: np.random.Generator) -> str:
    if attack == "leetspeak":
        return "".join(_LEET.get(c.lower(), c) for c in word)
    if attack == "homoglyph":
        return "".join(_HOMOGLYPH.get(c, c) for c in word)
    if attack == "dot_split":
        return ".".join(word)
    if attack == "zero_width":
        return "\u200b".join(word)
    if attack == "typo" and len(word) >= 4:
        i = int(rng.integers(1, len(word) - 1))
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    return word


def spam_target_words(model, text: str, k: int = 3) -> list[str]:
    """White-box attacker: the k words that push the model hardest towards 'spam'."""
    feats = model.explain(text, top_k=25, kind="word")["features"]
    targets: list[str] = []
    for f in sorted(feats, key=lambda f: -f["contribution"]):
        if f["contribution"] <= 0:
            break
        for w in f["feature"].split():
            if w.isalpha() and len(w) >= 3 and w not in targets:
                targets.append(w)
    return targets[:k]


def perturb_text(
    text: str,
    attack: str,
    mode: str = "random",
    model=None,
    targets: list[str] | None = None,
    seed: int = 0,
    rate: float = 0.5,
    k: int = 3,
) -> str:
    """Perturb `text`. mode='random' (black-box) or 'targeted' (uses model-guided targets)."""
    if attack == "pad_benign":
        return text + PAD
    rng = np.random.default_rng(seed)
    matches = list(_WORD.finditer(text))
    if not matches:
        return text
    if mode == "targeted":
        if targets is None:
            targets = spam_target_words(model, text, k)
        chosen = {i for i, m in enumerate(matches) if m.group(0).lower() in targets}
    else:
        chosen = {i for i in range(len(matches)) if rng.random() < rate}
        if not chosen:
            chosen = {int(rng.integers(0, len(matches)))}
    out, last = [], 0
    for i, m in enumerate(matches):
        out.append(text[last : m.start()])
        out.append(_mutate_word(m.group(0), attack, rng) if i in chosen else m.group(0))
        last = m.end()
    out.append(text[last:])
    return "".join(out)


def evaluate_robustness(
    model, spam_texts: list[str], seed: int = config.SEED, rate: float = 0.5, k: int = 3
) -> list[dict]:
    """Attack success rate = share of correctly detected spam that evades after perturbation."""
    base = model.predict_proba(spam_texts) >= model.threshold
    n_detected = int(base.sum())
    targets = [spam_target_words(model, t, k) for t in spam_texts]
    rows = []
    for attack in ATTACKS:
        modes = ("append",) if attack == "pad_benign" else ("random", "targeted")
        for mode in modes:
            adv = [
                perturb_text(t, attack, mode, targets=targets[i], seed=seed + i, rate=rate, k=k)
                for i, t in enumerate(spam_texts)
            ]
            pred = model.predict_proba(adv) >= model.threshold
            evaded = int((base & ~pred).sum())
            lo, hi = wilson_interval(evaded, n_detected)
            rows.append(
                {
                    "attack": attack,
                    "mode": mode,
                    "recall_clean": float(base.mean()) if len(base) else 0.0,
                    "recall_attacked": float(pred.mean()) if len(pred) else 0.0,
                    "attack_success_rate": evaded / n_detected if n_detected else 0.0,
                    "asr_ci": [lo, hi],
                    "n_detected_clean": n_detected,
                }
            )
    return rows
