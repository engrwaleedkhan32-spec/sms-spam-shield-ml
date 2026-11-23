"""Synthetic SMS generator for offline demos and unit tests (NOT a substitute for UCI data)."""

from __future__ import annotations

import numpy as np
import pandas as pd

_HAM = [
    "ok see you at the {place} {time}",
    "can you call me when you get home",
    "thanks for dinner {name}, it was lovely",
    "i will be late, the {transport} is delayed again",
    "did you remember to buy {item}?",
    "happy birthday {name}! hope you have a great day",
    "lol that was so funny, tell me more later",
    "meeting moved to {time}, bring the {item} please",
    "where are you? we are waiting at the {place}",
    "your card ending {n4} was used for {amt} pounds at the {place}. call us if this was not you",
    "reminder: appointment tomorrow at {time}, reply if you need to change it",
    "i left my {item} at your house, can i pick it up on {day}",
]
_SPAM = [
    "WINNER!! You have won a {prize} pound prize. Call {phone} now to claim your reward",
    "Free entry in our weekly competition! Text WIN to {short} to enter. 18+ only",
    "URGENT! Your mobile number has been selected for a {prize} pound bonus. Call {phone} to claim",
    "Congratulations! You have been chosen to receive a free {gift}. Text CLAIM to {short}",
    "Get your free ringtone now! Reply {word} to {short}. Cost 50p per message",
    "Final notice: claim your cash prize at www.{site}.com before midnight. Call {phone}",
    "You are guaranteed a {prize} pound holiday voucher. Txt VOUCHER to {short} now",
]
_FILL = {
    "place": ["station", "cafe", "library", "gym", "office", "park", "cinema", "pub"],
    "time": ["at 5", "at 6.30", "tonight", "tomorrow", "at noon", "at 8pm", "after work"],
    "name": ["Sam", "Priya", "Omar", "Lena", "Jo", "Ahmed", "Maya", "Chris", "Ana", "Tom"],
    "transport": ["bus", "train", "tram", "metro"],
    "item": ["milk", "keys", "umbrella", "charger", "tickets", "laptop", "book"],
    "day": ["monday", "friday", "sunday", "saturday"],
    "gift": ["phone", "tv", "camera", "laptop", "voucher"],
    "word": ["TONE", "JOKE", "FUN", "WIN"],
    "site": ["prizes", "claimnow", "freestuff", "luckydraw"],
}


_FILLER = [
    "ok", "thanks", "later", "soon", "maybe", "sure", "cool", "yes", "no", "please",
    "today", "again", "home", "work", "lunch", "tonight", "really", "honestly", "anyway",
]  # fmt: skip


def make_synthetic_sms(n: int = 1200, seed: int = 0, spam_rate: float = 0.13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    def fill(template: str) -> str:
        values = {k: str(rng.choice(v)) for k, v in _FILL.items()}
        values.update(
            n4=str(rng.integers(1000, 9999)),
            amt=str(rng.integers(5, 400)),
            prize=str(rng.integers(100, 5000)),
            phone="0" + "".join(str(d) for d in rng.integers(0, 10, 10)),
            short=str(rng.integers(80000, 89999)),
        )
        return template.format(**values)

    def filler() -> str:
        return " ".join(str(w) for w in rng.choice(_FILLER, int(rng.integers(2, 5))))

    rows = []
    for _ in range(n):
        is_spam = rng.random() < spam_rate
        rows.append(
            ("spam", fill(str(rng.choice(_SPAM)))) if is_spam else ("ham", f"{fill(str(rng.choice(_HAM)))} {filler()}")
        )
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["y"] = (df["label"] == "spam").astype(int)
    return df
