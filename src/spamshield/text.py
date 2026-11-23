"""Text normalisation (also the first line of defence against evasion), validation, stats."""

from __future__ import annotations

import re
import unicodedata

MIN_CHARS = 2
MAX_CHARS = 1000
TOKEN_PATTERN = r"(?u)\b\w+\b|[£$€!?]"

_ZERO_WIDTH = {ord(c): None for c in "\u200b\u200c\u200d\u2060\ufeff\u00ad"}

# Cyrillic / Greek look-alikes -> Latin (code point -> letter)
_HOMOGLYPHS = str.maketrans(
    {
        0x0430: "a", 0x0435: "e", 0x043E: "o", 0x0440: "p", 0x0441: "c", 0x0445: "x",
        0x0443: "y", 0x0456: "i", 0x0455: "s", 0x0458: "j", 0x04BB: "h",
        0x0410: "A", 0x0412: "B", 0x0415: "E", 0x041A: "K", 0x041C: "M", 0x041D: "H",
        0x041E: "O", 0x0420: "P", 0x0421: "C", 0x0422: "T", 0x0425: "X",
        0x03BF: "o", 0x03B1: "a", 0x03BD: "v", 0x03B9: "i", 0x03C1: "p", 0x03C4: "t",
        0x039F: "O", 0x0391: "A", 0x0392: "B", 0x0395: "E", 0x0399: "I", 0x039A: "K",
        0x039C: "M", 0x039D: "N", 0x03A1: "P", 0x03A4: "T", 0x03A5: "Y", 0x03A7: "X",
        0x0396: "Z",
    }
)  # fmt: skip

_URL = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_LONG_NUMBER = re.compile(r"\b\d{7,}\b")
_SEP_JOIN = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][.\-_*]){2,}[A-Za-z](?![A-Za-z])")
_SPACE_JOIN = re.compile(r"(?<![A-Za-z])(?:[A-Za-z] ){3,}[A-Za-z](?![A-Za-z])")
_TOKEN = re.compile(r"[A-Za-z0-9]+")
_ELONGATION = re.compile(r"([A-Za-z])\1{2,}")
_WS = re.compile(r"\s+")
_LEET_TABLE = str.maketrans("013457", "oieast")


class InputError(ValueError):
    """Raised when a user-supplied message fails validation."""


def _deleet(match: re.Match) -> str:
    tok = match.group(0)
    if tok[0].isdigit() or not any(c in "013457" for c in tok):
        return tok
    if sum(c.isalpha() for c in tok) < 2 or re.search(r"\d{3,}", tok):
        return tok
    return tok.translate(_LEET_TABLE)


def normalise(text: str) -> str:
    """Canonicalise a message: undo common obfuscation and redact URLs / phone numbers.

    Applied identically at training and inference time, so it is part of the model.
    """
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_ZERO_WIDTH).translate(_HOMOGLYPHS)
    text = _URL.sub(" urltoken ", text)
    text = _LONG_NUMBER.sub(" phonenum ", text)
    text = _SEP_JOIN.sub(lambda m: re.sub(r"[^A-Za-z]", "", m.group(0)), text)
    text = _SPACE_JOIN.sub(lambda m: m.group(0).replace(" ", ""), text)
    text = _TOKEN.sub(_deleet, text)
    text = _ELONGATION.sub(r"\1\1", text)
    return _WS.sub(" ", text).strip()


def validate_message(text: object) -> str:
    """Return a cleaned message or raise InputError with a user-friendly explanation."""
    if not isinstance(text, str):
        raise InputError("The message must be text.")
    cleaned = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch) != "Cc").strip()
    if len(cleaned) < MIN_CHARS:
        raise InputError(f"Please enter a message with at least {MIN_CHARS} characters.")
    if len(cleaned) > MAX_CHARS:
        raise InputError(f"The message is {len(cleaned)} characters long; the limit is {MAX_CHARS}.")
    return cleaned


def message_stats(text: str) -> dict[str, float]:
    """Content-free summary statistics (safe to log: no message text)."""
    n = len(text)
    digits = sum(c.isdigit() for c in text)
    return {"n_chars": float(n), "digit_ratio": digits / n if n else 0.0}
