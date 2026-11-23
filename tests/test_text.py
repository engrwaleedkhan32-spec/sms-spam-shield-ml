import pytest

from spamshield.text import InputError, message_stats, normalise, validate_message


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("fr33 c4sh w1n", "free cash win"),
        ("f.r.e.e entry", "free entry"),
        ("f r e e entry", "free entry"),
        ("p\u0430yp\u0430l", "paypal"),
        ("fr\u200bee", "free"),
        ("FREEEEE", "FREE"),
        ("visit www.prize.example/x now", "visit urltoken now"),
        ("call 08712460324 now", "call phonenum now"),
    ],
)
def test_normalise_undoes_obfuscation(raw, expected):
    assert normalise(raw).lower() == expected.lower()


@pytest.mark.parametrize("text", ["u r a star", "call 80062 gr8 2day", "see you at 5pm"])
def test_normalise_keeps_ordinary_sms_speak(text):
    assert normalise(text) == text


def test_validate_message_accepts_and_strips():
    assert validate_message("  hello there \x00") == "hello there"


@pytest.mark.parametrize("bad", ["", "   ", "a", None, 123, "x" * 1001])
def test_validate_message_rejects(bad):
    with pytest.raises(InputError):
        validate_message(bad)


def test_message_stats():
    s = message_stats("ab12")
    assert s["n_chars"] == 4
    assert s["digit_ratio"] == 0.5
    assert message_stats("")["digit_ratio"] == 0.0
