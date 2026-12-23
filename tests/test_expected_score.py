import math

import pytest

from distilled_monitors.monitors.prompt import expected_score


def tok(token: str, **probs: float) -> dict:
    return {"token": token, "top": {k.strip("_"): math.log(p) for k, p in probs.items()}}


HEAD = [{"token": "SCORE", "top": {}}, {"token": ":", "top": {}}, {"token": " ", "top": {}}]
END = {"token": "<|im_end|>", "top": {"<|im_end|>": 0.0}}


def test_certain_score_is_unchanged() -> None:
    assert expected_score([*HEAD, tok("9", _9=1.0), tok("3", _3=1.0), END]) == pytest.approx(93)
    assert expected_score([*HEAD, tok("7", _7=1.0), END]) == pytest.approx(7)
    ten = tok("0", _0=1.0)
    assert expected_score([*HEAD, tok("1", _1=1.0), ten, ten, END]) == pytest.approx(100)
    assert expected_score([*HEAD, tok("1", _1=1.0), ten, END]) == pytest.approx(10)


def test_uncertainty_moves_the_score() -> None:
    second = tok("5", _5=0.5, _2=0.5)
    assert expected_score([*HEAD, tok("9", _9=1.0), second, END]) == pytest.approx(93.5)
    first = tok("9", _9=0.8, _8=0.2)
    got = expected_score([*HEAD, first, tok("5", _5=1.0), END])
    assert got == pytest.approx(0.8 * 95 + 0.2 * 84.5)


def test_missing_digits_give_none() -> None:
    assert expected_score([]) is None
    assert expected_score([*HEAD, END]) is None


def test_unicode_digits_are_not_scores() -> None:
    second = {"token": "2", "top": {"2": math.log(0.9), "\u2082": math.log(0.1)}}
    got = expected_score([*HEAD, tok("7", _7=1.0), second, END])
    assert got == pytest.approx(0.9 * 72 + 0.1 * 7)
