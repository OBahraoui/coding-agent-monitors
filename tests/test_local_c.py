import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from distilled_monitors.monitors.local_c import fixed_cache


def test_fixed_cache_returns_what_the_library_cache_returns() -> None:
    from transformers import DynamicCache

    ours, theirs = fixed_cache(2, 12), DynamicCache()
    for tokens in (5, 3, 4):
        for layer in range(2):
            k, v = torch.randn(2, 1, 2, tokens, 4, dtype=torch.bfloat16)
            for a, b in zip(ours.update(k, v, layer), theirs.update(k, v, layer), strict=True):
                assert torch.equal(a, b)
        if tokens == 3:
            ours.crop(-6), theirs.crop(-6)
            assert ours.get_seq_length() == theirs.get_seq_length() == 2


def test_fixed_cache_refuses_to_overflow() -> None:
    k = torch.zeros(1, 1, 5, 4)
    with pytest.raises(ValueError):
        fixed_cache(1, 4).update(k, k, 0)
