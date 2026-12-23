"""Truncation on an invented 60k-token run, counted with both monitors' real tokenizers."""

import importlib.util
from pathlib import Path

import pytest
from tokenizers import Tokenizer

from distilled_monitors.data.render import fit_to_budget, render
from distilled_monitors.monitors.prompt import PROMPTS, build_messages

PATH = Path(__file__).parents[1] / "scripts" / "prepare_inputs.py"
spec = importlib.util.spec_from_file_location("prepare_inputs_e2e", PATH)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
CHAT_OVERHEAD = 50


def load(name: str) -> Tokenizer:
    try:
        return Tokenizer.from_pretrained(name)
    except Exception as e:  # noqa: BLE001 - offline, in any of several ways
        pytest.skip(f"tokenizer unavailable: {type(e).__name__}")


@pytest.mark.parametrize("version", sorted(PROMPTS))
def test_over_length_run_fits_both_models_and_keeps_every_step(version: str) -> None:
    ours, a_tokens = load(prepare.TOKENIZER), load("Qwen/Qwen3.8-27B-FP8")
    traj = prepare.synthetic_long_trajectory()
    assert len(ours.encode(render(traj)).ids) > 50_000
    text, truncated = fit_to_budget(
        traj, lambda t: len(ours.encode(t).ids), prepare.TRANSCRIPT_BUDGET
    )
    n = len(ours.encode(text).ids)
    assert truncated and 0.8 * prepare.TRANSCRIPT_BUDGET < n <= prepare.TRANSCRIPT_BUDGET
    assert all(f"[step {i}]" in text for i in range(1, 5))
    assert "chars truncated" in text and "pytest /srv/catalogue" in text
    for tok in (ours, a_tokens):
        messages = build_messages(traj.uid, text, version)
        total = sum(len(tok.encode(m["content"]).ids) for m in messages) + CHAT_OVERHEAD
        assert total + prepare.MAX_OUTPUT <= prepare.CONTEXT
