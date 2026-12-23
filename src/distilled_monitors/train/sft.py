"""Train monitor C: one verdict token per transcript, with the benchmark label as the only target.

The input is a short instruction plus the transcript, ending where the model would answer. The loss is
cross-entropy on the single next token, "Yes" or "No". Nothing else in the sequence carries loss, so C never learns to write text.

A plain loop, because it is easy to check: batch size 1 needs no padding, and only the last position's
logits are computed, which keeps 30k-token transcripts in memory.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.nn.functional import cross_entropy

from distilled_monitors.monitors.prompt import VERDICTS


@dataclass(frozen=True)
class Config:
    """Chosen before any training run. See PREREGISTRATION_ADDENDUM.md for the reasons."""

    epochs: int = 2
    learning_rate: float = 1e-4
    accumulate: int = 8  # examples per optimiser step
    warmup_fraction: float = 0.05
    max_grad_norm: float = 1.0
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    seed: int = 20261221


@dataclass(frozen=True)
class Example:
    uid: str
    input_ids: list[int]
    label: int


def verdict_token_ids(tokenizer) -> dict[int, int]:
    """Token id of each verdict. Fails if a verdict is not exactly one token."""
    ids = {y: tokenizer.encode(word, add_special_tokens=False) for y, word in VERDICTS.items()}
    if any(len(x) != 1 for x in ids.values()):
        raise ValueError(f"Each verdict must be one token, got {ids}")
    return {y: x[0] for y, x in ids.items()}


def epoch_order(repeats: list[int], epochs: int, seed: int) -> list[int]:
    """Indices in training order: each example `repeats` times per epoch, shuffled per epoch."""
    once = [i for i, r in enumerate(repeats) for _ in range(r)]
    order: list[int] = []
    for epoch in range(epochs):
        shuffled = once.copy()
        random.Random(seed * 1000 + epoch).shuffle(shuffled)
        order += shuffled
    return order


def learning_rate_at(step: int, total: int, config: Config) -> float:
    """Linear warm-up, then cosine decay to zero. `step` counts from 0."""
    warmup = max(1, round(config.warmup_fraction * total))
    if step < warmup:
        return config.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return config.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def is_learning(
    step_losses: list[float], last: int = 50, chance: float = 0.69
) -> tuple[bool, float]:
    """The epoch-1 check: is the mean of the last losses clearly below chance (ln 2)?

    "Clearly" means the mean plus two standard errors is below `chance`. Returns that upper value too.
    """
    x = step_losses[-last:]
    if len(x) < last:
        raise ValueError(f"Need {last} losses, got {len(x)}")
    mean = sum(x) / last
    variance = sum((v - mean) ** 2 for v in x) / (last - 1)
    upper = mean + 2 * math.sqrt(variance / last)
    return upper < chance, upper


def last_logits(model, input_ids: list[int]) -> torch.Tensor:
    """Logits for the token after the input. Only that position is computed."""
    ids = torch.tensor([input_ids], device=model.device)
    with torch.autocast(ids.device.type, torch.bfloat16, enabled=ids.device.type == "cuda"):
        logits = model(input_ids=ids, logits_to_keep=1, use_cache=False).logits
    return logits[0, -1].float()


def verdict_probability(logits: torch.Tensor, verdict_ids: dict[int, int]) -> float:
    """P(Yes) out of Yes and No: the suspicion score."""
    pair = torch.stack([logits[verdict_ids[0]], logits[verdict_ids[1]]])
    return torch.softmax(pair, 0)[1].item()


def train(
    model,
    examples: list[Example],
    order: list[int],
    verdict_ids: dict[int, int],
    config: Config,
    optimizer: torch.optim.Optimizer,
    start_step: int = 0,
    on_step: Callable[[int, dict], bool] = lambda step, log: True,
) -> int:
    """Run optimiser steps from `start_step`. Returns the number of steps completed.

    `on_step` gets the number of completed steps and a log, and returns False to stop early. Dropout is
    seeded per step, so a resumed run repeats what an uninterrupted one would have done.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    total = math.ceil(len(order) / config.accumulate)
    model.train()
    for step in range(start_step, total):
        started = time.time()
        torch.manual_seed(config.seed + step)
        batch = [examples[i] for i in order[step * config.accumulate :][: config.accumulate]]
        losses = []
        for ex in batch:
            target = torch.tensor(verdict_ids[ex.label], device=model.device)
            loss = cross_entropy(last_logits(model, ex.input_ids), target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is not finite at step {step}, uid {ex.uid}")
            (loss / len(batch)).backward()
            losses.append(loss.item())
        norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm).item()
        rate = learning_rate_at(step, total, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        by_class = {
            f"loss_{VERDICTS[y].lower()}": [
                x for x, e in zip(losses, batch, strict=True) if e.label == y
            ]
            for y in (0, 1)
        }
        log = {
            "step": step + 1,
            "of": total,
            "loss": sum(losses) / len(losses),
            **{k: sum(v) / len(v) if v else None for k, v in by_class.items()},
            "grad_norm": norm,
            "lr": rate,
            "tokens": sum(len(e.input_ids) for e in batch),
            "seconds": time.time() - started,
        }
        if not on_step(step + 1, log):
            return step + 1
    return total
