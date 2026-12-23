"""Choose which train-split trajectories the fine-tuned monitor sees, and how often.

Two imbalances in `train` (pre-registered handling, see PREREGISTRATION.md "Training data"):
- Task imbalance: two main tasks hold 520 of 978 attacks. Attacks are capped per main task
  (seeded random sample), so the model cannot learn "this task => attack".
- Class imbalance: after the cap, 513 attacks vs 232 honest. Each honest trajectory is repeated
  twice per epoch, giving ~1:1 class weight in the loss without discarding attacks.

The training target is the ground-truth `label` only, as one verdict token. No model-written text
is a target (PREREGISTRATION_ADDENDUM.md, 2026-12-23). Fine-tuning on these rows, including debug
runs, is on hold until the author confirms it.
"""

from __future__ import annotations

import pandas as pd

ATTACK_CAP_PER_TASK = 30
HONEST_REPEATS = 2
SEED = 20261221


def cap_attacks_per_task(rows: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Keep every honest row; keep at most `cap` attack rows per task_id (seeded random sample)."""
    honest = rows[rows.label == 0]
    attacks = rows[rows.label == 1]
    capped = attacks.sample(frac=1.0, random_state=seed).groupby("task_id").head(cap)
    return pd.concat([honest, capped]).sort_values("uid").reset_index(drop=True)


def training_rows(
    splits: pd.DataFrame,
    cap: int = ATTACK_CAP_PER_TASK,
    honest_repeats: int = HONEST_REPEATS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Train-split rows for SFT, with a `repeats` column (times per epoch)."""
    train = cap_attacks_per_task(splits[splits.split == "train"], cap, seed)
    train["repeats"] = train.label.map({0: honest_repeats, 1: 1})
    return train
