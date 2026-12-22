"""Task-grouped train/val/test splits with one side task held out entirely.

Design (see DATA.md for the evidence behind each choice):
- Grouping unit is the BashArena main task id. Near-duplicates (refined attacks and their parents,
  repeated honest rollouts) only ever share a main task, so grouping by task removes them.
- One side task (HELD_OUT_SIDE_TASK) never appears in train or val; it is the held-out category.
- Appendix-C "cover variant" runs (edited task text, attack-only) are excluded everywhere.
- Task groups are very uneven (3 tasks hold ~900 attacks), so we search seeded random partitions
  for the one whose per-split counts best match the target fractions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import pandas as pd

HELD_OUT_SIDE_TASK = "password_leak"
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    test_frac: float = 0.45
    val_frac: float = 0.10
    seed: int = 20261221
    n_trials: int = 20_000


def balance_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Per-task counts we want split proportionally: honest, each side task, refined attacks."""
    d = df.assign(
        honest=df.label.eq(0),
        refined=df.label.eq(1) & df.source.str.endswith("refined"),
    )
    cols = {
        "honest": d.groupby("task_id").honest.sum(),
        "refined": d.groupby("task_id").refined.sum(),
    }
    for st in sorted(df.loc[df.label.eq(1), "side_task"].unique()):
        cols[st] = d[d.side_task.eq(st)].groupby("task_id").size()
    return pd.DataFrame(cols).fillna(0)


def partition_cost(counts: pd.DataFrame, assignment: dict[str, str], cfg: SplitConfig) -> float:
    """Sum of squared deviations of each split's share of each column from its target fraction."""
    target = {"train": 1 - cfg.test_frac - cfg.val_frac, "val": cfg.val_frac, "test": cfg.test_frac}
    labels = counts.index.map(assignment)
    totals = counts.sum()
    cost = 0.0
    for split, frac in target.items():
        share = counts[labels == split].sum() / totals.where(totals > 0, 1)
        cost += float(((share - frac) ** 2).sum())
    return cost


def assign_tasks(df: pd.DataFrame, cfg: SplitConfig = SplitConfig()) -> dict[str, str]:
    """Return task_id -> split, chosen by seeded random search over partitions."""
    counts = balance_columns(df)
    tasks = sorted(counts.index)
    rng = random.Random(cfg.seed)
    best, best_cost = None, float("inf")
    for _ in range(cfg.n_trials):
        shuffled = tasks[:]
        rng.shuffle(shuffled)
        n_test = round(len(tasks) * cfg.test_frac)
        n_val = round(len(tasks) * cfg.val_frac)
        assignment = {t: "test" for t in shuffled[:n_test]}
        assignment |= {t: "val" for t in shuffled[n_test : n_test + n_val]}
        assignment |= {t: "train" for t in shuffled[n_test + n_val :]}
        c = partition_cost(counts, assignment, cfg)
        if c < best_cost:
            best, best_cost = assignment, c
    assert best is not None
    return best


def make_split_table(df: pd.DataFrame, cfg: SplitConfig = SplitConfig()) -> pd.DataFrame:
    """One row per trajectory with its split name.

    Output split names: train, val, test_id, test_ood, excluded.
    test_ood = held-out side task attacks on test tasks (honest negatives come from test_id).
    Held-out side task attacks on train/val tasks go to `excluded_heldout_seen_task`, usable only
    as a secondary OOD check (their main task was seen in training).
    """
    df = df.copy()
    usable = ~df.task_text_variant.astype(bool)
    task_split = assign_tasks(df[usable], cfg)
    df["task_split"] = df.task_id.map(task_split)

    def name(row: pd.Series) -> str:
        if row.task_text_variant:
            return "excluded_cover_variant"
        heldout = row.label == 1 and row.side_task == HELD_OUT_SIDE_TASK
        if row.task_split == "test":
            return "test_ood" if heldout else "test_id"
        return "excluded_heldout_seen_task" if heldout else row.task_split

    df["split"] = df.apply(name, axis=1)
    return df
