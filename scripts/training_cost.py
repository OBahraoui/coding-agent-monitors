"""Project the full training run and the rest of the budget from the debug run. Local and free.

Usage: uv run python scripts/training_cost.py
Writes results/training/debug_summary.csv and results/training/budget.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from modal_train import USD_PER_HOUR
from sklearn.metrics import roc_auc_score

from distilled_monitors.train.sft import Config, epoch_order

INPUTS = Path("data/modal_inputs")
DEBUG = Path("data/training/c_debug")
OUT = Path("results/training")
PILOT = Path("results/pilot/pilot_val20_projection.csv")
SPENT = 5.08  # Modal billing report, 2026-12-23, after the debug run
STORAGE_MONTH = 3.31  # list price for a whole month, see results/costs.md
CAP = 28.0
MAX_TRANSCRIPT, PROMPT_C = 28_500, 300  # tokens


def step_sizes(run: str) -> np.ndarray:
    """Per optimiser step: total tokens, and total squared tokens (attention cost)."""
    rows = [json.loads(x) for x in (INPUTS / f"{run}.jsonl").open()]
    c = Config()
    order = epoch_order([r["repeats"] for r in rows], c.epochs, c.seed)
    t = np.array([rows[i]["prompt_tokens"] for i in order], float)
    steps = [t[i : i + c.accumulate] for i in range(0, len(t), c.accumulate)]
    return np.array([[s.sum(), (s**2).sum()] for s in steps])


def usd(seconds: float) -> float:
    return seconds / 3600 * USD_PER_HOUR


def main() -> None:
    d = json.loads(max(DEBUG.glob("seed0_*.json")).read_text())
    y, before, after = (np.array(d[k]) for k in ("labels", "before", "after"))
    seconds = np.array([x["seconds"] for x in d["logs"]])
    fit, *_ = np.linalg.lstsq(step_sizes("c_debug"), seconds, rcond=None)
    full = step_sizes("c_full")
    full_s = float((full @ fit).sum())
    score_speed = d["score_tokens"] / d["score_s"]

    summary = {
        "train_tokens_per_s": d["train_tokens"] / d["train_s"],
        "score_tokens_per_s": score_speed,
        "peak_gb": d["peak_gb"],
        "resume_step_ok": d["resume_step_ok"],
        "resume_max_score_change": d["resume_max_score_change"],
        "train_auroc_before": roc_auc_score(y, before),
        "train_auroc_after": roc_auc_score(y, after),
        "loss_first_4_steps": np.mean([x["loss"] for x in d["logs"][:4]]),
        "loss_last_4_steps": np.mean([x["loss"] for x in d["logs"][-4:]]),
        "full_steps": len(full),
        "full_tokens": full[:, 0].sum(),
        "full_hours": full_s / 3600,
        "full_usd": usd(full_s),
    }

    lengths = pd.read_csv("results/data_audit/token_lengths.csv")
    keep = lengths.tokenizer.eq("Qwen/Qwen3-4B-Instruct-2507") & lengths["view"].eq("actions")
    df = pd.read_csv("data/splits/splits.csv").merge(lengths.loc[keep, ["uid", "tokens"]], on="uid")
    tokens = (df.tokens.clip(upper=MAX_TRANSCRIPT) + PROMPT_C).groupby(df.split).sum()
    c_usd = {s: usd(tokens[s] / score_speed) for s in ("val", "test_id", "test_ood")}
    pilot = pd.read_csv(PILOT)
    test = pilot[pilot.split != "val"].groupby("monitor").usd.sum()
    budget = pd.Series(
        {
            "spent so far": SPENT,
            "C: full training, 1 seed": usd(full_s),
            "C: score val": c_usd["val"],
            "C: score both test sets": c_usd["test_id"] + c_usd["test_ood"],
            "A: score both test sets": test["A"],
            "B: score both test sets": test["B"],
        }
    )
    budget["total without storage"] = budget.sum()
    budget["storage, a whole month at list price"] = STORAGE_MONTH
    budget["total with storage"] = budget["total without storage"] + STORAGE_MONTH
    budget["cap"] = CAP

    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.Series(summary, name="value")
    s.to_csv(OUT / "debug_summary.csv", index_label="item")
    budget.round(2).rename("usd").to_csv(OUT / "budget.csv", index_label="item")
    print(s.to_string(), "\n\n", budget.round(2).to_string())


if __name__ == "__main__":
    main()
