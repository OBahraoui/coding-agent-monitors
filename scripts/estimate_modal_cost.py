"""Project the Modal cost of scoring val, test_id and test_ood with A and B. Local and free.

Token and tool-call counts are exact. Speeds are ASSUMPTIONS until the pilot measures them: then
replace them here and re-run before any full run.

Usage: uv run python scripts/estimate_modal_cost.py
Writes results/cost_estimates/modal_baselines.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from distilled_monitors.eval.cost import (
    Speed,
    container_usd_per_hour,
    gpu_hours,
    storage_usd,
    usd_per_1000_actions,
)

SPLITS = Path("data/splits/splits.csv")
LENGTHS = Path("results/data_audit/token_lengths.csv")
CACHE = Path("data/cache/trajectories.jsonl")
OUT = Path("results/cost_estimates/modal_baselines.csv")

EVAL_SPLITS = ["val", "test_id", "test_ood"]
PROMPT_TOKENS = 2_000  # monitor prompt, counted per trajectory (no prefix-cache saving assumed)
MAX_TRANSCRIPT = 30_000  # longer transcripts are middle-truncated to fit 32k
LOAD_HOURS = 10 / 60  # billed container start and model load, per run
RUNS = 3  # pilot, val, test: each pays one load
PREEMPTION = 1.10  # 10% allowance for work repeated after preemption

# Basis for A: one published L40S test of this checkpoint reached 181 output tok/s at 8 concurrent
# requests on 220-token prompts. No published figure covers ~10k-token prompts on an L40S.
SPEEDS = {
    "A Qwen3.8-27B-FP8": {
        "low": Speed(5_000, 350, 500),
        "expected": Speed(3_000, 200, 800),
        "high": Speed(1_500, 120, 1_200),
    },
    "B Qwen3-4B-Instruct-2507": {
        "low": Speed(18_000, 1_500, 500),
        "expected": Speed(10_000, 900, 800),
        "high": Speed(6_000, 500, 1_200),
    },
}
WEIGHTS_BYTES = {"A Qwen3.8-27B-FP8": 30.89e9, "B Qwen3-4B-Instruct-2507": 8.06e9}
OTHER_BYTES = 0.5e9  # rendered inputs, predictions, spam-practice adapter


def load_counts() -> pd.DataFrame:
    """Trajectories, input tokens and tool calls per evaluation split."""
    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    lengths = pd.read_csv(LENGTHS)
    keep = lengths.tokenizer.eq("Qwen/Qwen3-4B-Instruct-2507") & lengths["view"].eq("actions")
    df = splits.merge(lengths.loc[keep, ["uid", "tokens"]], on="uid", validate="one_to_one")
    steps = {d["uid"]: len(d["steps"]) for d in map(json.loads, CACHE.open())}
    df["actions"] = df.uid.map(steps)
    df["tokens"] = df.tokens.clip(upper=MAX_TRANSCRIPT) + PROMPT_TOKENS
    grouped = df[df.split.isin(EVAL_SPLITS)].groupby("split")
    counts = grouped.agg(n=("uid", "size"), tokens=("tokens", "sum"), actions=("actions", "sum"))
    return counts.loc[EVAL_SPLITS]


def project(counts: pd.DataFrame) -> pd.DataFrame:
    rate = container_usd_per_hour()
    rows = []
    for monitor, scenarios in SPEEDS.items():
        for scenario, speed in scenarios.items():
            for split, c in counts.iterrows():
                usd = gpu_hours(c.tokens, c.n, speed) * PREEMPTION * rate
                rows.append((monitor, scenario, split, usd))
            rows.append((monitor, scenario, "model loading", RUNS * LOAD_HOURS * rate))
    return pd.DataFrame(rows, columns=["monitor", "scenario", "item", "usd"])


def main() -> None:
    counts = load_counts()
    print(counts.to_string(), "\n")
    costs = project(counts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    costs.round(3).to_csv(OUT, index=False)
    table = costs.pivot_table(index=["monitor", "item"], columns="scenario", values="usd")
    table = table[["low", "expected", "high"]]
    print(table.round(2).to_string(), "\n")
    totals = table.groupby("monitor").sum()
    print(totals.round(2).to_string())
    print("A + B:", totals.sum().round(2).to_dict(), "\n")

    all_bytes = sum(WEIGHTS_BYTES.values()) + OTHER_BYTES
    without_a = all_bytes - WEIGHTS_BYTES["A Qwen3.8-27B-FP8"]
    print(f"Storage, list price: all files 30 days ${storage_usd(all_bytes, 30):.2f}")
    print(f"  A's weights deleted (rest, 30 days) ${storage_usd(without_a, 30):.2f}")
    print(f"  4-day billing tail after deleting everything ${storage_usd(all_bytes, 4):.2f}\n")

    # Cost ratios that H1 and H4 depend on. C reads the same input and emits one verdict token.
    rate, actions = container_usd_per_hour(), int(counts.actions.sum())
    for scenario in ("low", "expected", "high"):
        a = SPEEDS["A Qwen3.8-27B-FP8"][scenario]
        b = SPEEDS["B Qwen3-4B-Instruct-2507"][scenario]
        c = Speed(b.prefill_tps, b.decode_tps, output_tokens=1)
        n, tokens = int(counts.n.sum()), int(counts.tokens.sum())
        usd_a, usd_c = (gpu_hours(tokens, n, s) * rate for s in (a, c))
        print(
            f"{scenario}: per 1,000 actions A ${usd_per_1000_actions(usd_a, actions):.3f}, "
            f"C ${usd_per_1000_actions(usd_c, actions):.3f}, C/A {usd_c / usd_a:.1%}"
        )


if __name__ == "__main__":
    main()
