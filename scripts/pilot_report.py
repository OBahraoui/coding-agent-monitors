"""Speed, cost, invalid answers and a new cost projection from a pilot. Local and free.

Deliberately does not load labels or compare scores with them, so no result is seen here. Prints
uids and reasons for invalid answers, never transcript or answer text.

Usage: uv run python scripts/pilot_report.py [run]
Writes results/pilot/<run>_summary.csv, _answers.csv (no scores) and _projection.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from estimate_modal_cost import PREEMPTION, PROMPT_TOKENS, load_counts

from distilled_monitors.eval.cost import (
    Speed,
    container_usd_per_hour,
    gpu_hours,
    usd_per_1000_actions,
)
from distilled_monitors.monitors.prompt import parse_verdict

PREDICTIONS = Path("data/predictions")
INPUTS = Path("data/modal_inputs")
OUT = Path("results/pilot")


def measured_speed(s: dict) -> Speed:
    """Reading speed from the one-token pass; writing speed from the extra time of the full pass."""
    writing_s = s["answer_s"] - s["read_s"]
    if writing_s <= 0:
        raise ValueError("The full pass was not slower than the one-token pass.")
    return Speed(
        prefill_tps=s["read_tokens"] / s["read_s"],
        decode_tps=s["output_tokens"] / writing_s,
        output_tokens=round(s["output_tokens"] / s["scored"]),
    )


def main(run: str = "pilot_val20") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rate = container_usd_per_hour()
    counts = load_counts()
    prepared = [json.loads(x) for x in (INPUTS / f"{run}.jsonl").open()]
    # Projection counts used the Qwen3-4B tokenizer and an assumed prompt length. Rescale them.
    splits_tokens = pd.read_csv("results/data_audit/token_lengths.csv")
    keep = splits_tokens.tokenizer.eq("Qwen/Qwen3-4B-Instruct-2507")
    keep &= splits_tokens["view"].eq("actions")
    transcript = splits_tokens[keep].set_index("uid").tokens
    assumed = sum(transcript[p["uid"]] + PROMPT_TOKENS for p in prepared)

    summary, answers, projection = [], [], []
    for model in ("A", "B"):
        path = PREDICTIONS / run / f"{model}.jsonl"
        if not path.exists():
            continue
        s = json.loads((PREDICTIONS / run / f"{model}.stats.jsonl").open().readline())
        rows = [json.loads(x) for x in path.open()]
        assert len(rows) == len(prepared) == s["scored"], "incomplete or resumed pilot"
        verdicts = [parse_verdict(r["text"], r["finish_reason"]) for r in rows]
        for r, v in zip(rows, verdicts, strict=True):
            answers.append(
                {"model": model, "uid": r["uid"], "input_tokens": r["input_tokens"],
                 "output_tokens": r["output_tokens"], "problem": v.problem}
            )  # fmt: skip
        speed = measured_speed(s)
        summary.append(
            {
                "model": model,
                "answers": len(rows),
                "invalid": sum(v.score is None for v in verdicts),
                "distinct_scores": len({v.score for v in verdicts} - {None}),
                "read_tok_per_s": round(speed.prefill_tps),
                "write_tok_per_s": round(speed.decode_tps),
                "mean_output_tokens": speed.output_tokens,
                "max_input_tokens": max(r["input_tokens"] for r in rows),
                "load_s": round(s["load_s"]),
                "total_s": round(s["total_s"]),
                "est_usd": round(s["total_s"] / 3600 * rate, 3),
            }
        )
        scale = s["input_tokens"] / assumed
        load_usd = s["load_s"] / 3600 * rate
        speeds = {model: speed}
        if model == "B":  # C reads the same text with the same base model and emits one token
            speeds["C (one token)"] = Speed(speed.prefill_tps, speed.decode_tps, 1)
        for name, sp in speeds.items():
            for split, c in counts.iterrows():
                usd = gpu_hours(c.tokens * scale, c.n, sp) * PREEMPTION * rate + load_usd
                projection.append(
                    {
                        "monitor": name,
                        "split": split,
                        "usd": round(usd, 2),
                        "usd_per_1000_actions": round(usd_per_1000_actions(usd, c.actions), 4),
                    }
                )

    summary_df, answers_df = pd.DataFrame(summary), pd.DataFrame(answers)
    projection_df = pd.DataFrame(projection)
    summary_df.to_csv(OUT / f"{run}_summary.csv", index=False)
    answers_df.to_csv(OUT / f"{run}_answers.csv", index=False)
    projection_df.to_csv(OUT / f"{run}_projection.csv", index=False)
    print(summary_df.T.to_string(header=False), "\n")
    print("invalid:\n", answers_df[answers_df.problem != ""].to_string(index=False), "\n")
    print(projection_df.pivot(index="monitor", columns="split", values="usd").to_string())
    totals = projection_df.groupby("monitor").usd.sum()
    print("\ntotals:", totals.round(2).to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:])
