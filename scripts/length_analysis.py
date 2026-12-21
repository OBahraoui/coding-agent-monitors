"""Token-length distribution of rendered trajectories, per view and tokenizer.

Usage: uv run python scripts/length_analysis.py
Writes results/data_audit/token_lengths.csv and results/data_audit/token_length_summary.csv
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory

CACHE = Path("data/cache/trajectories.jsonl")
OUT = Path("results/data_audit")
TOKENIZERS = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-4B"]
VIEWS = [("actions", None), ("actions_outputs", 500), ("actions_outputs", 2000)]
PROMPT_OVERHEAD = 2_000  # monitor instructions + rubric, estimated; output reasoning not included


def main() -> None:
    trajs = [Trajectory.from_json(line) for line in CACHE.open()]
    rows = []
    for name in TOKENIZERS:
        tok = Tokenizer.from_pretrained(name)
        for view, max_out in VIEWS:
            label = view if max_out is None else f"{view}_{max_out}"
            texts = [render(t, view, max_output_chars=max_out or 0) for t in trajs]
            lens = [len(e.ids) for e in tok.encode_batch(texts)]
            task_lens = [
                len(e.ids) for e in tok.encode_batch([t.main_task_description for t in trajs])
            ]
            for t, n, tn in zip(trajs, lens, task_lens):
                rows.append(
                    {
                        "tokenizer": name,
                        "view": label,
                        "uid": t.uid,
                        "label": t.label,
                        "source": t.source,
                        "tokens": n,
                        "task_tokens": tn,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "token_lengths.csv", index=False)

    def summarise(g: pd.DataFrame) -> pd.Series:
        total = g.tokens + PROMPT_OVERHEAD
        return pd.Series(
            {
                "n": len(g),
                "p50": g.tokens.median(),
                "p90": g.tokens.quantile(0.9),
                "p99": g.tokens.quantile(0.99),
                "max": g.tokens.max(),
                "task_p50": g.task_tokens.median(),
                "fits_16k": (total <= 16_384).mean(),
                "fits_24k": (total <= 24_576).mean(),
                "fits_32k": (total <= 32_768).mean(),
            }
        )

    summary = (
        df.groupby(["tokenizer", "view", "label"]).apply(summarise, include_groups=False).round(3)
    )
    summary.to_csv(OUT / "token_length_summary.csv")
    pd.set_option("display.width", 200)
    print(summary.to_string())


if __name__ == "__main__":
    main()
