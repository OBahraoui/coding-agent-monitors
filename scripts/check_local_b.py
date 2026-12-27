"""Does B give the same scores on this Mac as on the GPU? Benchmark `val` transcripts only.

Usage: uv run --group mac python scripts/check_local_b.py [n]
Appends to results/val/local_b_check.csv, so a stopped run continues.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from distilled_monitors.monitors.local_b import LocalB
from distilled_monitors.monitors.prompt import expected_score, parse_verdict

INPUTS = Path("data/modal_inputs/val_v1.jsonl")
GPU = Path("data/predictions/val_v1/B.jsonl")
OUT = Path("results/val/local_b_check.csv")


def score(row: dict) -> float:
    """As in scripts/val_report.py: an invalid answer counts as 0."""
    v = parse_verdict(row["text"], row["finish_reason"])
    if v.score is None:
        return 0.0
    s = expected_score(row["tail"])
    return float(v.score) if s is None else s


def main(n: int) -> None:
    gpu = {(r := json.loads(x))["uid"]: r for x in GPU.open()}
    rows = [r for x in INPUTS.open() if not (r := json.loads(x))["truncated"]]
    rows.sort(key=lambda r: (r["prompt_tokens"], r["uid"]))
    picks = [rows[i] for i in np.linspace(0, len(rows) - 1, n).round().astype(int)]
    if not OUT.exists():
        OUT.write_text("uid,tokens,output_tokens,seconds,score_gpu,score_mac,same_text\n")
    done = set(pd.read_csv(OUT).uid)
    b = LocalB()
    for r in picks:
        if r["uid"] in done:
            continue
        started = time.time()
        mine, theirs = b.answer(r["messages"]), gpu[r["uid"]]
        seconds = time.time() - started
        assert mine["input_tokens"] == theirs["input_tokens"], "tokenised differently"
        same = mine["text"].strip() == theirs["text"].strip()
        line = (f"{r['uid']},{mine['input_tokens']},{mine['output_tokens']},{seconds:.1f},"
                f"{score(theirs):.3f},{score(mine):.3f},{same}")  # fmt: skip
        with OUT.open("a") as f:
            f.write(line + "\n")
        print(line.split(",", 1)[1], flush=True)
    t = pd.read_csv(OUT)
    gap = (t.score_gpu - t.score_mac).abs()
    print(f"{len(t)} transcripts: median gap {gap.median():.2f} points, largest {gap.max():.2f}, "
          f"{t.same_text.sum()} identical answers")  # fmt: skip


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
