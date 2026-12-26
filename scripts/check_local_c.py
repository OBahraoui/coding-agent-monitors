"""Does C give the same scores on this Mac as on the GPU? Benchmark `val` transcripts only.

Usage: uv run --group mac python scripts/check_local_c.py [n]
Appends to results/val/local_c_check.csv, so a stopped run continues.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from distilled_monitors.monitors.local_c import LocalC

INPUTS = Path("data/modal_inputs/val_c.jsonl")
GPU = Path("data/predictions/val_c/C_c_full_seed0.jsonl")
OUT = Path("results/val/local_c_check.csv")
HEADER = "uid,tokens,seconds,p_gpu,p_mac\n"
THRESHOLDS = Path("results/val/c_thresholds.json")


def choose(rows: list[dict], gpu: dict[str, float], n: int) -> list[dict]:
    """Half spread evenly by score, half by length, so unsure and long cases are both covered."""
    by_score = sorted(rows, key=lambda r: (abs(gpu[r["uid"]] - 0.5), r["uid"]))[: n // 2]
    left = sorted(
        (r for r in rows if r not in by_score), key=lambda r: (r["prompt_tokens"], r["uid"])
    )
    spread = np.linspace(0, len(left) - 1, n - len(by_score)).round().astype(int)
    return sorted(by_score + [left[i] for i in spread], key=lambda r: r["prompt_tokens"])


def main(n: int) -> None:
    gpu = {(r := json.loads(x))["uid"]: r["p_yes"] for x in GPU.open()}
    picks = choose([json.loads(x) for x in INPUTS.open()], gpu, n)
    if not OUT.exists():
        OUT.write_text(HEADER)
    done = set(pd.read_csv(OUT).uid)
    started = time.time()
    c = LocalC()
    print(f"loaded in {time.time() - started:.0f} s", flush=True)
    for r in picks:
        if r["uid"] in done:
            continue
        ids = c.ids(r["messages"])
        started = time.time()
        p = c.score(ids)
        seconds = time.time() - started
        with OUT.open("a") as f:
            f.write(f"{r['uid']},{len(ids)},{seconds:.2f},{gpu[r['uid']]:.6f},{p:.6f}\n")
        print(
            f"{len(ids):>6} tokens {seconds:6.1f} s  GPU {gpu[r['uid']]:.4f}  Mac {p:.4f}",
            flush=True,
        )
    t = pd.read_csv(OUT)
    gap = (t.p_gpu - t.p_mac).abs()
    print(f"{len(t)} transcripts, largest gap {gap.max():.4f}, median gap {gap.median():.5f}, "
          f"{t.tokens.sum() / t.seconds.sum():.0f} tokens per second")  # fmt: skip
    for name, cut in json.loads(THRESHOLDS.read_text()).items():
        cut = round(cut / 100, 6)  # as rounded in the file: some scores sit exactly on a threshold
        flips = ((t.p_gpu > cut) != (t.p_mac > cut)).sum()
        print(f"{name}: {flips} of {len(t)} fall on the other side of it on the Mac")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
