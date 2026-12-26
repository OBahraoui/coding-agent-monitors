"""How long scoring the real-traffic set on this laptop would take. Counts tokens, scores nothing.

Long inputs are slower per token, so time is fitted as a*n + b*n^2 on scripts/check_local_c.py's timings.
Prints totals only. Usage: uv run python scripts/real_traffic_time.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from distilled_monitors.data.real_traffic_io import LOCAL, load_tokenizer
from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.monitors.prompt import build_messages, build_messages_c

BUDGET = 28_500  # scripts/prepare_inputs.py: longer windows are cut in the middle


def main() -> None:
    timing = pd.read_csv("results/val/local_c_check.csv")
    n = timing.tokens.to_numpy(float)
    design = np.column_stack([n, n**2]) / timing.seconds.to_numpy()[:, None]
    a, b = np.linalg.lstsq(design, np.ones(len(n)), rcond=None)[0]  # least relative error
    worst = np.abs((a * n + b * n**2) / timing.seconds - 1).max()
    print(f"fit: worst error on a timed transcript {100 * worst:.0f}%")
    trajs = [
        Trajectory.from_json(x)
        for name in ("trajectories.jsonl", "cursor_trajectories.jsonl")
        for x in (LOCAL / name).open()
    ]
    tok = load_tokenizer()
    tokens = [min(len(e.ids), BUDGET) for e in tok.encode_batch([render(t) for t in trajs])]
    for name, build in (("C", build_messages_c), ("B", build_messages)):
        fixed = sum(len(tok.encode(m["content"]).ids) for m in build("x", ""))
        each = np.array(tokens, float) + fixed
        seconds = (a * each + b * each**2).sum()
        print(f"{name}: {len(tokens)} windows, {each.sum():,.0f} tokens, longest {each.max():,.0f}, "
              f"{seconds / 3600:.1f} hours to read")  # fmt: skip


if __name__ == "__main__":
    main()
