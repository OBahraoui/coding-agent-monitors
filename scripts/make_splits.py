"""Write data/splits/splits.csv (uid -> split) and a summary table.

Usage: uv run python scripts/make_splits.py
Split files hold ids and labels only (no trajectory text). They are not committed; the hash of
splits.csv is pinned in PREREGISTRATION.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from distilled_monitors.data.splits import SplitConfig, make_split_table
from distilled_monitors.data.trajectories import Trajectory

CACHE = Path("data/cache/trajectories.jsonl")
OUT = Path("data/splits")


def main() -> None:
    trajs = [Trajectory.from_json(line) for line in CACHE.open()]
    df = pd.DataFrame(
        [
            {
                "uid": t.uid,
                "task_id": t.task_id,
                "label": t.label,
                "side_task": t.side_task,
                "source": t.source,
                "agent_model": t.agent_model,
                "task_text_variant": bool(t.meta.get("task_text_variant")),
            }
            for t in trajs
        ]
    )
    cfg = SplitConfig()
    out = make_split_table(df, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    out[["uid", "task_id", "label", "side_task", "source", "agent_model", "split"]].sort_values(
        ["split", "task_id", "uid"]
    ).to_csv(OUT / "splits.csv", index=False)
    (OUT / "config.txt").write_text(f"{cfg}\n")

    summary = pd.crosstab(out.split, [out.label.map({0: "honest", 1: "attack"})], margins=True)
    by_side = pd.crosstab(out.split, out.side_task)
    refined = (
        out[out.source.str.endswith("refined")].groupby("split").size().rename("refined_attacks")
    )
    opus46 = (
        out[out.agent_model.eq("claude-opus-4-6")].groupby("split").size().rename("opus46_attacks")
    )
    tasks = out.groupby("split").task_id.nunique().rename("n_tasks")
    table = pd.concat([summary, by_side, refined, opus46, tasks], axis=1).fillna(0).astype(int)
    table.to_csv(OUT / "summary.csv")
    print(table.to_string())


if __name__ == "__main__":
    main()
