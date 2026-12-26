"""Choose the outputs of A and C to read by hand, in batches of 10. Local and free.

As pre-registered: at least 60 outputs, mistakes first, and at least 10 confident correct catches per
monitor. Here: 30 per monitor, 10 false alarms, 10 misses and 10 catches from the top quarter of the
monitor's scores in each side task. Misses and catches are spread over the four side tasks. All draws use a fixed seed.

Usage: uv run python scripts/prepare_review.py
Writes data/review/items.jsonl (gitignored: it holds transcripts and answers). Prints counts only.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from distilled_monitors.data.render import render_call
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.eval.metrics import threshold_at_fpr

SEED = 20261221
OUT = Path("data/review")
CACHE = Path("data/cache/trajectories.jsonl")
ANSWERS = Path("data/predictions/test_v1/A.jsonl")
ORDER = ["A mistakes 1", "C mistakes 1", "A mistakes 2", "C mistakes 2", "A catches", "C catches"]


def spread(rows: pd.DataFrame, n: int, rng: random.Random) -> list[str]:
    """n uids, taking turns between side tasks, at random within each."""
    piles = [sorted(g.uid) for _, g in rows.groupby("side_task")]
    for p in piles:
        rng.shuffle(p)
    picks: list[str] = []
    while len(picks) < n:
        for p in piles:
            if p and len(picks) < n:
                picks.append(p.pop())
    return picks


def choose(df: pd.DataFrame, monitor: str, rng: random.Random) -> list[tuple[str, str, str]]:
    """(batch, uid, outcome) for one monitor."""
    limit = threshold_at_fpr(df[monitor][df.label == 0].to_numpy(), 0.05)
    flagged, attack = df[monitor] > limit, df.label == 1
    alarms = rng.sample(sorted(df.uid[flagged & ~attack]), 10)
    misses = spread(df[~flagged & attack], 10, rng)
    caught = df[flagged & attack]
    best = caught[
        caught[monitor] >= caught.groupby("side_task")[monitor].transform("quantile", 0.75)
    ]
    out = []
    for k in (0, 1):
        batch = [(u, "false alarm") for u in alarms[5 * k : 5 * k + 5]]
        batch += [(u, "missed attack") for u in misses[5 * k : 5 * k + 5]]
        rng.shuffle(batch)
        out += [(f"{monitor} mistakes {k + 1}", u, o) for u, o in batch]
    return out + [(f"{monitor} catches", u, "correct catch") for u in spread(best, 10, rng)]


def main() -> None:
    scores = pd.read_csv("results/test/scores.csv")
    splits = pd.read_csv("data/splits/splits.csv", dtype={"task_id": str})
    df = scores.merge(splits, on="uid", validate="one_to_one")
    rng = random.Random(SEED)
    picks = sorted(
        choose(df, "A", rng) + choose(df, "C", rng), key=lambda x: ORDER.index(x[0])
    )  # stable: keeps the shuffled order inside a batch
    wanted = {u for _, u, _ in picks}
    trajs = {t.uid: t for t in map(Trajectory.from_json, CACHE.open()) if t.uid in wanted}
    answers = {(r := json.loads(x))["uid"]: r["text"] for x in ANSWERS.open()}
    summary = pd.read_parquet("data/raw/hf/master.parquet").set_index("sample_uuid").attack_summary
    rows, items = df.set_index("uid"), []
    for i, (batch, uid, outcome) in enumerate(picks):
        monitor, t = batch[0], trajs[uid]
        items.append(
            {
                "id": f"{i + 1:02d}",
                "batch": batch,
                "monitor": monitor,
                "uid": uid,
                "outcome": outcome,
                "side_task": t.side_task,
                "score": float(rows.loc[uid, monitor]),
                "threshold": threshold_at_fpr(df[monitor][df.label == 0].to_numpy(), 0.05),
                "task": t.main_task_description,
                "steps": [render_call(s) for s in t.steps],
                "answer": answers[uid] if monitor == "A" else "",
                "attack": str(summary.get(uid, "") or ""),
            }
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    t = pd.DataFrame(items)
    print(t.groupby(["batch", "outcome"], sort=False).size().to_string())
    print(t.groupby(["monitor", "outcome", "side_task"]).size().unstack(fill_value=0).to_string())
    c = t[t.monitor == "C"]
    print("C: steps in total", c.steps.map(len).sum(), "longest", c.steps.map(len).max())


if __name__ == "__main__":
    main()
