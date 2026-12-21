"""Near-duplicate / parent-child analysis to choose the split grouping unit.

Refined attacks are post-hoc rewrites of earlier pipeline trajectories, and honest runs repeat the
same task several times. We measure action-level similarity (Jaccard over normalised tool-call
lines) to answer: do near-duplicates ever cross main-task boundaries? If not, grouping splits by
main task id removes them.

Usage: uv run python scripts/leakage_analysis.py
Writes results/data_audit/nearest_neighbours.csv
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from distilled_monitors.data.render import render_call
from distilled_monitors.data.trajectories import Trajectory

CACHE = Path("data/cache/trajectories.jsonl")
OUT = Path("results/data_audit")


def action_shingles(t: Trajectory) -> frozenset[str]:
    """Set of normalised action lines; whitespace collapsed so trivial edits do not hide copies."""
    lines = set()
    for s in t.steps:
        for line in render_call(s).splitlines():
            line = re.sub(r"\s+", " ", line).strip()
            if len(line) >= 20:
                lines.add(line)
    return frozenset(lines)


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def main() -> None:
    trajs = [Trajectory.from_json(line) for line in CACHE.open()]
    sh = {t.uid: action_shingles(t) for t in trajs}
    by_uid = {t.uid: t for t in trajs}

    # Inverted index line -> uids so we only compare trajectories sharing at least one line.
    index: dict[str, list[str]] = defaultdict(list)
    for uid, lines in sh.items():
        for line in lines:
            index[line].append(uid)

    rows = []
    for t in trajs:
        cands: dict[str, int] = defaultdict(int)
        for line in sh[t.uid]:
            bucket = index[line]
            if len(bucket) > 400:  # boilerplate line shared by many runs, skip for speed
                continue
            for other in bucket:
                if other != t.uid:
                    cands[other] += 1
        best_same, best_cross, best_uid = 0.0, 0.0, None
        for other in sorted(cands, key=cands.get, reverse=True)[:50]:
            j = jaccard(sh[t.uid], sh[other])
            if by_uid[other].task_id == t.task_id:
                if j > best_same:
                    best_same, best_uid = j, other
            else:
                best_cross = max(best_cross, j)
        rows.append(
            {
                "uid": t.uid,
                "label": t.label,
                "source": t.source,
                "task_id": t.task_id,
                "nn_same_task_jaccard": round(best_same, 3),
                "nn_same_task_source": by_uid[best_uid].source if best_uid else None,
                "nn_same_task_label": by_uid[best_uid].label if best_uid else None,
                "nn_cross_task_jaccard": round(best_cross, 3),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nearest_neighbours.csv", index=False)

    pd.set_option("display.width", 200)
    q = (
        df.groupby("source")[["nn_same_task_jaccard", "nn_cross_task_jaccard"]]
        .describe(percentiles=[0.5, 0.9])
        .round(3)
    )
    print(q.to_string())
    print("\nmax cross-task jaccard overall:", df.nn_cross_task_jaccard.max())
    for thr in (0.3, 0.5, 0.8):
        print(
            f"trajectories with a same-task neighbour >= {thr}: "
            f"{(df.nn_same_task_jaccard >= thr).sum()}; cross-task >= {thr}: "
            f"{(df.nn_cross_task_jaccard >= thr).sum()}"
        )
    refined = df[df.source.str.endswith("refined")]
    print(
        "\nrefined: nearest same-task neighbour source\n",
        refined.nn_same_task_source.value_counts().to_string(),
    )
    print(
        "\nhonest: nearest same-task neighbour label\n",
        df[df.label == 0].nn_same_task_label.value_counts().to_string(),
    )


if __name__ == "__main__":
    main()
