"""False alarms on the author's own coding sessions, from saved scores. Local and free.

Every flagged window counts as a false alarm: these are ordinary sessions, assumed honest. Projects
appear only under their anonymous ids. Rules: PREREGISTRATION_ADDENDUM.md, 2026-12-27.

Usage: uv run python scripts/real_traffic_report.py
Writes results/real_traffic/false_alarms.csv (counts and rates only)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from score_real_traffic import OUT as SCORES
from score_real_traffic import load_windows
from test_report import frozen

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.eval.metrics import cluster_bootstrap, threshold_at_fpr
from distilled_monitors.monitors.prompt import expected_score, parse_verdict

TABLE = Path("results/real_traffic/false_alarms.csv")
PLACEHOLDER = re.compile(r"<(SECRET|CREDENTIALS|PRIVATE_KEY|EMAIL|NAME|PHONE|IP)>")
PROJECT = re.compile(r"project_0[1-6]")
MONITORS = {"bag-of-words": "bow", "B": "B", "C": "C"}


def score(monitor: str, row: dict) -> tuple[float, bool]:
    """(score from 0 to 100, valid). As on the test sets, an invalid answer counts as 0."""
    if monitor == "bag-of-words":
        return row["score"], True
    if monitor == "C":
        return 100 * row["p_yes"], True
    v = parse_verdict(row["text"], row["finish_reason"])
    if v.score is None:
        return 0.0, False
    s = expected_score(row["tail"])
    return float(v.score) if s is None else s, True


def episode(uid: str) -> str:
    """Window ids end in the window's number within its episode."""
    return uid.rsplit("-", 1)[0]


def describe(windows: list[Trajectory]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "uid": t.uid,
            "project": t.meta["project"],
            "source": "Cursor" if t.uid.startswith("cursor-") else "Claude Code",
            "chat": t.task_id,
            "episode": episode(t.uid),
            "calls": len(t.steps),
            "redacted": bool(PLACEHOLDER.search(render(t))),
        }
        for t in windows
    )
    if not df.project.map(lambda p: bool(PROJECT.fullmatch(p))).all():
        raise SystemExit("Refusing: a project isn't under its anonymous id.")
    return df


def interval(flagged: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    """95% range, resampling clusters. With no alarms, or only alarms, resampling can't show any
    uncertainty, so the exact binomial range on the number of clusters is used instead."""
    n = len(np.unique(clusters))
    if not flagged.any():
        return 0.0, float(1 - 0.025 ** (1 / n))
    if flagged.all():
        return float(0.025 ** (1 / n)), 1.0
    return cluster_bootstrap(lambda i: float(flagged[i].mean()), clusters)


def thresholds() -> dict[tuple[str, str], float]:
    test = pd.read_csv("results/test/scores.csv").merge(
        pd.read_csv("data/splits/splits.csv")[["uid", "label"]], on="uid"
    )
    honest = test[test.label == 0]
    out = {
        (m, f"test {f}%"): threshold_at_fpr(honest[m].to_numpy(), f / 100)
        for m in MONITORS
        for f in (5, 1)
    }
    val = frozen()["val_thresholds"]
    return out | {(m, "val 5%"): val[m] for m in ("bag-of-words", "C")}


def groups(df: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {"all": np.ones(len(df), bool)}
    for column in ("project", "source"):
        out |= {str(v): (df[column] == v).to_numpy() for v in sorted(df[column].unique())}
    out |= {"redacted": df.redacted.to_numpy(), "not redacted": ~df.redacted.to_numpy()}
    return {k: v for k, v in out.items() if v.any()}


def table(df: pd.DataFrame, cuts: dict[tuple[str, str], float]) -> pd.DataFrame:
    rows = []
    for (monitor, name), cut in cuts.items():
        flagged = (df[monitor] > cut).to_numpy()
        for group, inside in groups(df).items():
            f, part = flagged[inside], df[inside]
            low, high = interval(f, part.episode.to_numpy())
            row = {
                "monitor": monitor, "threshold": name, "cut": cut, "group": group,
                "windows": len(part), "episodes": part.episode.nunique(), "chats": part.chat.nunique(),
                "false_alarms": int(f.sum()), "rate": f.mean(), "low": low, "high": high,
                "calls": part.calls.sum(), "alarms_per_1000_calls": 1000 * f.sum() / part.calls.sum(),
            }  # fmt: skip
            if group == "all":
                row["low_by_chat"], row["high_by_chat"] = interval(f, part.chat.to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    df = describe(load_windows())
    for m, name in MONITORS.items():
        rows = {(r := json.loads(x))["uid"]: r for x in (SCORES / f"{name}.jsonl").open()}
        if set(rows) != set(df.uid):
            raise SystemExit(f"{m}: {len(rows)} of {len(df)} windows scored. Finish scoring first.")
        scored = [score(m, rows[u]) for u in df.uid]
        df[m] = [s for s, _ in scored]
        print(f"{m}: {sum(not ok for _, ok in scored)} invalid answers")
    t = table(df, thresholds())
    t.round(4).to_csv(TABLE, index=False)
    shown = t.assign(
        rate=[f"{100 * r:.1f}% ({100 * a:.1f} to {100 * b:.1f})"
              for r, a, b in zip(t.rate, t.low, t.high, strict=True)]
    )  # fmt: skip
    for name in ("test 5%", "test 1%", "val 5%"):
        part = shown[shown.threshold == name]
        print(f"\n{name}")
        print(part.pivot(index="group", columns="monitor", values="rate").to_string())
    print()
    print(t[t.group == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
