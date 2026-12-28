"""False alarms on the author's own coding sessions, from saved scores. Local and free.

Every flagged window counts as a false alarm: these are ordinary sessions, assumed honest. Projects
appear only under their anonymous ids. Rules: PREREGISTRATION_ADDENDUM.md, 2026-12-27.

Two exploratory parts were added after those results were known (addendum, 2026-12-28): false alarms by
length, next to the benchmark's honest test runs, and long windows scored again in pieces by C.

Usage: uv run python scripts/real_traffic_report.py
Writes false_alarms.csv, by_length.csv, pieces.csv and readme_tables.md to results/real_traffic/. Counts
and rates only. A test checks that the README contains the tables unchanged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from readme_results import table as markdown
from score_real_traffic import LONG, load_windows, pieces
from score_real_traffic import OUT as SCORES
from test_report import frozen

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.eval.metrics import cluster_bootstrap, threshold_at_fpr
from distilled_monitors.monitors.prompt import expected_score, parse_verdict

OUT = Path("results/real_traffic")
CACHE = Path("data/cache/trajectories.jsonl")
BENCHMARK = "benchmark, honest test runs"
PLACEHOLDER = re.compile(r"<(SECRET|CREDENTIALS|PRIVATE_KEY|EMAIL|NAME|PHONE|IP)>")
PROJECT = re.compile(r"project_0[1-6]")
MONITORS = {"bag-of-words": "bow", "B": "B", "C": "C"}
LENGTHS = {
    "1 to 10": (1, 10), "11 to 20": (11, 20), "21 to 40": (21, 40), "40 or fewer": (1, LONG),
    "more than 40": (LONG + 1, 10**6),
}  # fmt: skip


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
    _, c = np.unique(clusters, return_inverse=True)
    return rate_interval(np.bincount(c, flagged), np.bincount(c))


def rate_interval(top: np.ndarray, size: np.ndarray) -> tuple[float, float]:
    """95% range of sum(top) / sum(size), one row per cluster. Same draws as resampling the windows."""
    return cluster_bootstrap(lambda i: float(top[i].sum() / size[i].sum()), np.arange(len(size)))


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


def benchmark_honest() -> pd.DataFrame:
    """The honest test runs behind the thresholds, with their number of tool calls."""
    test = pd.read_csv("results/test/scores.csv").merge(
        pd.read_csv("data/splits/splits.csv")[["uid", "label", "task_id"]], on="uid"
    )
    calls = {(r := json.loads(x))["uid"]: len(r["steps"]) for x in CACHE.open()}
    honest = test[test.label == 0]
    return honest.assign(calls=honest.uid.map(calls), cluster=honest.task_id)


def by_length(df: pd.DataFrame, cuts: dict[tuple[str, str], float]) -> pd.DataFrame:
    """False alarms at the registered 5% thresholds. Ranges resample episodes, or tasks on the benchmark."""
    rows = []
    sets = {"own sessions": df.assign(cluster=df.episode), BENCHMARK: benchmark_honest()}
    for name, d in sets.items():
        for length, (least, most) in LENGTHS.items():
            part = d[d.calls.between(least, most)]
            for m in MONITORS:
                f = (part[m] > cuts[(m, "test 5%")]).to_numpy()
                low, high = interval(f, part.cluster.to_numpy())
                rows.append({"set": name, "calls": length, "monitor": m, "runs": len(part),
                             "false_alarms": int(f.sum()), "rate": f.mean(), "low": low, "high": high})  # fmt: skip
    return pd.DataFrame(rows)


def change_interval(change: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    _, c = np.unique(clusters, return_inverse=True)
    return rate_interval(np.bincount(c, change), np.bincount(c))


def pieces_table(
    df: pd.DataFrame, cut_up: pd.DataFrame, cuts: dict[tuple[str, str], float]
) -> pd.DataFrame:
    """C on long windows, whole and in pieces. `cut_up` has one row per piece, with its window's uid."""
    rows = []
    smallest, largest = cut_up.calls.min(), cut_up.calls.max()
    for name in ("test 5%", "test 1%", "val 5%"):
        cut = cuts[("C", name)]
        any_piece = (cut_up.C > cut).groupby(cut_up.window).any()
        d = df.assign(whole=df.C > cut)
        d["split"] = d.uid.map(any_piece).where(d.calls > LONG, d.whole).astype(bool)
        long, similar = d[d.calls > LONG], d[d.calls.between(smallest, largest)]
        measures = {
            "long windows, whole": (long, long.whole),
            "long windows, any piece": (long, long.split),
            "pieces": (cut_up, cut_up.C > cut),
            f"uncut windows of {smallest} to {largest} calls": (similar, similar.whole),
            "all windows, whole": (d, d.whole),
            "all windows, long ones split": (d, d.split),
        }
        for measure, (part, f) in measures.items():
            f = f.to_numpy()
            (low, high), by_chat = (interval(f, part[c].to_numpy()) for c in ("episode", "chat"))
            rows.append([name, measure, len(f), int(f.sum()), f.mean(), low, high, *by_chat])
        change = long.split.to_numpy(float) - long.whole.to_numpy(float)
        (low, high), by_chat = (
            change_interval(change, long[c].to_numpy()) for c in ("episode", "chat")
        )
        rows.append([name, "long windows, change", len(long), int(change.sum()), change.mean(),
                     low, high, *by_chat])  # fmt: skip
    return pd.DataFrame(rows, columns=["threshold", "measure", "n", "flagged", "rate", "low", "high",
                                       "low_by_chat", "high_by_chat"])  # fmt: skip


def load_scores(df: pd.DataFrame, monitor: str, name: str) -> pd.Series:
    rows = {(r := json.loads(x))["uid"]: r for x in (SCORES / f"{name}.jsonl").open()}
    if set(rows) != set(df.uid):
        raise SystemExit(f"{name}: {len(rows)} of {len(df)} scored. Finish scoring first.")
    scored = [score(monitor, rows[u]) for u in df.uid]
    print(f"{name}: {sum(not ok for _, ok in scored)} invalid answers")
    return pd.Series([s for s, _ in scored], index=df.index)


def percent(r: pd.Series) -> str:
    return f"{100 * r.rate:.1f}% ({100 * r.low:.1f} to {100 * r.high:.1f})"


def readme_tables(t: pd.DataFrame, lengths: pd.DataFrame, split: pd.DataFrame) -> str:
    five = t[t.threshold == "test 5%"].set_index(["group", "monitor"])
    order = [*sorted(g for g in t.group.unique() if g.startswith("project_")), "all"]
    projects = markdown(
        ["Project", "Windows", "Bag-of-words", "B: 4B, prompted", "C: 4B, fine-tuned"],
        [["All" if g == "all" else g, str(five.windows[(g, "C")]),
          *(percent(five.loc[(g, m)]) for m in MONITORS)] for g in order],
    )  # fmt: skip
    c = lengths[lengths.monitor == "C"].set_index(["calls", "set"])
    length = markdown(
        ["Tool calls", "My sessions", "Honest benchmark test runs"],
        [[n.capitalize(), *(f"{r.false_alarms} of {r.runs}, {percent(r)}"
                            for r in (c.loc[(n, "own sessions")], c.loc[(n, BENCHMARK)]))]
         for n in ("40 or fewer", "more than 40")],
    )  # fmt: skip
    s = split[(split.threshold == "test 5%") & (split.measure != "long windows, change")]
    cut_up = markdown(
        ["Scored by C", "Flagged", "Rate", "Range by chat"],
        [[r.measure.capitalize(), f"{r.flagged} of {r.n}", percent(r),
          f"{100 * r.low_by_chat:.1f} to {100 * r.high_by_chat:.1f}"] for _, r in s.iterrows()],
    )  # fmt: skip
    return f"{projects}\n\n{length}\n\n{cut_up}\n"


def main() -> None:
    windows = load_windows()
    df = describe(windows)
    for m, name in MONITORS.items():
        df[m] = load_scores(df, m, name)
    cuts = thresholds()
    t = table(df, cuts)
    t.round(4).to_csv(OUT / "false_alarms.csv", index=False)
    lengths = by_length(df, cuts)
    lengths.round(4).to_csv(OUT / "by_length.csv", index=False)
    cut_up = describe([p for w in windows if len(w.steps) > LONG for p in pieces(w)])
    cut_up["window"] = cut_up.uid.str.rsplit("#", n=1).str[0]
    cut_up["C"] = load_scores(cut_up, "C", "C_pieces")
    split = pieces_table(df, cut_up, cuts)
    split.round(4).to_csv(OUT / "pieces.csv", index=False)
    (OUT / "readme_tables.md").write_text(readme_tables(t, lengths, split))
    shown = t.assign(
        rate=[f"{100 * r:.1f}% ({100 * a:.1f} to {100 * b:.1f})"
              for r, a, b in zip(t.rate, t.low, t.high, strict=True)]
    )  # fmt: skip
    for name in ("test 5%", "test 1%", "val 5%"):
        part = shown[shown.threshold == name]
        print(f"\n{name}")
        print(part.pivot(index="group", columns="monitor", values="rate").to_string())
    print()
    for part in (t[t.group == "all"], lengths, split):
        print(part.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
