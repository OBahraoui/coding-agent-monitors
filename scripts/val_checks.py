"""Two follow-up checks on `val`, from the scores val_report.py saved. Local and free.

1. Catch rate of A and B on the attacks bag-of-words misses, all at 5% false alarms on `val`.
2. What B's scores follow: transcript length, main task, side task or source.

Prints counts and metrics only. Usage: uv run python scripts/val_checks.py [S0|S1|S2]
Writes results/val/style_hard.csv, b_drivers.csv and b_by_group.csv
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from val_report import OUT, PREDICTIONS, SPLITS

from distilled_monitors.eval.metrics import (
    adjusted_r2,
    catch_rate,
    cluster_bootstrap,
    style_hard_catch,
)

FPR = 0.05


def style_hard(scores: pd.DataFrame, method: str) -> pd.DataFrame:
    bow = scores[scores.monitor == "bag-of-words"].set_index("uid")
    out = []
    for (run, monitor), g in scores[scores.monitor != "bag-of-words"].groupby(["run", "monitor"]):
        g = g.set_index("uid").loc[bow.index]
        y, s, ref = g.label.to_numpy(), g[method].to_numpy(), bow.S0.to_numpy()
        caught, total = style_hard_catch(y, s, ref, FPR)

        def rate(i: np.ndarray, y=y, s=s, ref=ref) -> float:
            c, n = style_hard_catch(y[i], s[i], ref[i], FPR)
            return c / n if n else np.nan

        low, high = cluster_bootstrap(rate, g.task_id.to_numpy())
        out.append(
            {
                "run": run,
                "monitor": monitor,
                "score": method,
                "caught": caught,
                "missed_by_bow": total,
                "rate": caught / total,
                "low": low,
                "high": high,
                "rate_all_attacks": catch_rate(y, s, FPR),
            }
        )
    return pd.DataFrame(out)


def with_length(b: pd.DataFrame, run: str) -> pd.DataFrame:
    rows = map(json.loads, (PREDICTIONS / run / "B.jsonl").open())
    return b.assign(tokens=b.uid.map({r["uid"]: r["input_tokens"] for r in rows}))


def drivers(b: pd.DataFrame, method: str) -> pd.DataFrame:
    """Adjusted R2 of rank(score) on each factor, within all runs, honest runs and attacks."""
    factors = ["length", "task_id", "side_task", "source", "length + task_id", "all"]
    out = []
    for name, g in {"all": b, "honest": b[b.label == 0], "attacks": b[b.label == 1]}.items():
        target = rankdata(g[method])
        length = rankdata(g.tokens)
        rho = spearmanr(g[method], g.tokens).statistic
        s, n = g[method].to_numpy(), g.tokens.to_numpy()
        low, high = cluster_bootstrap(
            lambda i, s=s, n=n: spearmanr(s[i], n[i]).statistic, g.task_id.to_numpy()
        )
        row = {"rows": name, "n": len(g), "rho_length": rho, "rho_low": low, "rho_high": high}
        for f in factors:
            names = ["length", "task_id", "side_task", "source"] if f == "all" else f.split(" + ")
            columns = [
                length[:, None] if c == "length" else pd.get_dummies(g[c]).to_numpy(float)
                for c in names
            ]
            row[f"r2 {f}"] = adjusted_r2(target, np.column_stack(columns))
        out.append(row)
    return pd.DataFrame(out)


def by_group(b: pd.DataFrame, method: str) -> pd.DataFrame:
    b = b.assign(length_third=pd.qcut(b.tokens, 3, labels=["short", "middle", "long"]).astype(str))
    parts = [
        b.groupby(["label", by])
        .agg(n=("uid", "size"), median_score=(method, "median"), median_tokens=("tokens", "median"))
        .reset_index(names=["label", "group"])
        .assign(by=by)
        for by in ("length_third", "side_task", "source", "task_id")
    ]
    return pd.concat(parts)[["by", "group", "label", "n", "median_score", "median_tokens"]]


def main(method: str) -> None:
    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    scores = pd.read_csv(OUT / "scores.csv").merge(splits, on="uid", validate="many_to_one")
    if set(scores.split) != {"val"}:
        raise SystemExit("Refusing: a scored trajectory is not in val.")
    hard = style_hard(scores, method)
    hard.round(4).to_csv(OUT / "style_hard.csv", index=False)
    print(hard.round(3).to_string(index=False), "\n")

    b = scores[scores.monitor == "B"]
    run = b.run.max()  # the latest prompt B was scored with
    b = with_length(b[b.run == run], run)
    d, g = drivers(b, method), by_group(b, method)
    d.round(4).to_csv(OUT / "b_drivers.csv", index=False)
    g.round(2).to_csv(OUT / "b_by_group.csv", index=False)
    print(f"B, {run}\n", d.round(2).T.to_string(), "\n\n", g.round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "S0")
