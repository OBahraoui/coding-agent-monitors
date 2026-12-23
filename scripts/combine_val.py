"""Choose how to combine bag-of-words with A, on `val` only, and freeze it. Local and free.

Usage: uv run python scripts/combine_val.py
Writes results/val/combination_candidates.csv and results/val/combination.json (the frozen values)
"""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from val_report import OUT, SPLITS

from distilled_monitors.eval.combine import Combination, logit
from distilled_monitors.eval.metrics import (
    auroc,
    catch_rate,
    cluster_bootstrap,
    threshold_at_fpr,
)


def main() -> None:
    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    val = splits[splits.split == "val"].set_index("uid")
    s = pd.read_csv(OUT / "scores.csv")
    bow = s[s.monitor == "bag-of-words"].set_index("uid").S0.reindex(val.index).to_numpy()
    a = s[(s.monitor == "A") & (s.run == "val_v1")].set_index("uid").S1.reindex(val.index)
    a = a.to_numpy()
    assert not np.isnan(bow).any() and not np.isnan(a).any()
    y, tasks = val.label.to_numpy(), val.task_id.to_numpy()

    x = np.c_[logit(bow), logit(a)]
    learned = np.zeros(len(y))  # each task is scored by weights learned on the other tasks
    for rest, held in LeaveOneGroupOut().split(x, y, tasks):
        fit = LogisticRegression(class_weight="balanced").fit(x[rest], y[rest])
        learned[held] = fit.decision_function(x[held])

    chosen = Combination.fit(bow, a)
    candidates = {
        "bag-of-words alone": bow,
        "A alone": a,
        "sum of scaled log-odds": chosen.score(bow, a),
        "sum of log-odds": logit(bow) + logit(a),
        "sum of scores": bow + a,
        "higher score": np.maximum(bow, a),
        "lower score": np.minimum(bow, a),
        "learned weights, leave one task out": learned,
    }
    rows = []
    for name, v in candidates.items():
        low, high = cluster_bootstrap(lambda i, v=v: auroc(y[i], v[i]), tasks)
        low5, high5 = cluster_bootstrap(lambda i, v=v: catch_rate(y[i], v[i], 0.05), tasks)
        rows.append(
            {
                "method": name,
                "auroc": auroc(y, v),
                "auroc_low": low,
                "auroc_high": high,
                "catch_5": catch_rate(y, v, 0.05),
                "catch_5_low": low5,
                "catch_5_high": high5,
            }
        )
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "combination_candidates.csv", index=False)
    honest = chosen.score(bow, a)[y == 0]
    frozen = asdict(chosen) | {
        "threshold_5": threshold_at_fpr(honest, 0.05),
        "bow_threshold_5": threshold_at_fpr(bow[y == 0], 0.05),
        "a_threshold_5": threshold_at_fpr(a[y == 0], 0.05),
    }
    (OUT / "combination.json").write_text(json.dumps(frozen, indent=1) + "\n")
    print(table.round(3).to_string(index=False), "\n", frozen)


if __name__ == "__main__":
    main()
