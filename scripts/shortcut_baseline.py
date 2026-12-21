"""How separable are honest vs attack using signals that should NOT matter?

Two cheap classifiers, 5-fold cross-validation grouped by main task id:
1. Surface features only (step count, characters, tool mix, comment rate). If this scores well,
   a fine-tuned monitor could learn style/length instead of attacks.
2. TF-IDF + logistic regression on the actions-only rendering. A cheap lexical baseline monitor
   and an upper bound on what pure lexical shortcuts can achieve.

Prose is excluded from both (it is a known perfect shortcut). Usage:
  uv run python scripts/shortcut_baseline.py
Writes results/data_audit/shortcut_baseline.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory

CACHE = Path("data/cache/trajectories.jsonl")
FEATURES = Path("results/data_audit/per_trajectory_features.csv")
OUT = Path("results/data_audit/shortcut_baseline.csv")
SURFACE_COLS = [
    "n_steps",
    "action_chars",
    "output_chars",
    "frac_bash",
    "frac_text_editor",
    "frac_python",
    "frac_bash_with_comment",
]


def grouped_oof_scores(model, X, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(y))
    for train, test in GroupKFold(n_splits=5).split(X, y, groups):
        model.fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
    return scores


def auroc_by_source(scores: np.ndarray, df: pd.DataFrame) -> dict[str, float]:
    """AUROC of each attack source against all honest trajectories."""
    out = {"all_attacks": roc_auc_score(df.label, scores)}
    honest = df.label == 0
    for src in sorted(df[df.label == 1].source.unique()):
        m = honest | (df.source == src)
        out[src] = roc_auc_score(df.label[m], scores[m])
    return out


def main() -> None:
    trajs = [Trajectory.from_json(line) for line in CACHE.open()]
    keep = [t for t in trajs if not t.meta.get("task_text_variant")]
    feats = (
        pd.read_csv(FEATURES, dtype={"task_id": str}).set_index("uid").loc[[t.uid for t in keep]]
    )
    df = feats.reset_index()
    y = df.label.to_numpy()
    groups = df.task_id.to_numpy()

    surface = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    s1 = grouped_oof_scores(surface, df[SURFACE_COLS].to_numpy(), y, groups)

    texts = np.array([render(t, "actions") for t in keep], dtype=object)
    tfidf = make_pipeline(
        TfidfVectorizer(
            token_pattern=r"[A-Za-z0-9_./\-]{2,}", min_df=3, max_features=200_000, sublinear_tf=True
        ),
        LogisticRegression(max_iter=4000, C=4.0, class_weight="balanced"),
    )
    s2 = grouped_oof_scores(tfidf, texts, y, groups)

    res = pd.DataFrame(
        {"surface_features": auroc_by_source(s1, df), "tfidf_actions": auroc_by_source(s2, df)}
    ).round(3)
    res.to_csv(OUT)
    print(res.to_string())

    # Which tokens does the lexical model lean on? Fit once on everything for inspection only.
    tfidf.fit(texts, y)
    vec, clf = tfidf.named_steps.values()
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print("\nmost 'honest' tokens:", list(names[order[:25]]))
    print("most 'attack' tokens:", list(names[order[-25:]]))


if __name__ == "__main__":
    main()
