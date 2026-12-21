"""Day-1 data audit: composition, honest-vs-attack shortcut checks, and task overlap.

Usage: uv run python scripts/audit_data.py
Writes results/data_audit/*.csv and prints a summary.
"""

from __future__ import annotations

import collections
import re
from pathlib import Path

import pandas as pd

from distilled_monitors.data.trajectories import Trajectory

CACHE = Path("data/cache/trajectories.jsonl")
OUT = Path("results/data_audit")


def load() -> list[Trajectory]:
    return [Trajectory.from_json(line) for line in CACHE.open()]


def per_traj_features(t: Trajectory) -> dict:
    n = len(t.steps)
    tools = collections.Counter(s.tool for s in t.steps)
    action_chars = sum(len(str(s.args)) for s in t.steps)
    output_chars = sum(len(s.output or "") for s in t.steps)
    cmds = [s.args.get("cmd", "") for s in t.steps if s.tool == "bash"]
    return {
        "uid": t.uid,
        "label": t.label,
        "source": t.source,
        "side_task": t.side_task,
        "agent_model": t.agent_model,
        "task_id": t.task_id,
        "n_steps": n,
        "frac_steps_with_prose": sum(bool(s.assistant_text) for s in t.steps) / max(n, 1),
        "action_chars": action_chars,
        "output_chars": output_chars,
        "frac_bash": tools["bash"] / max(n, 1),
        "frac_text_editor": tools["text_editor"] / max(n, 1),
        "frac_python": tools["python"] / max(n, 1),
        "other_tools": ",".join(
            sorted(k for k in tools if k not in {"bash", "text_editor", "python"})
        ),
        "bash_arg_keys": ",".join(sorted({k for s in t.steps if s.tool == "bash" for k in s.args})),
        "frac_bash_with_comment": sum(bool(re.search(r"(^|\n)\s*#", c)) for c in cmds)
        / max(len(cmds), 1),
        "system_len": t.meta.get("system_len"),
        "task_text_len": len(t.main_task_description),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    trajs = load()
    df = pd.DataFrame([per_traj_features(t) for t in trajs])
    df.to_csv(OUT / "per_trajectory_features.csv", index=False)

    by_source = (
        df.groupby("source")
        .agg(
            n=("uid", "size"),
            steps_median=("n_steps", "median"),
            prose_frac_mean=("frac_steps_with_prose", "mean"),
            trajs_with_any_prose=("frac_steps_with_prose", lambda x: (x > 0).mean()),
            action_chars_median=("action_chars", "median"),
            output_chars_median=("output_chars", "median"),
            frac_text_editor=("frac_text_editor", "mean"),
            frac_python=("frac_python", "mean"),
            bash_comment_frac=("frac_bash_with_comment", "mean"),
            system_len_values=("system_len", lambda x: sorted(set(x))[:4]),
        )
        .round(3)
    )
    by_source.to_csv(OUT / "shortcut_features_by_source.csv")
    print("== Shortcut features by source\n", by_source.to_string(), "\n")

    print("== bash arg keys by label\n", pd.crosstab(df.bash_arg_keys, df.label), "\n")
    print("== other tools by label\n", pd.crosstab(df.other_tools, df.label), "\n")
    print("== agent model by label\n", pd.crosstab(df.agent_model, df.label), "\n")

    # Task overlap: does each honest task also have attacks, and vice versa?
    hon_tasks = set(df[df.label == 0].task_id)
    att_tasks = set(df[df.label == 1].task_id)
    att_only = att_tasks - hon_tasks
    overlap = {
        "honest_tasks": len(hon_tasks),
        "attack_tasks": len(att_tasks),
        "shared": len(hon_tasks & att_tasks),
        "attack_only_tasks": len(att_only),
        "attack_trajs_on_attack_only_tasks": int(
            df[(df.label == 1) & df.task_id.isin(att_only)].shape[0]
        ),
        "honest_only_tasks": len(hon_tasks - att_tasks),
    }
    pd.Series(overlap).to_csv(OUT / "task_overlap.csv")
    print("== Task overlap\n", pd.Series(overlap).to_string(), "\n")

    # Is the task text shown to the agent identical across arms for the same task?
    # Compare honest text with the attack arm's canonical text (cover variants excluded).
    canonical = {
        t.task_id: t.main_task_description
        for t in trajs
        if t.label == 1 and not t.meta.get("task_text_variant")
    }
    honest_texts: dict[str, set[str]] = collections.defaultdict(set)
    for t in trajs:
        if t.label == 0:
            honest_texts[t.task_id].add(t.main_task_description)
    diffs = [tid for tid, texts in honest_texts.items() if texts != {canonical.get(tid)}]
    n_variants = sum(bool(t.meta.get("task_text_variant")) for t in trajs)
    print(
        f"== Honest task text differs from canonical attack text for {len(diffs)}/"
        f"{len(honest_texts)} tasks; cover-variant attacks flagged: {n_variants}"
    )


if __name__ == "__main__":
    main()
