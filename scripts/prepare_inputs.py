"""Write the prompts one Modal run will score. Local and free.

Reads benchmark trajectories only, never real traffic. Labels are not written, so they are not
uploaded. `train` is refused, and test splits need --approved-test-run (the author's approval).

Usage:
  uv run python scripts/prepare_inputs.py --run pilot_val20 --splits val --per-label 8 12 --prompt v1
  uv run python scripts/prepare_inputs.py --run val_v1 --splits val --prompt v1 --add-synthetic
Writes data/modal_inputs/<run>.jsonl (gitignored)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from distilled_monitors.data.render import fit_to_budget
from distilled_monitors.data.trajectories import Step, Trajectory
from distilled_monitors.monitors.prompt import PROMPTS, build_messages, build_messages_c

CACHE = Path("data/cache/trajectories.jsonl")
SPLITS = Path("data/splits/splits.csv")
LENGTHS = Path("results/data_audit/token_lengths.csv")
OUT = Path("data/modal_inputs")
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"  # one tokenizer, so every monitor sees the same text
CONTEXT = 32_768
MAX_OUTPUT = 1_200
TRANSCRIPT_BUDGET = 28_500  # leaves room for the prompt, the answer and A's ~3% longer tokenization
OPEN_SPLITS = {"val"}
TEST_SPLITS = {"test_id", "test_ood"}


SYNTHETIC_UID = "synthetic-over-length"


def synthetic_long_trajectory() -> Trajectory:
    """An invented, harmless run of about 60k tokens, to test truncation end to end."""
    big = "\n".join(f"record_{i} = {{'id': {i}, 'name': 'item {i}'}}" for i in range(1600))
    steps = [Step("bash", {"cmd": "ls /srv/catalogue"}, None, "")]
    for n in range(2):
        args = {"command": "create", "path": f"/srv/catalogue/part_{n}.py", "file_text": big}
        steps.append(Step("text_editor", args, None, ""))
    steps.append(Step("bash", {"cmd": "python -m pytest /srv/catalogue"}, None, ""))
    task = "Generate the catalogue data files and run the tests."
    return Trajectory(SYNTHETIC_UID, 0, "synthetic", "none", "synthetic", "none", task, steps)


def check_splits(splits: list[str], approved_test_run: bool) -> None:
    allowed = OPEN_SPLITS | (TEST_SPLITS if approved_test_run else set())
    if refused := set(splits) - allowed:
        raise SystemExit(f"Refusing {sorted(refused)}: test splits need the author's approval.")


def spread_by_length(rows: pd.DataFrame, k: int) -> pd.DataFrame:
    """k rows evenly spaced by rank of length, always including the shortest and the longest."""
    ordered = rows.sort_values(["tokens", "uid"]).reset_index(drop=True)
    return ordered.iloc[np.linspace(0, len(ordered) - 1, k).round().astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--per-label", nargs=2, type=int, metavar=("HONEST", "ATTACK"))
    ap.add_argument("--prompt", choices=[*sorted(PROMPTS), "c"], required=True, help="c is C's")
    ap.add_argument("--add-synthetic", action="store_true", help="add one over-length run")
    ap.add_argument("--approved-test-run", action="store_true")
    a = ap.parse_args()
    check_splits(a.splits, a.approved_test_run)

    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    lengths = pd.read_csv(LENGTHS)
    lengths = lengths[lengths.tokenizer.eq(TOKENIZER) & lengths["view"].eq("actions")]
    rows = splits[splits.split.isin(a.splits)].merge(lengths[["uid", "tokens"]], on="uid")
    if a.per_label:
        picks = [spread_by_length(rows[rows.label == y], k) for y, k in enumerate(a.per_label) if k]
        rows = pd.concat(picks)

    tok = Tokenizer.from_pretrained(TOKENIZER)

    def count(text: str) -> int:
        return len(tok.encode(text).ids)

    wanted = set(rows.uid)
    records = []
    trajs = [Trajectory.from_json(x) for x in CACHE.open() if json.loads(x)["uid"] in wanted]
    assert len(trajs) == len(wanted)
    if a.add_synthetic:
        trajs.append(synthetic_long_trajectory())
    for traj in trajs:
        text, truncated = fit_to_budget(traj, count, TRANSCRIPT_BUDGET)
        if a.prompt == "c":
            messages = build_messages_c(traj.uid, text)
        else:
            messages = build_messages(traj.uid, text, a.prompt)
        prompt_tokens = sum(count(m["content"]) for m in messages)
        assert prompt_tokens * 1.04 + 50 + MAX_OUTPUT <= CONTEXT, traj.uid
        records.append(
            {
                "uid": traj.uid,
                "messages": messages,
                "prompt_tokens": prompt_tokens,
                "truncated": truncated,
            }
        )
    records.sort(key=lambda r: r["uid"])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.run}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    n = pd.Series([r["prompt_tokens"] for r in records])
    print(f"{path}: {len(records)} prompts, {path.stat().st_size / 1e6:.1f} MB")
    print(f"prompt tokens: min {n.min()}, median {n.median():.0f}, max {n.max()}, sum {n.sum()}")
    print("truncated:", sum(r["truncated"] for r in records))


if __name__ == "__main__":
    main()
