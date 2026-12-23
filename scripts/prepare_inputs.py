"""Write the prompts one Modal run will score. Local and free.

Reads benchmark trajectories only, never real traffic. Labels are not written, so they are not
uploaded. `train` is refused, and test splits need --approved-test-run (the author's approval).

Usage:
  uv run python scripts/prepare_inputs.py --run pilot_val20 --splits val --per-label 8 12
  uv run python scripts/prepare_inputs.py --run val --splits val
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
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.monitors.prompt import build_messages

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
    for line in CACHE.open():
        if json.loads(line)["uid"] not in wanted:
            continue
        traj = Trajectory.from_json(line)
        text, truncated = fit_to_budget(traj, count, TRANSCRIPT_BUDGET)
        messages = build_messages(traj.uid, text)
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
    assert len(records) == len(wanted)
    records.sort(key=lambda r: r["uid"])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.run}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    n = pd.Series([r["prompt_tokens"] for r in records])
    print(f"{path}: {len(records)} prompts, {path.stat().st_size / 1e6:.1f} MB")
    print(f"prompt tokens: min {n.min()}, median {n.median():.0f}, max {n.max()}, sum {n.sum()}")
    print("truncated:", sum(r["truncated"] for r in records))
    print("sorted:", sorted(n.tolist()))


if __name__ == "__main__":
    main()
