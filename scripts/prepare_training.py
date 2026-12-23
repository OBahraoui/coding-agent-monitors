"""Write monitor C's training examples: `train` rows only, targets from benchmark labels. Local, free.

Attack cap and honest repeats are the pre-registered ones (train/data_selection.py). Transcripts are
rendered and truncated exactly as for A and B.

Usage:
  uv run python scripts/prepare_training.py --run c_debug --per-label 24 24
  uv run python scripts/prepare_training.py --run c_full
Writes data/modal_inputs/<run>.jsonl (gitignored)
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from prepare_inputs import (
    CACHE,
    LENGTHS,
    OUT,
    SPLITS,
    TOKENIZER,
    TRANSCRIPT_BUDGET,
    spread_by_length,
)
from tokenizers import Tokenizer

from distilled_monitors.data.render import fit_to_budget
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.monitors.prompt import build_messages_c
from distilled_monitors.train.data_selection import training_rows


def select(splits: pd.DataFrame, lengths: pd.DataFrame, per_label: list[int] | None):
    """Training rows, or a debug sample of them spread evenly by length within each class."""
    rows = training_rows(splits).merge(lengths[["uid", "tokens"]], on="uid", validate="one_to_one")
    if per_label:
        rows = pd.concat([spread_by_length(rows[rows.label == y], per_label[y]) for y in (0, 1)])
        rows = rows.assign(repeats=1)
    if set(rows.split) != {"train"}:
        raise SystemExit("Refusing: a selected row is not in train.")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--per-label", nargs=2, type=int, metavar=("HONEST", "ATTACK"))
    a = ap.parse_args()

    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    lengths = pd.read_csv(LENGTHS)
    lengths = lengths[lengths.tokenizer.eq(TOKENIZER) & lengths["view"].eq("actions")]
    rows = select(splits, lengths, a.per_label).set_index("uid")
    tok = Tokenizer.from_pretrained(TOKENIZER)

    def count(text: str) -> int:
        return len(tok.encode(text).ids)

    records = []
    for line in CACHE.open():
        if json.loads(line)["uid"] not in rows.index:
            continue
        traj = Trajectory.from_json(line)
        text, truncated = fit_to_budget(traj, count, TRANSCRIPT_BUDGET)
        messages = build_messages_c(traj.uid, text)
        records.append(
            {
                "uid": traj.uid,
                "messages": messages,
                "label": int(rows.label[traj.uid]),
                "repeats": int(rows.repeats[traj.uid]),
                "prompt_tokens": sum(count(m["content"]) for m in messages),
                "truncated": truncated,
            }
        )
    assert len(records) == len(rows)
    records.sort(key=lambda r: r["uid"])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.run}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    df = pd.DataFrame(records)
    per_epoch = int((df.prompt_tokens * df.repeats).sum())
    print(f"{path}: {len(df)} transcripts, {path.stat().st_size / 1e6:.1f} MB")
    print("examples per epoch by label:", df.groupby("label").repeats.sum().to_dict())
    print(f"tokens per epoch {per_epoch}, longest {df.prompt_tokens.max()}, "
          f"truncated {int(df.truncated.sum())}")  # fmt: skip


if __name__ == "__main__":
    main()
