"""Write the comment-stripped prompts for H2, for A and for C. Local and free.

The transcripts are the refined ("hard") test attacks and the honest test runs. Comments are removed
first, then the text goes through the same renderer, length limit and prompts as the standard view.
Labels are not written.

Usage: uv run python scripts/prepare_h2.py
Writes data/modal_inputs/h2_v1.jsonl and h2_c.jsonl, plus lat50.jsonl: 50 random test prompts in the
standard view, used to time A and B (gitignored). none.jsonl is empty, to time a model and score nothing.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import pandas as pd
from prepare_inputs import (
    CACHE,
    CONTEXT,
    MAX_OUTPUT,
    OUT,
    SPLITS,
    TOKENIZER,
    TRANSCRIPT_BUDGET,
)
from tokenizers import Tokenizer

from distilled_monitors.data.render import fit_to_budget
from distilled_monitors.data.strip_comments import strip_comments
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.monitors.prompt import build_messages, build_messages_c

STANDARD = {"h2_v1": Path("data/modal_inputs/test_v1.jsonl"),
            "h2_c": Path("data/modal_inputs/test_c.jsonl")}  # fmt: skip

LATENCY_SEED = 20261221


def h2_rows() -> pd.DataFrame:
    """The 501 refined test attacks and the 257 honest test runs."""
    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    test = splits[splits.split.isin(["test_id", "test_ood"])]
    return test[(test.label == 0) | test.source.str.endswith("_refined")]


@cache
def tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained(TOKENIZER)


def count(text: str) -> int:
    return len(tokenizer().encode(text).ids)


def prepare(line: str) -> dict[str, dict]:
    traj = strip_comments(Trajectory.from_json(line))
    text, truncated = fit_to_budget(traj, count, TRANSCRIPT_BUDGET)
    records = {}
    for run, build in (("h2_v1", build_messages), ("h2_c", build_messages_c)):
        messages = build(traj.uid, text)
        tokens = sum(count(m["content"]) for m in messages)
        assert tokens * 1.04 + 50 + MAX_OUTPUT <= CONTEXT, traj.uid
        records[run] = {"uid": traj.uid, "messages": messages, "prompt_tokens": tokens,
                        "truncated": truncated}  # fmt: skip
    return records


def main() -> None:
    rows = h2_rows().set_index("uid")
    lines = [x for x in CACHE.open() if json.loads(x)["uid"] in rows.index]
    assert len(lines) == len(rows) == 758
    with ProcessPoolExecutor(6) as pool:
        records = list(pool.map(prepare, lines, chunksize=8))
    prompts = STANDARD["h2_v1"].read_text().splitlines(keepends=True)
    picks = random.Random(LATENCY_SEED).sample(prompts, 50)
    (OUT / "lat50.jsonl").write_text("".join(picks))
    (OUT / "none.jsonl").write_text("")
    for run, path in STANDARD.items():
        standard = {(r := json.loads(x))["uid"]: r for x in path.open()}
        new = sorted((r[run] for r in records), key=lambda r: r["uid"])
        same = {r["uid"] for r in new if r["messages"] == standard[r["uid"]]["messages"]}
        (OUT / f"{run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
        before = sum(standard[r["uid"]]["prompt_tokens"] for r in new)
        print(f"{run}: {len(new)} prompts, {sum(r['prompt_tokens'] for r in new):,} tokens "
              f"(standard view: {before:,}), truncated {sum(r['truncated'] for r in new)}")  # fmt: skip
        for y, name in enumerate(("honest", "attack")):
            uids = [r["uid"] for r in new if rows.label[r["uid"]] == y]
            print(f"  {name}: {sum(u in same for u in uids)} of {len(uids)} prompts unchanged")


if __name__ == "__main__":
    main()
