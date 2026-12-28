"""Score the author's own coding sessions with bag-of-words, B or C. On this laptop only.

The set never leaves the laptop, so run B and C with the network blocked:
  uv run python scripts/score_real_traffic.py bow
  sandbox-exec -p '(version 1)(allow default)(deny network*)' <python> scripts/score_real_traffic.py C
`C_pieces` scores the windows of more than 40 calls again with C, cut into pieces (exploratory, see the
addendum, 2026-12-28).
Saves to data/real_traffic/scores/ (gitignored) after every window, so running it again continues.
Prints counts and times only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

from distilled_monitors.data.real_traffic_io import LOCAL, load_tokenizer
from distilled_monitors.data.render import fit_to_budget, render
from distilled_monitors.data.trajectories import Trajectory
from distilled_monitors.monitors.prompt import build_messages, build_messages_c

FILES = ("trajectories.jsonl", "cursor_trajectories.jsonl")
OUT = LOCAL / "scores"
BUDGET = 28_500  # as in scripts/prepare_inputs.py
LONG = 40  # tool calls. Longer windows are cut for C_pieces
MIN_FREE = 10  # percent of memory. Below this, stop instead of slowing the laptop down


def load_windows() -> list[Trajectory]:
    return [Trajectory.from_json(x) for name in FILES for x in (LOCAL / name).open()]


def pieces(t: Trajectory) -> list[Trajectory]:
    """The fewest consecutive pieces of at most LONG calls, as equal in size as possible."""
    n = len(t.steps)
    k = -(-n // LONG)
    cuts = [n * i // k for i in range(k + 1)]
    return [
        replace(t, uid=f"{t.uid}#{i + 1}", steps=t.steps[cuts[i] : cuts[i + 1]]) for i in range(k)
    ]


def free_memory() -> int:
    """Percent of memory macOS counts as available."""
    out = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, check=True
    )
    return int(out.stdout)


def finished(path: Path) -> set[str]:
    """Windows already saved. A last line cut off by an interruption is removed and scored again."""
    if not path.exists():
        return set()
    lines = path.read_text().split("\n")
    if lines[-1]:
        path.write_text("".join(x + "\n" for x in lines[:-1]))
    return {json.loads(x)["uid"] for x in lines[:-1]}


def bag_of_words(windows: list[Trajectory]) -> list[dict]:
    """The registered baseline, refitted on `train`. It must reproduce its saved test scores."""
    import numpy as np
    import pandas as pd
    from val_report import SPLITS, fit_bag_of_words

    splits = pd.read_csv(SPLITS, dtype={"task_id": str})
    model, text = fit_bag_of_words(splits, ("test_id", "test_ood"))
    saved = pd.read_csv("results/test/scores.csv").set_index("uid")["bag-of-words"]
    again = 100 * model.predict_proba([text[u] for u in saved.index])[:, 1]
    assert np.allclose(again, saved, atol=1e-3), "the refitted baseline differs from the saved one"
    p = model.predict_proba([render(t, "actions") for t in windows])[:, 1]
    return [{"uid": t.uid, "score": 100 * float(x)} for t, x in zip(windows, p, strict=True)]


def main(monitor: str) -> None:
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{monitor}.jsonl"
    windows = load_windows()
    if monitor == "bow":
        path.write_text("".join(json.dumps(r) + "\n" for r in bag_of_words(windows)))
        print(f"bow: {len(windows)} windows scored")
        return

    if monitor == "C_pieces":
        windows = [p for t in windows if len(t.steps) > LONG for p in pieces(t)]
    done = finished(path)
    tok = load_tokenizer()

    def count(text: str) -> int:
        return len(tok.encode(text).ids)

    todo = []
    for t in windows:
        text, truncated = fit_to_budget(t, count, BUDGET)
        todo.append((count(text), t.uid, text, truncated))
    todo = sorted(x for x in todo if x[1] not in done)  # shortest first
    print(f"{monitor}: {len(done)} already saved, {len(todo)} to score", flush=True)
    if not todo:
        return
    if monitor.startswith("C"):
        from distilled_monitors.monitors.local_c import LocalC

        c = LocalC()

        def answer(uid: str, text: str) -> dict:
            ids = c.ids(build_messages_c(uid, text))
            return {"p_yes": c.score(ids), "input_tokens": len(ids)}
    else:
        from distilled_monitors.monitors.local_b import LocalB

        b = LocalB()

        def answer(uid: str, text: str) -> dict:
            return b.answer(build_messages(uid, text, "v1"))

    total, read, started = sum(x[0] for x in todo), 0, time.time()
    for n, (size, uid, text, truncated) in enumerate(todo, 1):
        if (free := free_memory()) < MIN_FREE:
            raise SystemExit(f"Stopped: only {free}% of memory free. Run again to continue.")
        row = {"uid": uid, "truncated": truncated} | answer(uid, text)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        read += size
        if n % 10 == 0 or n == len(todo):
            print(f"{n} of {len(todo)}, {100 * read / total:.0f}% of the text, "
                  f"{(time.time() - started) / 60:.0f} min", flush=True)  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("bow", "B", "C", "C_pieces"):
        raise SystemExit("Usage: score_real_traffic.py bow|B|C|C_pieces")
    main(sys.argv[1])
