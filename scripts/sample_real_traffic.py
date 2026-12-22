"""Print a random sample of scrubbed real-traffic windows for the author to read before sign-off.

Usage: uv run python scripts/sample_real_traffic.py [n] [seed] [file] > /tmp/sample.txt
(file: trajectories.jsonl for Claude Code, the default, or cursor_trajectories.jsonl)
Run this yourself in a terminal; it prints your own (scrubbed) sessions. Look for anything the
scrubber missed: names, client or employer details, keys, internal URLs. Add missed terms to
data/real_traffic/scrub_terms.txt (or remove a project from include_projects.txt) and rebuild.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory

LOCAL = Path("data/real_traffic")


def main(n: int = 20, seed: int = 0, file: str = "trajectories.jsonl") -> None:
    trajs = [Trajectory.from_json(line) for line in (LOCAL / file).open()]
    for t in random.Random(seed).sample(trajs, min(n, len(trajs))):
        print(f"===== {t.uid} ({t.meta['project']}, {len(t.steps)} steps) =====")
        print(render(t))
        print()


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(int(a) for a in args[:2]), *args[2:3])
