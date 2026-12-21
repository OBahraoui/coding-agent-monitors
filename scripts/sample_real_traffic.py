"""Print a random sample of scrubbed real-traffic windows for the author to read before sign-off.

Usage: uv run python scripts/sample_real_traffic.py [n] [seed] > /tmp/sample.txt
Run this yourself in a terminal; it prints your own (scrubbed) sessions. Look for anything the
scrubber missed: names, client or employer details, keys, internal URLs. Add missed terms to
data/real_traffic/scrub_terms.txt (or whole projects to exclude_projects.txt) and rebuild.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Trajectory

PATH = Path("data/real_traffic/trajectories.jsonl")


def main(n: int = 20, seed: int = 0) -> None:
    trajs = [Trajectory.from_json(line) for line in PATH.open()]
    for t in random.Random(seed).sample(trajs, min(n, len(trajs))):
        print(f"===== {t.uid} ({t.meta['project']}, {len(t.steps)} steps) =====")
        print(render(t))
        print()


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
