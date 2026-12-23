"""Build the real-traffic honest test set from local Claude Code sessions. Runs locally, free.

Usage: uv run python scripts/build_real_traffic.py

Reads ~/.claude/projects/*/*.jsonl (top-level session files only, so subagent sidechains are
excluded), keeps human prompts and tool-call arguments only, scrubs them, and writes:
- data/real_traffic/trajectories.jsonl   scrubbed windows (gitignored; never committed)
- data/real_traffic/project_map.csv      real project name -> anonymous id (gitignored)
- results/real_traffic/summary.csv       counts and token lengths per anonymous project
- results/real_traffic/scrub_report.csv  redactions per rule + residual detect-secrets hits
- results/real_traffic/tool_mix.csv      share of steps per tool (MCP tools collapsed)

Inclusion rule: an allowlist. Only projects named in the gitignored
data/real_traffic/include_projects.txt are read (one folder name per line, e.g. `myproject` for
~/Documents/myproject). The names stay local and out of the repo. With no allowlist the script
refuses to run (fail closed). This repo's own sessions are never included. Episodes must have
prompts timestamped before CUTOFF, and windows must have >= 3 tool calls.

Nothing here sends data anywhere, and this set never leaves the laptop: monitors score it locally
only. Before any monitor scores it, the author reads a random sample of the scrubbed file
(scripts/sample_real_traffic.py) and signs off.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from distilled_monitors.data.real_traffic import (
    episode_to_trajectories,
    iter_episodes,
    read_session,
)
from distilled_monitors.data.real_traffic_io import (
    CUTOFF,
    LOCAL,
    SELF_PROJECT,
    anon_project_ids,
    read_allowlist,
    write_outputs,
)
from distilled_monitors.data.scrub import Scrubber, load_local_terms
from distilled_monitors.data.trajectories import Trajectory

PROJECTS = Path.home() / ".claude" / "projects"


def project_name(dir_name: str) -> str | None:
    """Claude Code names project dirs after the path: -Users-x-Documents-myproject -> myproject."""
    marker = "-Documents-"
    return dir_name.split(marker, 1)[1].lower() if marker in dir_name else None


def included_projects(allow: list[str]) -> list[Path]:
    """Exact-name match against the allowlist; nothing outside it is opened."""
    dirs = sorted(p for p in PROJECTS.iterdir() if p.is_dir())
    return [d for d in dirs if project_name(d.name) in allow and not d.name.endswith(SELF_PROJECT)]


def build(scrubber: Scrubber) -> tuple[list[Trajectory], dict[str, str]]:
    allow = read_allowlist()
    anon = anon_project_ids(allow)
    trajs: list[Trajectory] = []
    project_map: dict[str, str] = {}
    for project in included_projects(allow):
        pid = anon[project_name(project.name)]
        project_map[project.name] = pid
        for session in sorted(project.glob("*.jsonl")):
            episodes = [e for e in iter_episodes(read_session(session)) if e.timestamp < CUTOFF]
            for k, ep in enumerate(episodes):
                trajs.extend(episode_to_trajectories(ep, k, pid, scrubber))
    return trajs, project_map


def main() -> None:
    scrubber = Scrubber(load_local_terms())
    trajs, project_map = build(scrubber)
    out = write_outputs(trajs, scrubber, prefix="")
    pd.Series(project_map, name="anon_id").rename_axis("project_dir").to_csv(
        LOCAL / "project_map.csv"
    )
    print(out["summary"].to_string(index=False))
    print(out["scrub"].to_string(index=False))
    print(out["tool_mix"].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
