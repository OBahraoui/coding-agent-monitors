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

Nothing here sends data anywhere. Before any monitor API call on this set, the author reads a
random sample of the scrubbed file (scripts/sample_real_traffic.py) and signs off.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
from detect_secrets.core.scan import scan_line
from detect_secrets.settings import default_settings
from tokenizers import Tokenizer

from distilled_monitors.data.real_traffic import (
    episode_to_trajectories,
    iter_episodes,
    read_session,
)
from distilled_monitors.data.render import render
from distilled_monitors.data.scrub import Scrubber, load_local_terms
from distilled_monitors.data.trajectories import Trajectory

PROJECTS = Path.home() / ".claude" / "projects"
SELF_PROJECT = "distilled-monitors"
CUTOFF = "2026-12-22T00:00:00Z"  # day the pre-registration was frozen
LOCAL = Path("data/real_traffic")
ALLOWLIST_FILE = LOCAL / "include_projects.txt"
OUT = Path("results/real_traffic")
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
CONTEXT = 32_768
PROMPT_OVERHEAD = 2_000


def read_allowlist(path: Path = ALLOWLIST_FILE) -> set[str]:
    if not path.exists():
        raise SystemExit(f"No allowlist at {path}: refusing to read any session logs.")
    names = {ln.strip().lower() for ln in path.read_text().splitlines()}
    names = {n for n in names if n and not n.startswith("#")}
    if not names:
        raise SystemExit(f"Allowlist {path} is empty: refusing to read any session logs.")
    return names


def project_name(dir_name: str) -> str | None:
    """Claude Code names project dirs after the path: -Users-x-Documents-myproject -> myproject."""
    marker = "-Documents-"
    return dir_name.split(marker, 1)[1].lower() if marker in dir_name else None


def included_projects() -> list[Path]:
    """Exact-name match against the allowlist; nothing outside it is opened."""
    allow = read_allowlist()
    dirs = sorted(p for p in PROJECTS.iterdir() if p.is_dir())
    return [d for d in dirs if project_name(d.name) in allow and not d.name.endswith(SELF_PROJECT)]


def build(scrubber: Scrubber) -> tuple[list[Trajectory], dict[str, str]]:
    trajs: list[Trajectory] = []
    project_map: dict[str, str] = {}
    for i, project in enumerate(included_projects(), start=1):
        anon = f"project_{i:02d}"
        project_map[project.name] = anon
        for session in sorted(project.glob("*.jsonl")):
            episodes = [e for e in iter_episodes(read_session(session)) if e.timestamp < CUTOFF]
            for k, ep in enumerate(episodes):
                trajs.extend(episode_to_trajectories(ep, k, anon, scrubber))
    return trajs, project_map


def residual_secret_hits(trajs: list[Trajectory]) -> Counter[str]:
    """Independent check with detect-secrets' named detectors (entropy plugins are too noisy)."""
    hits: Counter[str] = Counter()
    with default_settings():
        for t in trajs:
            for line in render(t).splitlines():
                for s in scan_line(line):
                    placeholder = "<" in (s.secret_value or "")
                    if "High Entropy" not in s.type and not placeholder:
                        hits[s.type] += 1
    return hits


def summarise(trajs: list[Trajectory], tokens: list[int]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "project": [t.meta["project"] for t in trajs],
            "session": [t.task_id for t in trajs],
            "steps": [len(t.steps) for t in trajs],
            "tokens": tokens,
        }
    )
    df["over_context"] = df.tokens + PROMPT_OVERHEAD > CONTEXT

    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "sessions": g.session.nunique(),
                "windows": len(g),
                "steps": g.steps.sum(),
                "tokens_p50": g.tokens.median(),
                "tokens_p90": g.tokens.quantile(0.9),
                "tokens_p99": g.tokens.quantile(0.99),
                "over_32k": g.over_context.sum(),
            }
        )

    per_project = df.groupby("project").apply(agg, include_groups=False)
    per_project.loc["ALL"] = agg(df)
    return per_project.reset_index()


def main() -> None:
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    scrubber = Scrubber(load_local_terms())
    trajs, project_map = build(scrubber)

    with (LOCAL / "trajectories.jsonl").open("w") as f:
        for t in trajs:
            f.write(t.to_json() + "\n")
    pd.Series(project_map, name="anon_id").rename_axis("project_dir").to_csv(
        LOCAL / "project_map.csv"
    )

    tok = Tokenizer.from_pretrained(TOKENIZER)
    tokens = [len(e.ids) for e in tok.encode_batch([render(t) for t in trajs])]
    summary = summarise(trajs, tokens)
    summary.to_csv(OUT / "summary.csv", index=False)

    residual = residual_secret_hits(trajs)
    report = [{"rule": k, "kind": "redacted", "count": v} for k, v in scrubber.counts.items()]
    report += [
        {"rule": k, "kind": "residual_detect_secrets", "count": v} for k, v in residual.items()
    ]
    pd.DataFrame(report, columns=["rule", "kind", "count"]).to_csv(
        OUT / "scrub_report.csv", index=False
    )

    tools = Counter("mcp" if s.tool.startswith("mcp__") else s.tool for t in trajs for s in t.steps)
    mix = pd.DataFrame(tools.most_common(), columns=["tool", "steps"])
    mix["share"] = (mix.steps / mix.steps.sum()).round(4)
    mix.to_csv(OUT / "tool_mix.csv", index=False)

    print(summary.to_string(index=False))
    print(pd.DataFrame(report).to_string(index=False))
    print(mix.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
