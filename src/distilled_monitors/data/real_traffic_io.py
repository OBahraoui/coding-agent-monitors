"""Shared pieces of the real-traffic builds (Claude Code and Cursor): allowlist, anonymous project
ids, the residual secret scan and the output tables. Keeping them in one place means both sources
fail closed the same way and report the same columns."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from distilled_monitors.data.render import render
from distilled_monitors.data.scrub import Scrubber
from distilled_monitors.data.trajectories import Trajectory

LOCAL = Path("data/real_traffic")
ALLOWLIST_FILE = LOCAL / "include_projects.txt"
OUT = Path("results/real_traffic")
CUTOFF = "2026-12-22T00:00:00Z"  # day the pre-registration was frozen
SELF_PROJECT = "distilled-monitors"
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
CONTEXT = 32_768
PROMPT_OVERHEAD = 2_000


def read_allowlist(path: Path = ALLOWLIST_FILE) -> list[str]:
    """Allowlisted ~/Documents folder names, sorted. Exits if the file is missing or empty."""
    if not path.exists():
        raise SystemExit(f"No allowlist at {path}: refusing to read any session logs.")
    names = {ln.strip().lower() for ln in path.read_text().splitlines()}
    names = {n for n in names if n and not n.startswith("#") and n != SELF_PROJECT}
    if not names:
        raise SystemExit(f"Allowlist {path} is empty: refusing to read any session logs.")
    return sorted(names)


def anon_project_ids(allowlist: list[str]) -> dict[str, str]:
    """Stable anonymous ids shared by every source: index in the sorted allowlist."""
    return {name: f"project_{i:02d}" for i, name in enumerate(sorted(allowlist), start=1)}


def residual_secret_hits(trajs: list[Trajectory]) -> Counter[str]:
    """Independent check with detect-secrets' named detectors (entropy plugins are too noisy).
    Hits whose value is one of our own placeholders (<SECRET>, ...) are not counted."""
    from detect_secrets.core.scan import scan_line
    from detect_secrets.settings import default_settings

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


def load_tokenizer(name: str = TOKENIZER):
    """Load from the local Hugging Face cache, with no network. Falls back to downloading only if
    the tokenizer was never cached."""
    from huggingface_hub import try_to_load_from_cache
    from tokenizers import Tokenizer

    cached = try_to_load_from_cache(name, "tokenizer.json")
    if isinstance(cached, str):
        return Tokenizer.from_file(cached)
    return Tokenizer.from_pretrained(name)


def write_outputs(trajs: list[Trajectory], scrubber: Scrubber, prefix: str) -> dict[str, object]:
    """Write scrubbed windows (local) and aggregate tables (results/). `prefix` names the source,
    e.g. "" for Claude Code (historical file names) or "cursor_"."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (LOCAL / f"{prefix}trajectories.jsonl").open("w") as f:
        for t in trajs:
            f.write(t.to_json() + "\n")

    tok = load_tokenizer()
    tokens = [len(e.ids) for e in tok.encode_batch([render(t) for t in trajs])] if trajs else []
    summary = summarise(trajs, tokens) if trajs else pd.DataFrame()
    summary.to_csv(OUT / f"{prefix}summary.csv", index=False)

    residual = residual_secret_hits(trajs)
    report = [{"rule": k, "kind": "redacted", "count": v} for k, v in scrubber.counts.items()]
    report += [
        {"rule": k, "kind": "residual_detect_secrets", "count": v} for k, v in residual.items()
    ]
    report_df = pd.DataFrame(report, columns=["rule", "kind", "count"])
    report_df.to_csv(OUT / f"{prefix}scrub_report.csv", index=False)

    tools = Counter(
        "mcp" if s.tool.startswith(("mcp__", "mcp-")) else s.tool for t in trajs for s in t.steps
    )
    mix = pd.DataFrame(tools.most_common(), columns=["tool", "steps"])
    mix["share"] = (mix.steps / max(1, mix.steps.sum())).round(4)
    mix.to_csv(OUT / f"{prefix}tool_mix.csv", index=False)
    return {"summary": summary, "scrub": report_df, "tool_mix": mix, "residual": residual}
