"""Build the Cursor part of the real-traffic honest test set. Runs locally: no network, no API.

Usage: HF_HUB_OFFLINE=1 uv run python scripts/build_cursor_traffic.py

Reads Cursor's local storage read-only (see src/distilled_monitors/data/cursor_history.py) for the
projects in the gitignored allowlist data/real_traffic/include_projects.txt (same file and same
fail-closed rule as the Claude Code build). Chats are reached only through composerHeaders rows of
allowlisted workspaces. Writes:
- data/real_traffic/cursor_trajectories.jsonl  scrubbed windows, source="cursor" (gitignored)
- data/real_traffic/cursor_project_map.csv     project -> anonymous id, workspace ids (gitignored)
- results/real_traffic/cursor_summary.csv, cursor_scrub_report.csv, cursor_tool_mix.csv
- results/real_traffic/cursor_coverage.csv     per project: chats, exclusions, edit rebuild checks
"""

from __future__ import annotations

import json
import sqlite3
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from distilled_monitors.data.cursor_history import (
    CURSOR_USER,
    ReadOnlyCursorStore,
    read_chat,
    workspace_ids,
)
from distilled_monitors.data.real_traffic import episode_to_trajectories
from distilled_monitors.data.real_traffic_io import (
    CUTOFF,
    LOCAL,
    OUT,
    anon_project_ids,
    read_allowlist,
    write_outputs,
)
from distilled_monitors.data.scrub import Scrubber, load_local_terms
from distilled_monitors.data.trajectories import Trajectory

DOCUMENTS = Path.home() / "Documents"
STORAGE = CURSOR_USER / "workspaceStorage"
GLOBAL_DB = CURSOR_USER / "globalStorage" / "state.vscdb"


def legacy_chat_count(workspace_id: str, listed: set[str]) -> int:
    """Chats listed only in the allowlisted workspace's own (older-format) index, not in
    composerHeaders. Counted, never read: the run rules map chats via composerHeaders only."""
    path = STORAGE / workspace_id / "state.vscdb"
    if not path.exists():
        return 0
    con = sqlite3.connect(f"file:{urllib.request.pathname2url(str(path))}?mode=ro", uri=True)
    row = con.execute("select value from ItemTable where key = 'composer.composerData'").fetchone()
    con.close()
    composers = (json.loads(row[0]) if row else {}).get("allComposers") or []
    return len({c.get("composerId") for c in composers} - listed - {None})


def main() -> None:
    allow = read_allowlist()
    anon = anon_project_ids(allow)
    coverage: dict[str, Counter] = defaultdict(Counter)
    workspaces: dict[str, Path] = {}
    ws_project: dict[str, str] = {}
    for name in allow:
        folder = DOCUMENTS / name
        if not folder.is_dir():
            coverage[name]["gap:no_project_folder"] += 1
            continue
        ids = workspace_ids(folder, STORAGE)
        if not ids:
            coverage[name]["gap:no_cursor_workspace"] += 1
        for wid in ids:
            workspaces[wid] = folder
            ws_project[wid] = name
    if not workspaces:
        raise SystemExit("No allowlisted Cursor workspaces found.")

    store = ReadOnlyCursorStore(GLOBAL_DB, workspaces)
    headers = store.headers()
    listed: dict[str, set[str]] = defaultdict(set)
    for h in headers:
        listed[h.workspace_id].add(h.composer_id)
    for wid, name in ws_project.items():
        coverage[name]["chats_in_composerHeaders"] += len(listed[wid])
        coverage[name]["gap:legacy_chats_not_read"] += legacy_chat_count(wid, listed[wid])

    scrubber = Scrubber(load_local_terms())
    trajs: list[Trajectory] = []
    for h in sorted(headers, key=lambda h: h.composer_id):
        name = ws_project[h.workspace_id]
        if h.is_subagent:
            coverage[name]["skip:subagent_chat"] += 1
            continue
        result = read_chat(store, h)
        coverage[name].update(result.stats)
        episodes = [e for e in result.episodes if e.timestamp < CUTOFF]
        coverage[name]["chats_with_episodes"] += bool(episodes)
        coverage[name]["episodes"] += len(episodes)
        for k, ep in enumerate(episodes):
            trajs.extend(episode_to_trajectories(ep, k, anon[name], scrubber, source="cursor"))
    for t in trajs:
        coverage[next(n for n, a in anon.items() if a == t.meta["project"])]["windows"] += 1

    out = write_outputs(trajs, scrubber, prefix="cursor_")
    cov = pd.DataFrame(coverage).T.fillna(0).astype(int)
    cov.index = [anon[n] for n in cov.index]
    cov = cov.sort_index().rename_axis("project")
    cov = cov[sorted(cov.columns)]
    cov.to_csv(OUT / "cursor_coverage.csv")
    pd.DataFrame(
        [{"project_dir": n, "anon_id": anon[n], "workspace_id": w} for w, n in ws_project.items()]
    ).to_csv(LOCAL / "cursor_project_map.csv", index=False)

    print(out["summary"].to_string(index=False))
    print(cov.T.to_string())
    print(out["scrub"].to_string(index=False))
    print(out["tool_mix"].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
