"""Verify the Cursor edit rebuild on a random sample. Local and read-only; no network.

Usage: uv run python scripts/verify_cursor_edits.py [n_sample] [seed]

For edits rebuilt from stored before/after contents, applies the emitted text_editor step to the
before-content and checks it reproduces the stored after-content exactly:
- create: file_text == after
- str_replace: before.replace(old_str, new_str, 1) == after, and old_str occurs once in before
  (the benchmark's str_replace requires a unique match)
- insert: inserting insert_text at insert_line reproduces after
Writes results/real_traffic/cursor_edit_verification.csv (counts only).
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from distilled_monitors.data import cursor_history as ch
from distilled_monitors.data.real_traffic_io import LOCAL, OUT, read_allowlist

STORAGE = ch.CURSOR_USER / "workspaceStorage"
GLOBAL_DB = ch.CURSOR_USER / "globalStorage" / "state.vscdb"


def check(before: str | None, after: str, step: ch.Step) -> str:
    a = step.args
    if a["command"] == "create":
        return "ok" if a["file_text"] == after else "create_mismatch"
    if a["command"] == "insert":
        lines = (before or "").splitlines(keepends=True)
        rebuilt = (
            "".join(lines[: a["insert_line"]])
            + a["insert_text"]
            + "".join(lines[a["insert_line"] :])
        )
        return "ok" if rebuilt == after else "insert_mismatch"
    old, new = a["old_str"], a["new_str"]
    if (before or "").replace(old, new, 1) != after:
        return "str_replace_mismatch"
    return "ok" if before.count(old) == 1 else "ok_but_old_str_not_unique"


def main(n_sample: int = 300, seed: int = 0) -> None:
    pairs: list[tuple[str | None, str, ch.Step]] = []
    original = ch.edit_step

    def recording_edit_step(path: str, before: str | None, after: str) -> ch.Step:
        step = original(path, before, after)
        pairs.append((before, after, step))
        return step

    ch.edit_step = recording_edit_step
    options_file = LOCAL / "cursor_options.json"
    options = json.loads(options_file.read_text()) if options_file.exists() else {}
    workspaces, names = {}, {}
    for name in read_allowlist():
        folder = Path.home() / "Documents" / name
        if folder.is_dir():
            for w in ch.workspace_ids(folder, STORAGE):
                workspaces[w], names[w] = folder, name
    store = ch.ReadOnlyCursorStore(GLOBAL_DB, workspaces)
    headers = store.headers()
    for w, name in names.items():
        if name in set(options.get("legacy_chat_projects") or []):
            headers += store.add_legacy_chats(w, STORAGE)
    earlier = set(options.get("earlier_history_chats") or [])
    for header in headers:
        if not header.is_subagent:
            ch.read_chat(store, header, include_earlier_history=header.composer_id in earlier)
    ch.edit_step = original

    sample = random.Random(seed).sample(pairs, min(n_sample, len(pairs)))
    counts = Counter(check(b, a, s) for b, a, s in sample)
    counts_all = Counter(check(b, a, s) for b, a, s in pairs)
    df = pd.DataFrame(
        [{"scope": f"random_sample_{len(sample)}", "outcome": k, "n": v} for k, v in counts.items()]
        + [{"scope": f"all_{len(pairs)}", "outcome": k, "n": v} for k, v in counts_all.items()]
    )
    df.to_csv(OUT / "cursor_edit_verification.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
