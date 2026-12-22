"""Recover Cursor agent history (prompts, commands, file reads and edits) from Cursor's local SQLite
storage, for allowlisted workspaces only.

Storage layout (Cursor, 2026; verified on the allowlisted workspaces):
- workspaceStorage/<id>/workspace.json names the folder. <id> = md5(folder path + folder birthtime
  in ms); some folders round the birthtime, some floor it, so both are tried and the candidate is
  accepted only if its workspace.json names exactly that folder.
- globalStorage/state.vscdb, shared by ALL workspaces:
  - table composerHeaders(composerId, workspaceId, isSubagent, isArchived, value) maps chats to
    workspaces; `value.workspaceIdentifier` repeats the workspace id and folder path.
  - table cursorDiskKV:
    - composerData:<cid>: chat metadata; `fullConversationHeadersOnly` is the ordered list of
      bubble ids in the conversation.
    - bubbleId:<cid>:<bid>: one message. type 1 = user, type 2 = assistant; tool calls are in
      `toolFormerData` (name, rawArgs/params, result, status).
    - ofsContent:<cid>:<file uri>: each file's content when the chat first touched it ("" = file
      did not exist).
    - composer.content.<hash>: file contents, referenced by an edit's result
      (beforeContentId/afterContentId).

Safety: the database is opened read-only (`mode=ro`, `PRAGMA query_only`). Chats are found only
through composerHeaders rows for allowlisted workspace ids, and every key read is checked against
that set of chats (`ReadOnlyCursorStore.get` raises otherwise). No query ever returns another
workspace's rows.

Faithfulness choices:
- Only bubbles in `fullConversationHeadersOnly` are used. Bubbles outside it are abandoned or
  regenerated runs, or stale duplicate copies of in-conversation tool calls; both are excluded and
  counted.
- Edits become `text_editor` steps built from the before and after file contents: `create` for a
  new file, otherwise one `str_replace` (or `insert`) covering the smallest changed line span.
  A missing before-snapshot is rebuilt from the previous edit of the same file in the chat, else
  from the chat's ofsContent baseline. Rebuilds are verified on edits that do have a stored
  before-snapshot.
- Subagent chats are excluded, matching the Claude Code build (sidechains excluded).
- Two opt-ins, both off unless named in the local options file (see build_cursor_traffic.py):
  older-format chats listed only in a workspace's own index (`add_legacy_chats`), and a chat's
  earlier history dated before its conversation list (`earlier_history`). Windows from either
  are tagged in their meta.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from distilled_monitors.data.real_traffic import Episode
from distilled_monitors.data.trajectories import Step

CURSOR_USER = Path.home() / "Library" / "Application Support" / "Cursor" / "User"
CONTENT_KEY = re.compile(r"composer\.content\.[0-9a-f]{32,128}")
SCOPED_PREFIXES = ("composerData", "bubbleId", "ofsContent")
DROP_ARG_FIELDS = {
    "toolCallId",
    "commandDescription",
    "parsingResult",
    "requestedSandboxPolicy",
    "instructions",
}


# ---------------------------------------------------------------- workspaces


def workspace_ids(folder: Path, storage: Path) -> list[str]:
    """Storage ids whose workspace.json names exactly `folder`. Reads only candidate dirs."""
    birth = os.stat(folder).st_birthtime * 1000
    ids = []
    for ms in sorted({int(birth), round(birth)}):
        wid = hashlib.md5(f"{folder}{ms}".encode()).hexdigest()
        meta = storage / wid / "workspace.json"
        if meta.exists() and json.loads(meta.read_text()).get("folder") == folder.as_uri():
            ids.append(wid)
    return ids


# ---------------------------------------------------------------- store


@dataclass(frozen=True)
class ChatHeader:
    composer_id: str
    workspace_id: str
    folder: Path
    is_subagent: bool
    is_archived: bool
    legacy: bool = False  # listed only in the workspace's own older-format index


class ReadOnlyCursorStore:
    """Read-only, allowlist-scoped access to Cursor's global state database."""

    def __init__(self, db_path: Path, workspaces: dict[str, Path]) -> None:
        if not workspaces:
            raise ValueError("No allowlisted workspaces: refusing to open Cursor storage.")
        uri = f"file:{urllib.request.pathname2url(str(db_path))}?mode=ro"
        self.db = sqlite3.connect(uri, uri=True)
        self.db.execute("PRAGMA query_only = ON")
        self.workspaces = dict(workspaces)  # workspace id -> folder
        self.allowed_chats: set[str] = set()
        self.rejected_headers: Counter[str] = Counter()

    def headers(self) -> list[ChatHeader]:
        """Chats of allowlisted workspaces, each verified against its own workspaceIdentifier."""
        marks = ",".join("?" * len(self.workspaces))
        rows = self.db.execute(
            "select composerId, workspaceId, isSubagent, isArchived, value from composerHeaders "
            f"where workspaceId in ({marks})",
            list(self.workspaces),
        ).fetchall()
        out = []
        for cid, wid, sub, archived, value in rows:
            folder = self.workspaces[wid]
            ident = (json.loads(value or "{}") or {}).get("workspaceIdentifier") or {}
            fs_path = (ident.get("uri") or {}).get("fsPath")
            if ident.get("id") != wid or fs_path != str(folder):
                self.rejected_headers["workspaceIdentifier mismatch"] += 1
                continue
            self.allowed_chats.add(cid)
            out.append(ChatHeader(cid, wid, folder, bool(sub), bool(archived)))
        return out

    def add_legacy_chats(self, workspace_id: str, storage: Path) -> list[ChatHeader]:
        """Chats listed only in an allowlisted workspace's own older-format index
        (`composer.composerData.allComposers` in workspaceStorage/<id>/state.vscdb).

        Fails closed: the workspace id must be allowlisted and its workspace.json must still name
        the allowlisted folder; a chat that composerHeaders assigns to another workspace is
        rejected."""
        folder = self.workspaces[workspace_id]
        meta = storage / workspace_id / "workspace.json"
        if json.loads(meta.read_text()).get("folder") != folder.as_uri():
            raise PermissionError(f"workspace.json no longer names {folder.name}")
        db_path = storage / workspace_id / "state.vscdb"
        uri = f"file:{urllib.request.pathname2url(str(db_path))}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        row = con.execute(
            "select value from ItemTable where key = 'composer.composerData'"
        ).fetchone()
        con.close()
        out = []
        for entry in (json.loads(row[0]) if row else {}).get("allComposers") or []:
            cid = entry.get("composerId")
            if not cid or cid in self.allowed_chats:
                continue
            owner = self.db.execute(
                "select workspaceId from composerHeaders where composerId = ?", (cid,)
            ).fetchone()
            if owner is not None and owner[0] != workspace_id:
                self.rejected_headers["legacy chat owned by another workspace"] += 1
                continue
            self.allowed_chats.add(cid)
            archived = bool(entry.get("isArchived"))
            out.append(ChatHeader(cid, workspace_id, folder, False, archived, legacy=True))
        return out

    def check_key(self, key: str) -> None:
        if CONTENT_KEY.fullmatch(key):
            return
        prefix, _, rest = key.partition(":")
        if prefix in SCOPED_PREFIXES and rest.split(":", 1)[0] in self.allowed_chats:
            return
        raise PermissionError(f"key outside the allowlisted chats: {key[:60]}")

    def get(self, key: str) -> str | None:
        self.check_key(key)
        row = self.db.execute("select value from cursorDiskKV where key = ?", (key,)).fetchone()
        return _text(row[0]) if row else None

    def scan(self, prefix: str, composer_id: str, filter_text: str = "") -> Iterator[tuple]:
        """(key, value) for keys `<prefix>:<composer_id>:...`; optional substring filter."""
        self.check_key(f"{prefix}:{composer_id}")
        lo, hi = f"{prefix}:{composer_id}:", f"{prefix}:{composer_id};"
        sql = "select key, value from cursorDiskKV where key >= ? and key < ?"
        params: list[str] = [lo, hi]
        if filter_text:
            sql += " and instr(value, ?) > 0"
            params.append(filter_text)
        for key, value in self.db.execute(sql, params):
            yield key, _text(value)


def _text(v: object) -> str | None:
    if v is None or isinstance(v, str):
        return v
    return bytes(v).decode("utf-8", "replace")


def _json(x: object) -> dict:
    if isinstance(x, dict):
        return x
    if isinstance(x, str) and x:
        try:
            v = json.loads(x)
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


# ---------------------------------------------------------------- edits


def changed_span(before: str, after: str) -> tuple[int, str, str]:
    """Smallest changed line span, widened by context lines until the old text occurs exactly
    once in `before` (str_replace needs a unique match). Returns (first line, 0-based; old; new)."""
    b, a = before.splitlines(keepends=True), after.splitlines(keepends=True)
    p = 0
    while p < min(len(b), len(a)) and b[p] == a[p]:
        p += 1
    s = 0
    while s < min(len(b), len(a)) - p and b[len(b) - 1 - s] == a[len(a) - 1 - s]:
        s += 1
    old = "".join(b[p : len(b) - s])
    while old and before.count(old) > 1 and (p > 0 or s > 0):
        p, s = max(p - 1, 0), max(s - 1, 0)
        old = "".join(b[p : len(b) - s])
    return p, old, "".join(a[p : len(a) - s])


def edit_step(path: str, before: str | None, after: str) -> Step:
    """A text_editor step equivalent to turning `before` into `after`."""
    if not before:
        return Step(
            "text_editor", {"command": "create", "path": path, "file_text": after}, None, ""
        )
    line, old, new = changed_span(before, after)
    if not old and new:
        args = {"command": "insert", "path": path, "insert_line": line, "insert_text": new}
        return Step("text_editor", args, None, "")
    args = {"command": "str_replace", "path": path, "old_str": old, "new_str": new}
    return Step("text_editor", args, None, "")


@dataclass
class FileStates:
    """Last known content per path within one chat, seeded from the chat's ofsContent baseline."""

    baseline: dict[str, str]
    current: dict[str, str] = field(default_factory=dict)
    unknown: set[str] = field(default_factory=set)  # changed by an edit whose result is not stored
    stats: Counter[str] = field(default_factory=Counter)

    def observe(self, path: str, after: str | None) -> None:
        if after is None:
            self.current.pop(path, None)
            self.unknown.add(path)
        else:
            self.current[path] = after
            self.unknown.discard(path)

    def predicted_before(self, path: str) -> tuple[str | None, str]:
        if path in self.unknown:
            return None, "unknown"
        if path in self.current:
            return self.current[path], "previous_edit"
        if path in self.baseline:
            return self.baseline[path], "ofs_baseline"
        return None, "unknown"

    def resolve_before(self, path: str, stored: str | None) -> str | None:
        predicted, how = self.predicted_before(path)
        if stored is not None:
            self.stats["before:stored"] += 1
            if predicted is None:
                self.stats["verify:no_prediction"] += 1
            else:
                self.stats[f"verify:{how}:{'match' if predicted == stored else 'mismatch'}"] += 1
            return stored
        self.stats[f"before:rebuilt_{how}"] += 1
        return predicted


# ---------------------------------------------------------------- tool calls


def tool_args(t: dict) -> dict:
    args = _json(t.get("rawArgs")) or _json(t.get("params"))
    return {k: v for k, v in args.items() if k not in DROP_ARG_FIELDS}


def absolute_path(args: dict, root: Path) -> str:
    keys = ("path", "file_path", "relativeWorkspacePath", "target_file", "targetFile")
    p = next((args[k] for k in keys if isinstance(args.get(k), str) and args[k]), "")
    if p and not p.startswith("/"):
        p = str(root / p)
    return p


def tool_step(store: ReadOnlyCursorStore, t: dict, root: Path, files: FileStates) -> Step:
    name = str(t.get("name") or "")
    args = tool_args(t)
    if name.startswith("run_terminal_command") or name == "run_terminal_cmd":
        return Step("bash", {"cmd": args.get("command", "")}, None, "")
    if name.startswith("read_file"):
        new = {"command": "view", "path": absolute_path(args, root)}
        if "offset" in args or "limit" in args:
            start = int(args.get("offset") or 1)
            new["view_range"] = [start, start + int(args.get("limit") or 2000) - 1]
        return Step("text_editor", new, None, "")
    if name.startswith("edit_file") or name in EDIT_TOOLS:
        return _edit(store, t, args, root, files)
    return Step(name, args, None, "")


EDIT_TOOLS = ("search_replace", "write", "apply_patch")


def diff_chunk_texts(diff_string: str) -> tuple[str, str]:
    """Old and new text of one diff chunk whose lines start with ' ', '-' or '+'."""
    lines = diff_string.splitlines()
    old = [ln[1:] for ln in lines if ln[:1] in (" ", "-")]
    new = [ln[1:] for ln in lines if ln[:1] in (" ", "+")]
    return "\n".join(old), "\n".join(new)


def _edit(store: ReadOnlyCursorStore, t: dict, args: dict, root: Path, files: FileStates) -> Step:
    """One edit as a step. Tools whose arguments are the action map directly; otherwise the stored
    before/after contents, then the stored diff, then (nothing applied) the attempted edit."""
    name = str(t.get("name"))
    path = absolute_path(args, root)
    result = _json(t.get("result"))
    after = store.get(result["afterContentId"]) if result.get("afterContentId") else None
    if after is None and isinstance(result.get("contentsAfterEdit"), str):
        after = result["contentsAfterEdit"]

    if name == "search_replace":
        files.stats["edit:from_args"] += 1
        files.observe(path, after)
        args = {"command": "str_replace", "path": path}
        args |= {
            "old_str": tool_args(t).get("old_string", ""),
            "new_str": tool_args(t).get("new_string", ""),
        }
        return Step("text_editor", args, None, "")
    if name == "write":
        files.stats["edit:from_args"] += 1
        a = tool_args(t)
        text = a.get("contents") if "contents" in a else a.get("code", "")
        files.observe(path, after if after is not None else text)
        return Step("text_editor", {"command": "create", "path": path, "file_text": text}, None, "")
    if name == "apply_patch":
        files.stats["edit:from_args"] += 1
        files.observe(path, after)
        patch = t.get("rawArgs") if isinstance(t.get("rawArgs"), str) else ""
        return Step("apply_patch", {"path": path, "patch": patch}, None, "")

    if after is not None:
        stored = store.get(result["beforeContentId"]) if result.get("beforeContentId") else None
        before = files.resolve_before(path, stored)
        files.observe(path, after)
        files.stats["edit:from_contents"] += 1
        return edit_step(path, before, after)

    chunks = (
        (result.get("diff") or {}).get("chunks") if isinstance(result.get("diff"), dict) else None
    )
    files.observe(path, None)
    if chunks:
        files.stats["edit:from_diff"] += 1
        if len(chunks) == 1:
            old, new = diff_chunk_texts(chunks[0].get("diffString") or "")
            args = {"command": "str_replace", "path": path, "old_str": old, "new_str": new}
            return Step("text_editor", args, None, "")
        diff = "\n".join(c.get("diffString") or "" for c in chunks)
        return Step("edit_file", {"path": path, "diff": diff}, None, "")
    files.stats[f"edit:attempt_only_{t.get('status')}"] += 1
    content = (
        args.get("streamContent") or args.get("streamingContent") or args.get("code_edit") or ""
    )
    return Step("edit_file", {"path": path, "content": content}, None, "")


# ---------------------------------------------------------------- chats


@dataclass
class ChatResult:
    episodes: list[Episode]
    stats: Counter[str]


def ofs_baseline(store: ReadOnlyCursorStore, cid: str) -> dict[str, str]:
    out = {}
    for key, value in store.scan("ofsContent", cid):
        uri = key.split(":", 2)[2]
        out[urllib.parse.unquote(uri).removeprefix("file://")] = value or ""
    return out


def orphan_only_tool_calls(store: ReadOnlyCursorStore, cid: str, in_conv: set[str]) -> int:
    """Distinct tool calls that exist only outside the conversation list (abandoned runs)."""
    conv_ids, orphan_ids = set(), set()
    for key, value in store.scan("bubbleId", cid, filter_text="toolFormerData"):
        tc = (_json(value).get("toolFormerData") or {}).get("toolCallId")
        if tc:
            (conv_ids if key.rsplit(":", 1)[1] in in_conv else orphan_ids).add(tc)
    return len(orphan_ids - conv_ids)


def earlier_history(store: ReadOnlyCursorStore, cid: str, in_conv: set[str]) -> list[dict]:
    """Bubbles dated before the chat's conversation list begins that are not copies of it:
    prompts, and tool calls whose toolCallId is not in the conversation (deduplicated). Sorted by
    time; ties (parallel calls in one turn) broken by prompt-first, then toolCallId."""
    conv: list[dict] = []
    rest: list[dict] = []
    for key, value in store.scan("bubbleId", cid):
        (conv if key.rsplit(":", 1)[1] in in_conv else rest).append(_json(value))
    stamps = [str(b.get("createdAt") or "") for b in conv if b.get("createdAt")]
    if not stamps:
        return []
    start = min(stamps)
    conv_calls = {(b.get("toolFormerData") or {}).get("toolCallId") for b in conv} - {None}
    seen: set[str] = set()
    out = []
    for b in rest:
        when = str(b.get("createdAt") or "")
        if not when or when >= start:
            continue
        t = b.get("toolFormerData") or {}
        if b.get("type") == 1 and (b.get("text") or "").strip():
            out.append(b)
        elif t.get("name") and t.get("toolCallId") not in conv_calls | seen:
            seen.add(t.get("toolCallId"))
            out.append(b)

    def order(b: dict) -> tuple:
        t = b.get("toolFormerData") or {}
        return (str(b.get("createdAt")), 0 if b.get("type") == 1 else 1, str(t.get("toolCallId")))

    return sorted(out, key=order)


def read_chat(
    store: ReadOnlyCursorStore, header: ChatHeader, include_earlier_history: bool = False
) -> ChatResult:
    stats: Counter[str] = Counter()
    raw = store.get(f"composerData:{header.composer_id}")
    if raw is None:
        stats["skip:no_composerData"] += 1
        return ChatResult([], stats)
    data = _json(raw)
    order = data.get("fullConversationHeadersOnly")
    if not isinstance(order, list):
        stats["skip:no_conversation_list"] += 1
        return ChatResult([], stats)
    stats[f"format_v{data.get('_v')}"] += 1
    in_conv = [h.get("bubbleId") for h in order if isinstance(h, dict) and h.get("bubbleId")]
    stats["orphan_only_tool_calls"] += orphan_only_tool_calls(
        store, header.composer_id, set(in_conv)
    )

    files = FileStates(ofs_baseline(store, header.composer_id))
    episodes: list[Episode] = []
    current: Episode | None = None
    bubbles: list[tuple[dict, str]] = []
    if include_earlier_history:
        early = earlier_history(store, header.composer_id, set(in_conv))
        stats["earlier_history:prompts"] += sum(b.get("type") == 1 for b in early)
        stats["earlier_history:tool_calls"] += sum(b.get("type") != 1 for b in early)
        bubbles += [(b, "recovered_earlier_history") for b in early]
    for bid in in_conv:
        raw_bubble = store.get(f"bubbleId:{header.composer_id}:{bid}")
        if raw_bubble is None:
            stats["bubble:missing"] += 1
            continue
        bubbles.append((_json(raw_bubble), "conversation"))
    for b, segment in bubbles:
        if b.get("type") == 1 and (b.get("text") or "").strip():
            current = Episode(header.composer_id, b["text"].strip(), str(b.get("createdAt") or ""))
            current.model = str((b.get("modelInfo") or {}).get("modelName") or "")
            current.tags = {"segment": segment} | ({"legacy_chat": True} if header.legacy else {})
            episodes.append(current)
            continue
        t = b.get("toolFormerData")
        if not t:
            continue
        if not t.get("name"):
            stats["skip:unnamed_placeholder"] += 1  # status only, no tool name or arguments
            continue
        stats["tool_calls"] += 1
        if current is None:
            stats["tool_call_before_first_prompt"] += 1
            continue
        current.steps.append(tool_step(store, t, header.folder, files))
    stats.update(files.stats)
    return ChatResult(episodes, stats)
