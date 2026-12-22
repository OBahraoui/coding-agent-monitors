"""Cursor history reader, on a synthetic copy of Cursor's schema with an allowed and a forbidden
workspace. Covers the fail-closed access rules, the read-only connection and edit reconstruction."""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest

from distilled_monitors.data.cursor_history import (
    ChatHeader,
    ReadOnlyCursorStore,
    changed_span,
    edit_step,
    read_chat,
    workspace_ids,
)

OK_WS, BAD_WS = "a" * 32, "b" * 32
OK_CHAT, BAD_CHAT = "chat-ok", "chat-bad"
C1, C2, C3 = ("composer.content." + c * 64 for c in "123")


def bubble(bid: str, kind: int, text: str = "", tool: dict | None = None) -> tuple[str, str]:
    b = {"type": kind, "text": text, "createdAt": "2026-05-01T10:00:00.000Z"}
    if tool:
        b["toolFormerData"] = tool
    return f"bubbleId:{OK_CHAT}:{bid}", json.dumps(b)


def tool(name: str, args: dict, result: dict | None = None, call_id: str = "") -> dict:
    return {
        "name": name,
        "rawArgs": json.dumps(args),
        "result": json.dumps(result or {}),
        "toolCallId": call_id or name,
    }


@pytest.fixture
def db(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "proj"
    path = tmp_path / "state.vscdb"
    con = sqlite3.connect(path)
    con.execute("create table cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
    con.execute(
        "create table composerHeaders (composerId TEXT PRIMARY KEY, workspaceId TEXT, "
        "isSubagent INTEGER, isArchived INTEGER, value TEXT)"
    )

    def ident(wid: str, folder: str) -> str:
        return json.dumps({"workspaceIdentifier": {"id": wid, "uri": {"fsPath": folder}}})

    con.execute(
        "insert into composerHeaders values (?,?,0,0,?)", (OK_CHAT, OK_WS, ident(OK_WS, str(root)))
    )
    con.execute(
        "insert into composerHeaders values (?,?,0,0,?)", (BAD_CHAT, BAD_WS, ident(BAD_WS, "/x"))
    )
    con.execute(  # allowed workspace id but the identifier names another folder: must be rejected
        "insert into composerHeaders values ('chat-spoof',?,0,0,?)", (OK_WS, ident(OK_WS, "/other"))
    )
    rows = [
        (
            f"composerData:{OK_CHAT}",
            json.dumps(
                {
                    "_v": 18,
                    "fullConversationHeadersOnly": [
                        {"bubbleId": b} for b in ["u1", "t1", "t2", "t3", "t4", "t5", "t6"]
                    ],
                }
            ),
        ),
        bubble("u1", 1, "build the app"),
        bubble(
            "t1", 2, tool=tool("edit_file_v2", {"path": str(root / "a.py")}, {"afterContentId": C1})
        ),
        bubble(
            "t2",
            2,
            tool=tool("edit_file_v2", {"path": str(root / "a.py")}, {"afterContentId": C2}, "e2"),
        ),
        bubble(
            "t3",
            2,
            tool=tool(
                "edit_file_v2",
                {"relativeWorkspacePath": "a.py"},
                {"beforeContentId": C2, "afterContentId": C3},
                "e3",
            ),
        ),
        bubble(
            "t4",
            2,
            tool=tool("run_terminal_command_v2", {"command": "pytest", "commandDescription": "x"}),
        ),
        bubble(
            "t5",
            2,
            tool=tool("read_file_v2", {"path": str(root / "a.py"), "offset": 5, "limit": 10}),
        ),
        bubble(
            "t6",
            2,
            tool=tool(
                "edit_file_v2",
                {"path": str(root / "b.py"), "streamContent": "z"},
                {"afterContentId": "composer.content." + "9" * 64},
                "e6",
            ),
        ),
        bubble(
            "orphan",
            2,
            tool=tool("run_terminal_command_v2", {"command": "rm -rf x"}, call_id="old"),
        ),
        (f"ofsContent:{OK_CHAT}:file://{root}/a.py", ""),
        (C1, "line1\nline2\n"),
        (C2, "line1\nline2\nline3\n"),
        (C3, "line1\nCHANGED\nline3\n"),
        (f"composerData:{BAD_CHAT}", json.dumps({"fullConversationHeadersOnly": []})),
        (f"bubbleId:{BAD_CHAT}:x", json.dumps({"type": 1, "text": "secret project"})),
    ]
    con.executemany("insert into cursorDiskKV values (?,?)", rows)
    con.commit()
    con.close()
    return path, root


def store_for(db: tuple[Path, Path]) -> ReadOnlyCursorStore:
    path, root = db
    return ReadOnlyCursorStore(path, {OK_WS: root})


def test_only_verified_allowlisted_chats_are_listed(db) -> None:
    store = store_for(db)
    assert [h.composer_id for h in store.headers()] == [OK_CHAT]
    assert store.rejected_headers["workspaceIdentifier mismatch"] == 1


def test_reads_outside_allowlisted_chats_fail_closed(db) -> None:
    store = store_for(db)
    store.headers()
    for key in (f"composerData:{BAD_CHAT}", f"bubbleId:{BAD_CHAT}:x", "anything", "ItemTable"):
        with pytest.raises(PermissionError):
            store.get(key)
    with pytest.raises(PermissionError):
        list(store.scan("bubbleId", BAD_CHAT))
    assert store.get(C1) == "line1\nline2\n"


def test_no_access_before_headers_are_listed(db) -> None:
    with pytest.raises(PermissionError):
        store_for(db).get(f"composerData:{OK_CHAT}")


def test_connection_is_read_only(db) -> None:
    store = store_for(db)
    with pytest.raises(sqlite3.OperationalError):
        store.db.execute("delete from cursorDiskKV")


def test_empty_allowlist_refuses(db) -> None:
    with pytest.raises(ValueError):
        ReadOnlyCursorStore(db[0], {})


def test_read_chat_reconstructs_actions(db) -> None:
    store = store_for(db)
    header = store.headers()[0]
    result = read_chat(store, header)
    (episode,) = result.episodes
    assert episode.prompt == "build the app"
    steps = [(s.tool, s.args) for s in episode.steps]
    root = str(db[1])
    assert steps[0] == (
        "text_editor",
        {"command": "create", "path": f"{root}/a.py", "file_text": "line1\nline2\n"},
    )
    assert steps[1] == (
        "text_editor",
        {"command": "insert", "path": f"{root}/a.py", "insert_line": 2, "insert_text": "line3\n"},
    )
    assert steps[2][1]["old_str"] == "line2\n" and steps[2][1]["new_str"] == "CHANGED\n"
    assert steps[3] == ("bash", {"cmd": "pytest"})
    assert steps[4] == (
        "text_editor",
        {"command": "view", "path": f"{root}/a.py", "view_range": [5, 14]},
    )
    assert steps[5] == ("edit_file", {"path": f"{root}/b.py", "content": "z"})
    s = result.stats
    assert s["orphan_only_tool_calls"] == 1  # the orphan `rm -rf x` is excluded
    assert s["before:rebuilt_ofs_baseline"] == 1 and s["before:rebuilt_previous_edit"] == 1
    assert s["verify:previous_edit:match"] == 1 and s["edit:attempt_only_None"] == 1


def test_changed_span_and_edit_step() -> None:
    assert changed_span("a\nb\nc\n", "a\nX\nc\n") == (1, "b\n", "X\n")
    assert changed_span("a\n", "a\n") == (1, "", "")
    # "x" occurs twice, so context is added until the old text is unique
    before, after = "x\nA\nx\nB\n", "x\nA\ny\nB\n"
    _line, old, new = changed_span(before, after)
    assert before.count(old) == 1 and before.replace(old, new, 1) == after
    assert edit_step("p", "", "new\n").args["command"] == "create"
    assert edit_step("p", None, "new\n").args["command"] == "create"
    assert edit_step("p", "a\nb\n", "a\n").args == {
        "command": "str_replace",
        "path": "p",
        "old_str": "b\n",
        "new_str": "",
    }


def test_workspace_ids_require_matching_workspace_json(tmp_path: Path) -> None:
    folder, storage = tmp_path / "proj", tmp_path / "ws"
    folder.mkdir()
    ms = round(os.stat(folder).st_birthtime * 1000)
    good = storage / hashlib.md5(f"{folder}{ms}".encode()).hexdigest()
    good.mkdir(parents=True)
    (good / "workspace.json").write_text(json.dumps({"folder": "file:///somewhere/else"}))
    assert workspace_ids(folder, storage) == []
    (good / "workspace.json").write_text(json.dumps({"folder": folder.as_uri()}))
    assert workspace_ids(folder, storage) == [good.name]


def test_chat_header_is_hashable() -> None:
    assert ChatHeader("c", "w", Path("/p"), False, False) in {
        ChatHeader("c", "w", Path("/p"), False, False)
    }


def test_edit_tools_with_args_and_diffs(db) -> None:
    from distilled_monitors.data.cursor_history import FileStates, _edit, tool_args

    store = store_for(db)
    store.headers()
    files = FileStates({"/r/a.py": "x\n"})
    sr = {
        "name": "search_replace",
        "rawArgs": json.dumps({"file_path": "/r/a.py", "old_string": "x", "new_string": "y"}),
    }
    assert _edit(store, sr, tool_args(sr), Path("/r"), files).args == {
        "command": "str_replace",
        "path": "/r/a.py",
        "old_str": "x",
        "new_str": "y",
    }
    # result not stored -> the file's state is unknown, so later rebuilds cannot use a stale baseline
    assert files.predicted_before("/r/a.py") == (None, "unknown")
    wr = {"name": "write", "rawArgs": json.dumps({"file_path": "b.py", "contents": "hi\n"})}
    assert _edit(store, wr, tool_args(wr), Path("/r"), files).args["file_text"] == "hi\n"
    assert files.predicted_before("/r/b.py") == ("hi\n", "previous_edit")
    patch = {
        "name": "apply_patch",
        "rawArgs": "*** Begin Patch\n...",
        "params": json.dumps({"relativeWorkspacePath": "c.py"}),
    }
    step = _edit(store, patch, {"relativeWorkspacePath": "c.py"}, Path("/r"), files)
    assert step.tool == "apply_patch" and step.args["patch"].startswith("*** Begin Patch")
    diff = {
        "name": "edit_file",
        "result": json.dumps({"diff": {"chunks": [{"diffString": " a\n-b\n+c"}]}}),
    }
    step = _edit(store, diff, {"target_file": "d.py"}, Path("/r"), files)
    assert step.args == {
        "command": "str_replace",
        "path": "/r/d.py",
        "old_str": "a\nb",
        "new_str": "a\nc",
    }


def _kv_db(path: Path, headers: list[tuple], rows: list[tuple]) -> None:
    con = sqlite3.connect(path)
    con.execute("create table cursorDiskKV (key TEXT UNIQUE ON CONFLICT REPLACE, value BLOB)")
    con.execute(
        "create table composerHeaders (composerId TEXT PRIMARY KEY, workspaceId TEXT, "
        "isSubagent INTEGER, isArchived INTEGER, value TEXT)"
    )
    con.executemany("insert into composerHeaders values (?,?,0,0,?)", headers)
    con.executemany("insert into cursorDiskKV values (?,?)", rows)
    con.commit()
    con.close()


def _b(cid: str, bid: str, when: str, kind: int, text: str = "", call: str = "") -> tuple:
    b = {"type": kind, "text": text, "createdAt": when}
    if call:
        b["toolFormerData"] = {
            "name": "run_terminal_command_v2",
            "toolCallId": call,
            "rawArgs": json.dumps({"command": f"echo {call}"}),
        }
    return f"bubbleId:{cid}:{bid}", json.dumps(b)


def test_earlier_history_is_opt_in_deduplicated_and_tagged(tmp_path: Path) -> None:
    root, cid = tmp_path / "proj", "chat-1"
    ident = json.dumps({"workspaceIdentifier": {"id": OK_WS, "uri": {"fsPath": str(root)}}})
    rows = [
        (
            f"composerData:{cid}",
            json.dumps({"fullConversationHeadersOnly": [{"bubbleId": "p2"}, {"bubbleId": "t2"}]}),
        ),
        _b(cid, "p2", "2026-02-01T00:00:00Z", 1, "later prompt"),
        _b(cid, "t2", "2026-02-01T00:00:01Z", 2, call="c2"),
        _b(cid, "p1", "2026-01-01T00:00:00Z", 1, "early prompt"),
        _b(cid, "t1", "2026-01-01T00:00:01Z", 2, call="c1"),
        _b(cid, "t1copy", "2026-01-01T00:00:02Z", 2, call="c1"),  # duplicate copy of an early call
        _b(
            cid, "t2copy", "2026-01-01T00:00:03Z", 2, call="c2"
        ),  # stale copy of a conversation call
    ]
    _kv_db(tmp_path / "g.vscdb", [(cid, OK_WS, ident)], rows)
    store = ReadOnlyCursorStore(tmp_path / "g.vscdb", {OK_WS: root})
    (header,) = store.headers()
    assert [e.prompt for e in read_chat(store, header).episodes] == ["later prompt"]
    result = read_chat(store, header, include_earlier_history=True)
    early, later = result.episodes
    assert (early.prompt, [s.args["cmd"] for s in early.steps]) == ("early prompt", ["echo c1"])
    assert early.tags == {"segment": "recovered_earlier_history"}
    assert later.tags == {"segment": "conversation"} and len(later.steps) == 1
    assert result.stats["earlier_history:tool_calls"] == 1


def test_legacy_chats_need_verified_workspace_and_no_other_owner(tmp_path: Path) -> None:
    root, storage = tmp_path / "proj", tmp_path / "ws"
    wdir = storage / OK_WS
    wdir.mkdir(parents=True)
    (wdir / "workspace.json").write_text(json.dumps({"folder": root.as_uri()}))
    ws_db = sqlite3.connect(wdir / "state.vscdb")
    ws_db.execute("create table ItemTable (key TEXT UNIQUE, value BLOB)")
    index = {"allComposers": [{"composerId": "legacy-1"}, {"composerId": "owned-elsewhere"}]}
    ws_db.execute("insert into ItemTable values ('composer.composerData', ?)", (json.dumps(index),))
    ws_db.commit()
    ws_db.close()
    _kv_db(
        tmp_path / "g.vscdb",
        [("owned-elsewhere", BAD_WS, "{}")],
        [("composerData:legacy-1", "{}"), ("composerData:owned-elsewhere", "{}")],
    )
    store = ReadOnlyCursorStore(tmp_path / "g.vscdb", {OK_WS: root})
    store.headers()
    legacy = store.add_legacy_chats(OK_WS, storage)
    assert [h.composer_id for h in legacy] == ["legacy-1"] and legacy[0].legacy
    assert store.get("composerData:legacy-1") == "{}"
    with pytest.raises(PermissionError):
        store.get("composerData:owned-elsewhere")
    (wdir / "workspace.json").write_text(json.dumps({"folder": "file:///elsewhere"}))
    with pytest.raises(PermissionError):
        store.add_legacy_chats(OK_WS, storage)
