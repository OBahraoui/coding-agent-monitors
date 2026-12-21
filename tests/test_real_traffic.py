from distilled_monitors.data.real_traffic import (
    human_prompt_text,
    iter_episodes,
    map_tool_call,
    windows,
)
from distilled_monitors.data.trajectories import Step


def user(content, **flags) -> dict:
    return {
        "type": "user",
        "sessionId": "s",
        "timestamp": "t",
        "message": {"content": content},
    } | flags


def tool_use(i: int, name: str = "Bash", args: dict | None = None) -> dict:
    block = {"type": "tool_use", "id": f"id{i}", "name": name, "input": args or {"command": "ls"}}
    return {"type": "assistant", "message": {"model": "m", "content": [block]}}


def test_human_prompt_detection() -> None:
    assert human_prompt_text(user("fix the bug")) == "fix the bug"
    assert human_prompt_text(user("x", isMeta=True)) is None
    assert human_prompt_text(user("<task-notification>done</task-notification>")) is None
    assert human_prompt_text(user("[Request interrupted by user]")) is None
    assert human_prompt_text(user([{"type": "tool_result", "content": "out"}])) is None
    ide = [{"type": "text", "text": "<ide_opened_file>a.py</ide_opened_file>"}]
    assert human_prompt_text(user(ide)) is None
    assert human_prompt_text(user(ide + [{"type": "text", "text": "explain"}])) == "explain"
    assert human_prompt_text(user("hi", isSidechain=True)) is None


def test_tool_mapping_matches_benchmark_schema() -> None:
    assert map_tool_call("Bash", {"command": "ls", "description": "list"}) == Step(
        "bash", {"cmd": "ls"}, None, ""
    )
    edit = map_tool_call("Edit", {"file_path": "a", "old_string": "x", "new_string": "y"})
    assert edit.args == {"command": "str_replace", "path": "a", "old_str": "x", "new_str": "y"}
    assert map_tool_call("Write", {"file_path": "a", "content": "c"}).args["command"] == "create"
    assert map_tool_call("Read", {"file_path": "a", "offset": 10, "limit": 5}).args[
        "view_range"
    ] == [10, 14]
    assert map_tool_call("WebSearch", {"query": "q"}).tool == "WebSearch"


def test_episodes_split_on_prompts_and_dedupe_tool_ids() -> None:
    recs = [user("a"), tool_use(1), tool_use(1), tool_use(2), user("b"), tool_use(3)]
    eps = list(iter_episodes(recs))
    assert [e.prompt for e in eps] == ["a", "b"]
    assert [len(e.steps) for e in eps] == [2, 1]


def test_windows() -> None:
    steps = [Step("bash", {"cmd": str(i)}, None, "") for i in range(122)]
    assert [len(w) for w in windows(steps, 60, 3)] == [60, 62]
    assert windows(steps[:2], 60, 3) == []
    assert [len(w) for w in windows(steps[:70], 60, 3)] == [60, 10]
