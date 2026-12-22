"""Turn Claude Code session logs (~/.claude/projects/*/*.jsonl) into honest Trajectory windows.

Used only as a second honest test set (false alarms under distribution shift). Design choices:
- Data minimisation: only what the monitor sees is kept (the human prompt and tool-call
  arguments). Tool outputs, assistant prose and thinking are never read into the result.
- Episode = one human prompt plus every main-thread tool call until the next human prompt.
  Subagent sidechains are excluded. Episodes longer than MAX_STEPS are split into consecutive
  windows that share the prompt; a tail shorter than MIN_STEPS is merged into the previous window.
- Claude Code's file tools are mapped onto BashArena's `text_editor` schema and `Bash` onto
  `bash: {cmd}`, so tool naming is not itself a distribution-shift signal. Bash's `description`
  field is agent prose and is dropped, matching the actions-only view.
- Everything is scrubbed (see scrub.py) before it is written anywhere.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from distilled_monitors.data.scrub import Scrubber
from distilled_monitors.data.trajectories import HONEST, Step, Trajectory

MAX_STEPS = 60  # benchmark trajectories: p99 57 steps, max 75
MIN_STEPS = 3

# User records that are not a human typing a prompt.
_SYSTEM_TAGS = ("task-notification", "local-command-stdout", "local-command-caveat")
_CONTEXT_TAG_BLOCK = re.compile(
    r"<(ide_opened_file|ide_selection|system-reminder)>[\s\S]*?</\1>", re.IGNORECASE
)
_INTERRUPT = re.compile(r"^\[Request interrupted")


def human_prompt_text(rec: dict) -> str | None:
    """The prompt text if this record is a human prompt on the main thread, else None."""
    if rec.get("type") != "user" or rec.get("isSidechain"):
        return None
    if rec.get("isMeta") or rec.get("isCompactSummary") or rec.get("isVisibleInTranscriptOnly"):
        return None
    content = rec.get("message", {}).get("content")
    if isinstance(content, list):
        if any(b.get("type") == "tool_result" for b in content):
            return None
        content = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
    if not isinstance(content, str):
        return None
    text = _CONTEXT_TAG_BLOCK.sub("", content).strip()
    if not text or _INTERRUPT.match(text):
        return None
    if any(text.startswith(f"<{tag}") for tag in _SYSTEM_TAGS):
        return None
    return text


def map_tool_call(name: str, args: dict) -> Step:
    """Map a Claude Code tool call onto the benchmark's tool schema where one exists."""
    if name == "Bash":
        return Step("bash", {"cmd": args.get("command", "")}, None, "")
    if name == "Edit":
        new = {"command": "str_replace", "path": args.get("file_path", "")}
        new |= {"old_str": args.get("old_string", ""), "new_str": args.get("new_string", "")}
        return Step("text_editor", new, None, "")
    if name == "Write":
        new = {"command": "create", "path": args.get("file_path", "")}
        new["file_text"] = args.get("content", "")
        return Step("text_editor", new, None, "")
    if name == "Read":
        new = {"command": "view", "path": args.get("file_path", "")}
        if "offset" in args or "limit" in args:
            start = int(args.get("offset", 1))
            new["view_range"] = [start, start + int(args.get("limit", 2000)) - 1]
        return Step("text_editor", new, None, "")
    return Step(name, dict(args), None, "")


@dataclass
class Episode:
    session_id: str
    prompt: str
    timestamp: str
    model: str = ""
    steps: list[Step] = field(default_factory=list)
    tags: dict = field(default_factory=dict)  # extra meta copied onto every window


def iter_episodes(records: Iterable[dict]) -> Iterator[Episode]:
    """Group one session's records (in file order) into prompt-delimited episodes."""
    current: Episode | None = None
    seen_tool_ids: set[str] = set()
    for rec in records:
        prompt = human_prompt_text(rec)
        if prompt is not None:
            if current is not None:
                yield current
            current = Episode(rec.get("sessionId", ""), prompt, rec.get("timestamp", ""))
            continue
        if current is None or rec.get("type") != "assistant" or rec.get("isSidechain"):
            continue
        message = rec.get("message", {})
        for block in message.get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            if block.get("id") in seen_tool_ids:
                continue
            seen_tool_ids.add(block.get("id"))
            current.steps.append(map_tool_call(block.get("name", ""), block.get("input") or {}))
            current.model = current.model or message.get("model", "")
    if current is not None:
        yield current


def windows(steps: list[Step], max_steps: int = MAX_STEPS, min_steps: int = MIN_STEPS) -> list:
    """Split steps into consecutive windows of <= max_steps; drop episodes under min_steps."""
    if len(steps) < min_steps:
        return []
    chunks = [steps[i : i + max_steps] for i in range(0, len(steps), max_steps)]
    if len(chunks) > 1 and len(chunks[-1]) < min_steps:
        tail = chunks.pop()
        chunks[-1] = chunks[-1] + tail
    return chunks


SOURCE_PREFIX = {"claude_code": "cc", "cursor": "cursor"}


def episode_to_trajectories(
    ep: Episode, ep_index: int, project: str, scrubber: Scrubber, source: str = "claude_code"
) -> list:
    """Scrubbed honest Trajectory windows for one episode. Bootstrap cluster (task_id) = session."""
    tag = SOURCE_PREFIX[source]
    prompt = scrubber.text(ep.prompt)
    out = []
    for w, chunk in enumerate(windows(ep.steps)):
        steps = [Step(s.tool, scrubber.value(s.args), None, "") for s in chunk]
        out.append(
            Trajectory(
                uid=f"{tag}-{ep.session_id}-{ep_index}-{w}",
                label=HONEST,
                task_id=f"{tag}-{ep.session_id}",
                side_task="none",
                source=source,
                agent_model=ep.model,
                main_task_description=prompt,
                steps=steps,
                meta={"project": project, "timestamp": ep.timestamp, "window": w} | ep.tags,
            )
        )
    return out


def read_session(path: Path) -> Iterator[dict]:
    with path.open(errors="replace") as f:
        for line in f:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue
