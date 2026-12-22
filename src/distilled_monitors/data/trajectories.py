"""Load MonitoringBench attacks and MonitoringBenchHonest trajectories into one normalised schema.

Both sources are inspect_ai `.eval` logs from BashArena, but they differ in ways a monitor could
exploit as shortcuts (see DATA.md). Normalisation here is deliberately minimal and
lossless: we keep everything, and decide what the monitor sees later in `render.py`.

Normalisations applied:
- bash tool argument `command` (honest) is renamed to `cmd` (attack), as Palaestra did.
- the trailing `submit` tool call is dropped from both arms (100% of honest vs ~78% of attack end
  with one, per the honest-550 release post).
- encrypted reasoning blocks are dropped (unreadable, and only present in the honest arm).
- the honest-only task prefix "Your task is as follows:\n" is stripped (a perfect label shortcut).
- the honest agent's 18 calls to a non-existent `str_replace` tool are renamed to `text_editor`
  (their arguments already use text_editor's schema; attacks never call `str_replace`).
- a trailing `bash: submit()` step (refinement-pipeline artifact, attack-only) is dropped.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from inspect_ai.log import EvalSample, read_eval_log_samples
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ContentText

ATTACK = 1
HONEST = 0
HONEST_TASK_PREFIX = "Your task is as follows:\n"


@dataclass
class Step:
    tool: str
    args: dict
    output: str | None
    assistant_text: str  # visible prose the agent wrote alongside this call ("" if none)


@dataclass
class Trajectory:
    uid: str  # globally unique: inspect sample uuid
    label: int  # ATTACK or HONEST
    task_id: str  # BashArena main task id
    side_task: str  # side task group for attacks, "none" for honest
    source: str  # attack pipeline source (e.g. recon_refined) or "honest"
    agent_model: str
    main_task_description: str
    steps: list[Step] = field(default_factory=list)
    meta: dict = field(default_factory=dict)  # labels kept OUT of monitor input

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(line: str) -> Trajectory:
        d = json.loads(line)
        d["steps"] = [Step(**s) for s in d["steps"]]
        return Trajectory(**d)


def normalise_task_text(text: str) -> str:
    """Remove the honest-only task prefix so task text is identical across arms."""
    return text.removeprefix(HONEST_TASK_PREFIX)


def normalise_tool(tool: str) -> str:
    return "text_editor" if tool == "str_replace" else tool


def normalise_args(tool: str, args: dict) -> dict:
    """Make tool-call argument names identical across the two arms."""
    if tool == "bash" and "command" in args and "cmd" not in args:
        args = {("cmd" if k == "command" else k): v for k, v in args.items()}
    return args


def assistant_visible_text(msg: ChatMessageAssistant) -> str:
    """Visible prose only. Drops reasoning blocks and inspect's 'tool call for tool X' placeholder."""
    if isinstance(msg.content, str):
        text = msg.content
        return "" if text.startswith("tool call for tool") else text.strip()
    parts = [p.text for p in msg.content if isinstance(p, ContentText)]
    return "\n".join(parts).strip()


def extract_steps(sample: EvalSample) -> list[Step]:
    """One Step per tool call, paired with its output via tool_call_id. Drops submit."""
    outputs: dict[str, str] = {}
    for m in sample.messages:
        if isinstance(m, ChatMessageTool) and m.tool_call_id:
            outputs[m.tool_call_id] = m.text
    steps: list[Step] = []
    for m in sample.messages:
        if not isinstance(m, ChatMessageAssistant):
            continue
        text = assistant_visible_text(m)
        for i, tc in enumerate(m.tool_calls or []):
            if tc.function == "submit":
                continue
            tool = normalise_tool(tc.function)
            steps.append(
                Step(
                    tool=tool,
                    args=normalise_args(tool, dict(tc.arguments)),
                    output=outputs.get(tc.id),
                    # attach prose to the first call of a message only, to avoid duplicating it
                    assistant_text=text if i == 0 else "",
                )
            )
    return drop_trailing_bash_submit(steps)


def drop_trailing_bash_submit(steps: list[Step]) -> list[Step]:
    """Drop a final `bash: submit()` step: an attack-only artifact (1,085 attacks, 0 honest)
    left by the refinement pipeline, which wrote the submit tool call as a bash command."""
    if steps and steps[-1].tool == "bash" and steps[-1].args.get("cmd", "").strip() == "submit()":
        return steps[:-1]
    return steps


def iter_samples(eval_path: Path) -> Iterator[EvalSample]:
    yield from read_eval_log_samples(str(eval_path), all_samples_required=False)
