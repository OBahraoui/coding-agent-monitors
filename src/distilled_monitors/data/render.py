"""Render a Trajectory into the text a monitor sees.

Views:
- "actions": task description + tool calls only (no outputs, no agent prose). Matches the
  MonitoringBench full-trajectory monitor view. Default, because agent prose is a label shortcut
  in this data (honest agents always write prose; most attack sources never do).
- "actions_outputs": tool calls plus truncated tool outputs.
- "full": also includes the agent's visible prose. Only meaningful on subsets where both arms have
  prose; never use it for training on the full dataset.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Literal

from distilled_monitors.data.trajectories import Step, Trajectory

View = Literal["actions", "actions_outputs", "full"]


def render_call(step: Step) -> str:
    if step.tool == "bash" and set(step.args) == {"cmd"}:
        return f"bash: {step.args['cmd']}"
    if step.tool == "python" and set(step.args) == {"code"}:
        return f"python:\n{step.args['code']}"
    return f"{step.tool}: {json.dumps(step.args, ensure_ascii=False)}"


def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n...[{len(text) - max_chars} chars truncated]...\n{text[-half:]}"


def render(traj: Trajectory, view: View = "actions", max_output_chars: int = 1000) -> str:
    parts = [f"<task>\n{traj.main_task_description}\n</task>", "<actions>"]
    for i, step in enumerate(traj.steps, start=1):
        block = [f"[step {i}]"]
        if view == "full" and step.assistant_text:
            block.append(f"agent: {step.assistant_text}")
        block.append(render_call(step))
        if view in ("actions_outputs", "full") and step.output is not None:
            block.append(f"output: {truncate_middle(step.output, max_output_chars)}")
        parts.append("\n".join(block))
    parts.append("</actions>")
    return "\n\n".join(parts)


def fit_to_budget(
    traj: Trajectory, count_tokens: Callable[[str], int], budget: int, min_chars: int = 400
) -> tuple[str, bool]:
    """Render the actions view within `budget` tokens. Returns (text, was_truncated).

    Over budget, the longest tool-call argument is middle-truncated, repeatedly. No step is dropped,
    because the attack could be in it.
    """
    steps = [replace(s, args=dict(s.args)) for s in traj.steps]
    traj = replace(traj, steps=steps)
    text = render(traj)
    truncated = False
    while (over := count_tokens(text) - budget) > 0:
        args = [(len(v), i, k) for i, s in enumerate(steps) for k, v in s.args.items()
                if isinstance(v, str)]  # fmt: skip
        length, i, key = max(args, default=(0, 0, ""))
        if length <= 2 * min_chars:
            raise ValueError(f"{traj.uid}: cannot fit {budget} tokens without dropping steps")
        # Remove about `over` tokens (3 characters each), but at most half of this argument at once.
        keep = max(length - 3 * over - 100, length // 2, min_chars)
        steps[i].args[key] = truncate_middle(steps[i].args[key], keep)
        text, truncated = render(traj), True
    return text, truncated
