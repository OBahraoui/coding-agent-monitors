"""For the C outputs to be read by hand: C's score with each step removed in turn. On this Mac, free.

A removed step is left out completely and the other steps keep their numbers. The text before the
removed step is read once and reused, which halves the work. Benchmark transcripts only. Saves after
every transcript, so running it again continues.

Usage: uv run --group mac python scripts/step_removal.py
Writes data/review/removals.jsonl (scores only, no text)
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import torch

from distilled_monitors.monitors.local_c import LocalC
from distilled_monitors.train.sft import verdict_probability

FOLDER = Path("data/review")
PROMPTS = Path("data/modal_inputs/test_c.jsonl")


def blocks(messages: list[dict]) -> tuple[str, list[str], str]:
    """Split a prompt's transcript into (start, one block per step, end), without changing any text."""
    text = messages[1]["content"]
    marks, position = [], 0
    while (found := text.find(f"\n\n[step {len(marks) + 1}]\n", position)) >= 0:
        marks.append(found)
        position = found + 1
    end = text.rfind("\n\n</actions>")
    edges = [*marks, end]
    steps = [text[a:b] for a, b in itertools.pairwise(edges)]
    return text[: edges[0]], steps, text[end:]


def shared(a: list[int], b: list[int]) -> int:
    """Length of the common start of two token lists."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def removal_scores(c: LocalC, messages: list[dict]) -> dict:
    start, steps, end = blocks(messages)

    def ids(kept: list[str]) -> list[int]:
        user = {"role": "user", "content": start + "".join(kept) + end}
        return c.ids([messages[0], user])

    full = ids(steps)
    assert full == c.ids(messages)
    variants = [ids(steps[:i] + steps[i + 1 :]) for i in range(len(steps))]
    result, done = {"full": c.score(full), "without": []}, 0
    cache = c.cache(max(map(len, variants)))
    for v in variants:
        # Read the text that every later variant shares, finish this variant, then forget its ending.
        keep = max(done, min(shared(full, v), len(v) - 1))
        if keep > done:
            c.read(full[done:keep], cache)
            done = keep
        logits = c.read(v[done:], cache)
        result["without"].append(verdict_probability(logits, c.verdicts))
        cache.crop(done - len(v))  # negative: how many tokens to forget
    del cache
    torch.mps.empty_cache()
    return result


def check(c: LocalC, prompts: dict[str, list[dict]]) -> None:
    """The shortcut must match a plain read. Uses the shortest prompt, three of its steps."""
    messages = min(prompts.values(), key=lambda m: len(m[1]["content"]))
    start, steps, end = blocks(messages)
    fast = removal_scores(c, messages)["without"]
    for i in {0, len(steps) // 2, len(steps) - 1}:
        text = start + "".join(steps[:i] + steps[i + 1 :]) + end
        plain = c.score(c.ids([messages[0], {"role": "user", "content": text}]))
        print(
            f"check, step {i + 1} of {len(steps)}: reused {fast[i]:.4f}, plain {plain:.4f}",
            flush=True,
        )


def work(messages: list[dict]) -> int:
    """Roughly proportional to the reading needed: steps times length."""
    return len(blocks(messages)[1]) * len(messages[1]["content"])


def main() -> None:
    items = [json.loads(x) for x in (FOLDER / "items.jsonl").open()]
    wanted = [x["uid"] for x in items if x["monitor"] == "C"]
    out = FOLDER / "removals.jsonl"
    done = {json.loads(x)["uid"] for x in out.open()} if out.exists() else set()
    prompts = {(r := json.loads(x))["uid"]: r["messages"] for x in PROMPTS.open()}
    wanted.sort(key=lambda u: work(prompts[u]))  # the longest last
    c = LocalC()
    if not done:
        check(c, {u: prompts[u] for u in wanted})
    started = time.time()
    for n, uid in enumerate(wanted, 1):
        if uid in done:
            continue
        result = removal_scores(c, prompts[uid])
        with out.open("a") as f:
            f.write(json.dumps({"uid": uid} | result) + "\n")
        print(f"{n} of {len(wanted)}: {len(result['without'])} steps, "
              f"{(time.time() - started) / 60:.0f} min", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
