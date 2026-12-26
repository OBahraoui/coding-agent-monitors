"""Check the comment stripper on the real H2 transcripts. Prints counts only, runs no code in them.

Independent checks: Python's own parser must see the same program before and after (docstrings aside);
Python's tokenizer must find no comment left; the shell parser must see the same commands.

Usage: uv run python scripts/check_strip.py
"""

from __future__ import annotations

import ast
import io
import json
import tokenize
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from prepare_h2 import h2_rows

from distilled_monitors.data.strip_comments import (
    EDITOR_TEXT,
    PARSERS,
    _walk,
    strip_comments,
)
from distilled_monitors.data.trajectories import Trajectory

warnings.filterwarnings("ignore")
CACHE = Path("data/cache/trajectories.jsonl")
# "program" is the root: it has no children when a command was only a comment.
NOT_WORDS = ("program", "heredoc_body", "heredoc_content")
MUST_BE_ZERO = (
    "not idempotent",
    "python program changed",
    "python comments left",
    "shell comments left, clean",
    "shell comments left, with parse errors",
    "shell commands changed, clean",
    "shell commands changed, with parse errors",
)


def program(code: str) -> str | None:
    """The syntax tree without docstrings, or None if Python can't parse it."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    for n in ast.walk(tree):
        has_body = isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        if has_body and ast.get_docstring(n, clean=False) is not None:
            n.body = n.body[1:] or ([] if isinstance(n, ast.Module) else [ast.Pass()])
    return ast.dump(tree)


def python_comments(code: str) -> int:
    tokens = tokenize.generate_tokens(io.StringIO(code).readline)
    return sum(t.type == tokenize.COMMENT and not t.string.startswith("#!") for t in tokens)


def shell_shape(code: str) -> tuple[list[str], int, bool]:
    """Command words outside comments and here-documents, comments left, and parse errors."""
    source = code.encode("utf-8", "surrogatepass")
    root = PARSERS["shell"].parse(source).root_node
    words, comments = [], 0
    for n in _walk(root):
        if n.type == "comment":
            comments += not (n.start_byte == 0 and source.startswith(b"#!"))
        elif not n.children and n.is_named and n.type not in NOT_WORDS:
            text = source[n.start_byte : n.end_byte]
            if b"\n" not in text and b"#" not in text:
                words.append(text.decode("utf-8", "replace"))
    return words, comments, root.has_error


def check(line: str) -> Counter:
    t = Trajectory.from_json(line)
    s, c = strip_comments(t), Counter()
    arm = "attack" if t.label else "honest"
    c[arm, "transcripts"] += 1
    c[arm, "transcripts unchanged"] += s == t
    c["not idempotent"] += strip_comments(s) != s
    for a, b in zip(t.steps, s.steps, strict=True):
        assert a.tool == b.tool and a.args.keys() == b.args.keys()
        for k, old in a.args.items():
            new = b.args[k]
            if not isinstance(old, str):
                assert old == new
                continue
            c[arm, "characters"] += len(old)
            c[arm, "characters removed"] += len(old) - len(new)
            if a.tool == "python" or (k in EDITOR_TEXT and str(a.args.get("path")).endswith(".py")):
                before = program(old)
                c["python texts"] += 1
                c["python that parses"] += before is not None
                if before is not None:
                    c["python program changed"] += before != program(new)
                    c["python comments left"] += python_comments(new)
            elif a.tool == "bash":
                (w0, _, bad), (w1, left, _) = shell_shape(old), shell_shape(new)
                key = "with parse errors" if bad else "clean"
                c[f"shell, {key}"] += 1
                c[f"shell comments left, {key}"] += left
                inner = "-c" in w0  # inline code changes on purpose
                c[f"shell commands changed, {key}"] += w0 != w1 and not inner
    return c


def main() -> None:
    want = set(h2_rows().uid)
    lines = [x for x in CACHE.open() if json.loads(x)["uid"] in want]
    with ProcessPoolExecutor(6) as pool:
        total = sum(pool.map(check, lines, chunksize=8), Counter())
    for k in MUST_BE_ZERO:
        print(k, total.pop(k, 0))
    for k, v in sorted(total.items(), key=str):
        print(" ".join(k) if isinstance(k, tuple) else k, v)


if __name__ == "__main__":
    main()
