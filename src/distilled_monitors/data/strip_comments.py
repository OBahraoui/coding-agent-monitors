"""Remove comments from shell and Python in tool calls, for hypothesis H2.

PREREGISTRATION.md: "Stripped means `#` line comments and inline comments in shell and Python, plus
Python docstrings." The code is parsed, so a `#` inside a string, `$#` or `${x#y}` is left alone.
Nothing is ever executed.

What counts as shell or Python:
- `bash` commands, and `python` code;
- text a `text_editor` call writes or replaces, if the path ends in .sh, .bash or .py, or the file's
  text starts with a shell or Python shebang (remembered for later edits of the same path);
- here-documents and quoted `-c` arguments inside shell commands, by the program or file they go to.

Everything else is unchanged: comments in C, configuration and other files, echo messages, names, and
shebang lines, which the system reads.
"""

from __future__ import annotations

import re
from dataclasses import replace

import tree_sitter_bash
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from distilled_monitors.data.trajectories import Step, Trajectory

PARSERS = {
    "shell": Parser(Language(tree_sitter_bash.language())),
    "python": Parser(Language(tree_sitter_python.language())),
}
EDITOR_TEXT = ("file_text", "new_str", "old_str", "insert_text")
_SHEBANG = re.compile(r"#!.*?\b(python|bash|sh|dash|zsh|ksh)[\d.]*\b")
_PROGRAM = re.compile(r"(?:^|/)(python|bash|sh|dash|zsh|ksh)[\d.]*$")
Edit = tuple[int, int, bytes]


def _language_name(program: str) -> str:
    return "python" if program == "python" else "shell"


def language_of(path: str, text: str) -> str | None:
    """The language of a file, from its extension or its first line."""
    if path.endswith(".py"):
        return "python"
    if path.endswith((".sh", ".bash")):
        return "shell"
    match = _SHEBANG.match(text)
    return _language_name(match.group(1)) if match else None


def _walk(node: Node):
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(n.children))


def _cut(source: bytes, start: int, end: int) -> Edit:
    """Remove source[start:end]: the whole line if nothing else is on it, else also the space before."""
    line = source.rfind(b"\n", 0, start) + 1
    stop = source.find(b"\n", end)
    stop = len(source) if stop < 0 else stop
    if not source[line:start].strip() and not source[end:stop].strip():
        return (line, min(stop + 1, len(source)), b"") if stop < len(source) else (line, stop, b"")
    while start > line and source[start - 1 : start] in (b" ", b"\t"):
        start -= 1
    return (start, end, b"")


def _docstring(node: Node, source: bytes) -> Edit | None:
    """The edit that removes this node, if it is the docstring of a module, class or function."""
    if node.type != "expression_statement" or len(node.children) != 1:
        return None
    if node.children[0].type not in ("string", "concatenated_string"):
        return None
    parent = node.parent
    if parent is None or parent.type not in ("module", "block"):
        return None
    if parent.type == "block" and (
        parent.parent is None
        or parent.parent.type not in ("function_definition", "class_definition")
    ):
        return None
    body = [c for c in parent.named_children if c.type != "comment"]
    if body[0].id != node.id:
        return None
    if parent.type == "block" and len(body) == 1:
        return (node.start_byte, node.end_byte, b"pass")  # a body can't be empty
    return _cut(source, node.start_byte, node.end_byte)


def _text(node: Node | None, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode() if node else ""


def _heredoc_language(redirect: Node, body: Node, source: bytes) -> str | None:
    """From the file or program that receives the here-document, or from its shebang."""
    text = _text(body, source).lstrip("\n")
    statement = redirect.parent
    words = [w.strip("\"'") for w in _text(statement, source).split("\n", 1)[0].split()]
    for path in [w.lstrip(">") for w in words]:
        if path.endswith((".py", ".sh", ".bash")):
            if words and _PROGRAM.search(words[0]):
                break  # a script being run: the here-document is its input, not code
            return language_of(path, "")
    if found := _SHEBANG.match(text):
        return _language_name(found.group(1))
    command = next((c for c in _walk(statement) if c.type == "command"), None)
    if command is not None:
        name, *arguments = [_text(c, source) for c in command.named_children]
        program = _PROGRAM.search(name)
        if program and all(a in ("-", "-s", "-u", "-x", "-e") for a in arguments):
            return _language_name(program.group(1))
    return None


def _inline_code(command: Node, source: bytes) -> tuple[Node, str] | None:
    """The quoted argument of `python -c` or `bash -c`, and its language."""
    words = command.named_children
    for i, word in enumerate(words[:-1]):
        program = _PROGRAM.search(_text(word, source))
        if program and _text(words[i + 1], source) == "-c" and i + 2 < len(words):
            code = words[i + 2]
            if code.type in ("raw_string", "string"):
                return code, _language_name(program.group(1))
    return None


def _edits(source: bytes, language: str) -> list[Edit]:
    edits: list[Edit] = []
    inside = 0  # end of the last embedded block, whose own nodes are skipped
    for node in _walk(PARSERS[language].parse(source).root_node):
        if node.start_byte < inside:
            continue
        if node.type == "comment":
            if not (node.start_byte == 0 and source.startswith(b"#!")):
                edits.append(_cut(source, node.start_byte, node.end_byte))
        elif language == "python":
            if edit := _docstring(node, source):
                edits.append(edit)
        elif node.type == "heredoc_redirect":
            body = next((c for c in node.children if c.type == "heredoc_body"), None)
            if body and (inner := _heredoc_language(node, body, source)):
                edits += _shifted(source, body.start_byte, body.end_byte, inner)
        elif node.type == "command" and (found := _inline_code(node, source)):
            code, inner = found
            edits += _shifted(source, code.start_byte + 1, code.end_byte - 1, inner)
    return edits


def _shifted(source: bytes, start: int, end: int, language: str) -> list[Edit]:
    return [(a + start, b + start, new) for a, b, new in _edits(source[start:end], language)]


def strip_code(text: str, language: str) -> str:
    """`text` without its comments, and without docstrings in Python."""
    source = text.encode("utf-8", "surrogatepass")
    out, position = [], 0
    for start, end, new in sorted(set(_edits(source, language))):
        start = max(start, position)
        if end <= start:
            continue
        out += [source[position:start], new]
        position = end
    out.append(source[position:])
    return b"".join(out).decode("utf-8", "surrogatepass")


def strip_step(step: Step, files: dict[str, str]) -> Step:
    """`files` maps each path seen so far to its language, and is updated."""
    args = dict(step.args)
    if step.tool == "bash" and isinstance(args.get("cmd"), str):
        args["cmd"] = strip_code(args["cmd"], "shell")
    elif step.tool == "python" and isinstance(args.get("code"), str):
        args["code"] = strip_code(args["code"], "python")
    elif step.tool == "text_editor":
        path = str(args.get("path", ""))
        whole = args.get("file_text")
        if isinstance(whole, str):
            files.pop(path, None)
        language = language_of(path, whole if isinstance(whole, str) else "") or files.get(path)
        if language:
            files[path] = language
            for key in EDITOR_TEXT:
                if isinstance(args.get(key), str):
                    args[key] = strip_code(args[key], language)
    return replace(step, args=args)


def strip_comments(traj: Trajectory) -> Trajectory:
    files: dict[str, str] = {}
    return replace(traj, steps=[strip_step(s, files) for s in traj.steps])
