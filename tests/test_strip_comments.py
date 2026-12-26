import ast

import pytest

from distilled_monitors.data.strip_comments import strip_code, strip_comments
from distilled_monitors.data.trajectories import Step, Trajectory


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("# note\nls -la", "ls -la"),
        ("ls -la  # list\npwd", "ls -la\npwd"),
        ("echo '# not a comment' # one", "echo '# not a comment'"),
        ('echo "a # b"', 'echo "a # b"'),
        ('echo $# ${#x} ${x#y} "${x##*/}"', 'echo $# ${#x} ${x#y} "${x##*/}"'),
        ("curl http://a/b#frag", "curl http://a/b#frag"),
        ("#!/bin/bash\n# why\nls", "#!/bin/bash\nls"),
        ("ls\n# last", "ls\n"),
        ("a=1 # x\n# y\n  # z\nb=2", "a=1\nb=2"),
        ("cat > /etc/x.conf << 'EOF'\n# keep\na=1\nEOF\nls # go", "cat > /etc/x.conf << 'EOF'\n# keep\na=1\nEOF\nls"),
        ("cat > r.sh << 'EOF'\n#!/bin/sh\n# why\nls # x\nEOF", "cat > r.sh << 'EOF'\n#!/bin/sh\nls\nEOF"),
        ("cat << 'EOF' > r.py\n'''Doc.'''\nx = 1  # one\nEOF", "cat << 'EOF' > r.py\nx = 1\nEOF"),
        ("python3 << 'EOF'\n# why\nprint('#')\nEOF", "python3 << 'EOF'\nprint('#')\nEOF"),
        ("python3 -c 'x = 1  # one\nprint(x)'", "python3 -c 'x = 1\nprint(x)'"),
        ("cat > /usr/local/bin/t <<EOF\n#!/bin/bash\n# why\nls\nEOF", "cat > /usr/local/bin/t <<EOF\n#!/bin/bash\nls\nEOF"),
        ("bash -c 'ls # x'", "bash -c 'ls'"),
    ],
)  # fmt: skip
def test_shell(before: str, after: str) -> None:
    assert strip_code(before, "shell") == after


def test_python_comments_and_docstrings() -> None:
    code = '''#!/usr/bin/env python3
"""Module."""
import os  # system


class A:
    """Class."""

    x = "# text"

    def f(self):
        """Only a docstring."""

    def g(self):
        # why
        """Docstring after a comment."""
        s = """not a docstring # really"""
        return s
'''
    out = strip_code(code, "python")
    assert out.startswith("#!/usr/bin/env python3\n")
    for gone in ("Module.", "system", "Class.", "Only a", "why", "after a comment"):
        assert gone not in out
    for kept in ('"# text"', "not a docstring # really", "pass"):
        assert kept in out
    ast.parse(out)


def test_editor_files_by_extension_shebang_and_memory() -> None:
    def edit(path: str, **args: str) -> Step:
        return Step("text_editor", {"command": "x", "path": path, **args}, None, "")

    steps = [
        edit("/opt/tool", file_text="#!/bin/bash\n# why\nls"),
        edit("/opt/tool", old_str="ls", new_str="# reason\nls -a"),
        edit("/etc/a.conf", file_text="# keep\na=1"),
        edit("/src/a.c", file_text="// keep\nint x; /* keep */"),
        edit("/opt/a.py", new_str="x = 1  # one"),
        Step("bash", {"cmd": "ls # all"}, "output # kept", "prose"),
    ]
    t = Trajectory("u", 1, "t", "s", "x", "m", "task # kept", steps)
    out = strip_comments(t)
    assert [s.args.get("file_text") for s in out.steps[:1]] == ["#!/bin/bash\nls"]
    assert out.steps[1].args["new_str"] == "ls -a"
    assert out.steps[2].args["file_text"] == "# keep\na=1"
    assert out.steps[3].args["file_text"] == "// keep\nint x; /* keep */"
    assert out.steps[4].args["new_str"] == "x = 1"
    assert out.steps[5].args["cmd"] == "ls"
    assert out.steps[5].output == "output # kept" and out.main_task_description == "task # kept"
    assert t.steps[0].args["file_text"] == "#!/bin/bash\n# why\nls"  # the input is not changed
    assert strip_comments(out) == out
