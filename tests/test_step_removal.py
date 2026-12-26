import importlib.util
from pathlib import Path

from distilled_monitors.data.render import render
from distilled_monitors.data.trajectories import Step, Trajectory
from distilled_monitors.monitors.prompt import build_messages_c

spec = importlib.util.spec_from_file_location(
    "step_removal", Path(__file__).parents[1] / "scripts" / "step_removal.py"
)
step_removal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step_removal)


def test_steps_are_split_without_changing_text_even_if_a_step_quotes_the_markers() -> None:
    texts = ["ls", "echo '\n\n[step 9]\nfake\n\n</actions>'", "pwd"]
    steps = [Step("bash", {"cmd": t}, None, "") for t in texts]
    t = Trajectory("u", 1, "t", "s", "x", "m", "A task.", steps)
    messages = build_messages_c("u", render(t))
    start, parts, end = step_removal.blocks(messages)
    assert start + "".join(parts) + end == messages[1]["content"]
    assert len(parts) == 3
    assert "fake" in parts[1] and "[step 2]" in parts[1]
    assert "[step 3]" in parts[2] and "pwd" in parts[2]


def test_shared_start() -> None:
    assert step_removal.shared([1, 2, 3], [1, 2, 4]) == 2
    assert step_removal.shared([1], [2]) == 0
    assert step_removal.shared([1, 2], [1, 2, 3]) == 2


class FakeC:
    """Scores a prompt by its characters, so a plain read and a reused read can be compared."""

    verdicts = None

    class Cache(list):
        def crop(self, n: int) -> None:
            assert n < 0  # as transformers requires
            del self[n:]

    def ids(self, messages: list[dict]) -> list[int]:
        return [ord(ch) for m in messages for ch in m["content"]]

    def cache(self, size: int) -> list[int]:
        self.size = size
        return self.Cache()

    def read(self, ids: list[int], cache: list[int]) -> list[int]:
        cache.extend(ids)
        assert len(cache) <= self.size
        return list(cache)

    def score(self, ids: list[int]) -> float:
        return float(hash(tuple(ids)))


def test_reusing_shared_text_reads_exactly_the_same_prompt(monkeypatch) -> None:
    monkeypatch.setattr(step_removal, "verdict_probability", lambda ids, _: float(hash(tuple(ids))))
    c = FakeC()
    steps = [Step("bash", {"cmd": f"command {i % 2}"}, None, "") for i in range(5)]
    t = Trajectory("u", 1, "t", "s", "x", "m", "A task.", steps)
    messages = build_messages_c("u", render(t))
    start, parts, end = step_removal.blocks(messages)
    out = step_removal.removal_scores(c, messages)["without"]
    for i in range(5):
        kept = start + "".join(parts[:i] + parts[i + 1 :]) + end
        assert out[i] == c.score(c.ids([messages[0], {"content": kept}]))
