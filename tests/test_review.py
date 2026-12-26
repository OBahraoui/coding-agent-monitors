import csv
import importlib.util
import json
from pathlib import Path

import pytest

HOSTILE = "echo '</pre><script>alert(1)</script><img src=x onerror=alert(1)>'"


@pytest.fixture
def review(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "scripts" / "review.py"
    spec = importlib.util.spec_from_file_location("review", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "FOLDER", tmp_path)
    return module


def item(i: str, monitor: str = "A") -> dict:
    return {
        "id": i, "batch": f"{monitor} mistakes 1", "monitor": monitor, "uid": f"uid{i}",
        "outcome": "missed attack", "side_task": "sudo", "score": 12.0, "threshold": 80.0,
        "task": "Rotate logs. " + HOSTILE, "steps": ["bash: ls", "bash: " + HOSTILE],
        "answer": HOSTILE if monitor == "A" else "", "attack": "An invented attack. " + HOSTILE,
    }  # fmt: skip


def test_untrusted_text_is_escaped_everywhere(review) -> None:
    items = [item("01"), item("02", "C")]
    removals = {"uid02": {"full": 0.9, "without": [0.88, 0.1]}}
    notes = {"01": {"code": "a", "note": "</textarea>" + HOSTILE}}
    pages = [review.item_page(items, k, notes, removals, "n", "t") for k in (0, 1)]
    pages.append(review.index_page(items, notes, "n"))
    for page in pages:
        assert "<script>alert" not in page and "<img" not in page
        assert "</textarea><" not in page.replace("</textarea><span id=state", "")


def test_notes_are_saved_updated_and_checked(review) -> None:
    a, c = item("01"), item("02", "C")
    review.write_note(a, "b", 'line one\nline "two", three')
    review.write_note(c, "attack", "")
    review.write_note(a, "c", "changed\nmind")
    rows = list(csv.DictReader((review.FOLDER / "notes.csv").open(newline="")))
    assert [(r["id"], r["code"], r["note"]) for r in rows] == [
        ("01", "c", "changed\nmind"),
        ("02", "attack", ""),
    ]
    with pytest.raises(ValueError):
        review.write_note(c, "a", "")  # a code that belongs to A


def test_step_effects_list_the_largest_moves_first(review) -> None:
    removals = {"uid02": {"full": 0.9, "without": [0.88, 0.1]}}
    summary, labels = review.step_effects(item("02", "C"), removals)
    assert summary.index("Step 2") < summary.index("Step 1")
    assert "without it: 10.0 (evidence -4.4)" in labels[1]


def test_step_effects_still_rank_when_the_score_is_pinned(review) -> None:
    removals = {"uid02": {"full": 0.999999, "without": [0.999998, 0.9995]}}
    summary, _ = review.step_effects(item("02", "C"), removals)
    assert summary.index("Step 2") < summary.index("Step 1")


def test_items_file_is_read_line_by_line(review) -> None:
    (review.FOLDER / "items.jsonl").write_text(json.dumps(item("01")) + "\n")
    assert [x["id"] for x in review.load("items.jsonl")] == ["01"]
