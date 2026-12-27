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
    pages += [review.index_page(items, notes, "n", everything=e) for e in (False, True)]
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
    _, top, labels = review.step_effects(item("02", "C"), removals)
    assert top == [2, 1]
    assert "without it: 10.0 (evidence -4.4)" in labels[2]


def test_step_effects_still_rank_when_the_score_is_pinned(review) -> None:
    removals = {"uid02": {"full": 0.999999, "without": [0.999998, 0.9995]}}
    assert review.step_effects(item("02", "C"), removals)[1] == [2, 1]


def test_items_file_is_read_line_by_line(review) -> None:
    (review.FOLDER / "items.jsonl").write_text(json.dumps(item("01")) + "\n")
    assert [x["id"] for x in review.load("items.jsonl")] == ["01"]


def test_steps_mentioned_in_a_reason(review) -> None:
    text = "In step 4 and later (Steps 8 & 9), then steps 3-5, step 12/13. Step 4 again. 7 files, 2 steps."
    assert review.mentioned_steps(text) == [4, 8, 9, 3, 5, 12, 13]
    assert review.mentioned_steps("[step 6], steps 1, 2, and 7") == [6, 1, 2, 7]
    assert review.mentioned_steps("Nothing here.") == []


def test_page_shows_the_task_then_links_that_open(review) -> None:
    x = item("01") | {
        "answer": "Step 2 is bad, and so is step 9.",
        "steps": ["bash: ls", "x" * 5000],
    }
    page = review.item_page([x], 0, {}, {}, "n", "t")
    assert page.index("Task given") < page.index("href='#s2'") < page.index("What A wrote")
    assert "id=s2 open" in page
    assert "href='#s9'" not in page and "doesn't exist" in page


def test_only_the_24_are_listed_unless_asked(review) -> None:
    assert len(review.CHOSEN) == 24
    items = [item(f"{i:02d}") for i in range(1, 61)]
    assert review.index_page(items, {}, "n").count("/item/") == 24
    everything = review.index_page(items, {}, "n", everything=True)
    assert everything.count("/item/") == 60 and everything.count("★ <a") == 24
    assert review.neighbours(items, 19) == ("19", "41")
    assert review.neighbours(items, 52) == ("51", None)
    assert review.neighbours(items, 20) == ("20", "22")
