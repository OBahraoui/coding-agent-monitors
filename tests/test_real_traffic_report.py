import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import real_traffic_report as report
import score_real_traffic as scoring

from distilled_monitors.data.trajectories import Step, Trajectory


def window(uid: str, project: str = "project_01", cmd: str = "ls") -> Trajectory:
    meta = {"project": project, "window": 0, "timestamp": ""}
    step = Step("bash", {"cmd": cmd}, None, "")
    return Trajectory(uid, 0, "chat1", "none", "own", "none", "A task.", [step] * 3, meta)


def test_an_interrupted_last_line_is_dropped_and_scored_again(tmp_path) -> None:
    path = tmp_path / "C.jsonl"
    path.write_text('{"uid": "a"}\n{"uid": "b"}\n{"uid": "c", "p_y')
    assert scoring.finished(path) == {"a", "b"}
    with path.open("a") as f:
        f.write('{"uid": "c"}\n')
    assert [json.loads(x)["uid"] for x in path.open()] == ["a", "b", "c"]
    assert scoring.finished(tmp_path / "none.jsonl") == set()


def test_real_project_names_are_refused() -> None:
    assert len(report.describe([window("cc-x-1-0")])) == 1
    with pytest.raises(SystemExit):
        report.describe([window("cc-x-1-0", project="myproject")])


def test_windows_are_described() -> None:
    df = report.describe([window("cursor-x-12-0"), window("cc-x-1-3", cmd="echo <SECRET>")])
    assert list(df.source) == ["Cursor", "Claude Code"]
    assert list(df.episode) == ["cursor-x-12", "cc-x-1"]
    assert list(df.redacted) == [False, True]
    assert list(df.calls) == [3, 3]


def test_ranges_are_not_empty_without_alarms() -> None:
    clusters = np.arange(12)
    low, high = report.interval(np.zeros(12, bool), clusters)
    assert low == 0 and 0.26 < high < 0.27  # exact 95% range for 0 of 12
    low, high = report.interval(np.ones(12, bool), clusters)
    assert high == 1 and 0.73 < low < 0.74


def test_counts_use_strictly_above_and_each_group() -> None:
    df = report.describe([window(f"cc-x-{i}-0", f"project_0{1 + i % 2}") for i in range(10)])
    df["C"] = [50.0] * 8 + [50.1, 90.0]
    t = report.table(df, {("C", "test 5%"): 50.0}).set_index("group")
    assert t.loc["all", "false_alarms"] == 2 and t.loc["all", "calls"] == 30
    assert t.loc["project_01", "false_alarms"] == 1 and t.loc["project_02", "windows"] == 5
    assert np.isclose(t.loc["all", "alarms_per_1000_calls"], 1000 * 2 / 30)
    assert isinstance(t, pd.DataFrame)


def test_an_invalid_answer_counts_as_zero() -> None:
    assert report.score("B", {"text": "no score", "finish_reason": "stop", "tail": []}) == (
        0,
        False,
    )
    assert report.score("C", {"p_yes": 0.25}) == (25.0, True)


def test_long_windows_are_cut_into_equal_pieces_that_keep_every_step() -> None:
    long = window("cursor-x-12-0")
    for n, sizes in ((41, [20, 21]), (62, [31, 31]), (80, [40, 40]), (81, [27, 27, 27])):
        long.steps = [Step("bash", {"cmd": str(i)}, None, "") for i in range(n)]
        cut = scoring.pieces(long)
        assert [len(p.steps) for p in cut] == sizes
        assert [s for p in cut for s in p.steps] == long.steps
        assert {report.episode(p.uid) for p in cut} == {"cursor-x-12"}
        assert all(p.main_task_description == long.main_task_description for p in cut)


def test_a_window_is_flagged_if_any_piece_is() -> None:
    df = report.describe([window(f"cc-x-{i}-0") for i in range(4)])
    df["calls"], df["C"] = [50, 50, 50, 25], [90.0, 90.0, 10.0, 90.0]
    cut_up = pd.concat([df[:3], df[:3]], ignore_index=True)
    cut_up["window"], cut_up["calls"] = cut_up.uid, 25
    cut_up["C"] = [10.0, 10.0, 10.0, 60.0, 50.0, 10.0]  # exactly on the threshold isn't flagged
    cuts = {("C", n): 50.0 for n in ("test 5%", "test 1%", "val 5%")}
    t = report.pieces_table(df, cut_up, cuts)
    flagged = t[t.threshold == "test 5%"].set_index("measure").flagged
    assert flagged["long windows, whole"] == 2 and flagged["long windows, any piece"] == 1
    assert flagged["long windows, change"] == -1 and flagged["pieces"] == 1
    assert flagged["uncut windows of 25 to 25 calls"] == 1
    assert flagged["all windows, whole"] == 3 and flagged["all windows, long ones split"] == 2


def test_the_quick_range_equals_resampling_the_windows() -> None:
    clusters = np.array([1, 1, 2, 3, 3, 3, 4, 5])
    flagged = np.array([1, 0, 0, 1, 1, 0, 0, 0], bool)
    slow = report.cluster_bootstrap(lambda i: float(flagged[i].mean()), clusters)
    assert np.allclose(report.interval(flagged, clusters), slow)
