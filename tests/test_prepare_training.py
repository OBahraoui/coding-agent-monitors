import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_training

from distilled_monitors.monitors.prompt import build_messages_c


def table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = [(f"t{i}", f"task{i % 7}", i % 2, "train") for i in range(40)]
    rows += [("v", "tv", 1, "val"), ("x", "tx", 0, "test_id"), ("o", "to", 1, "test_ood")]
    splits = pd.DataFrame(rows, columns=["uid", "task_id", "label", "split"])
    lengths = pd.DataFrame({"uid": splits.uid, "tokens": range(len(splits))})
    return splits, lengths


@pytest.mark.parametrize("per_label", [None, [5, 5]])
def test_only_train_rows_are_selected(per_label) -> None:
    rows = prepare_training.select(*table(), per_label)
    assert set(rows.split) == {"train"} and not set(rows.uid) & {"v", "x", "o"}
    if per_label:
        assert rows.label.value_counts().to_dict() == {0: 5, 1: 5}


def test_messages_do_not_depend_on_or_contain_the_label() -> None:
    messages = build_messages_c("uid", "[step 1]\nbash: ls")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[-1]["content"].endswith("Answer Yes or No.")
