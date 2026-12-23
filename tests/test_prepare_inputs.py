import importlib.util
from pathlib import Path

import pandas as pd
import pytest

PATH = Path(__file__).parents[1] / "scripts" / "prepare_inputs.py"
spec = importlib.util.spec_from_file_location("prepare_inputs", PATH)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


@pytest.mark.parametrize("split", ["test_id", "test_ood", "train", "real_traffic"])
def test_only_val_is_open_without_approval(split: str) -> None:
    with pytest.raises(SystemExit):
        prepare.check_splits(["val", split], approved_test_run=False)


def test_approval_opens_test_but_never_train() -> None:
    prepare.check_splits(["val", "test_id", "test_ood"], approved_test_run=True)
    with pytest.raises(SystemExit):
        prepare.check_splits(["train"], approved_test_run=True)


def test_spread_includes_shortest_and_longest() -> None:
    rows = pd.DataFrame({"uid": [f"u{i:02d}" for i in range(50)], "tokens": range(50)})
    picked = prepare.spread_by_length(rows, 5).tokens.tolist()
    assert picked[0] == 0 and picked[-1] == 49 and len(set(picked)) == 5
