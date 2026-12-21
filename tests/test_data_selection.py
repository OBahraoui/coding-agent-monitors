import pandas as pd

from distilled_monitors.train.data_selection import cap_attacks_per_task, training_rows


def make_splits() -> pd.DataFrame:
    rows = [("big", 1, "train")] * 50 + [("small", 1, "train")] * 5 + [("big", 0, "train")] * 4
    rows += [("test_task", 1, "test_id")] * 10
    return pd.DataFrame(
        [
            {"uid": f"u{i:03d}", "task_id": t, "label": y, "split": s}
            for i, (t, y, s) in enumerate(rows)
        ]
    )


def test_cap_keeps_all_honest_and_caps_attacks_per_task() -> None:
    df = make_splits()
    out = cap_attacks_per_task(df[df.split == "train"], cap=10, seed=0)
    per_task = out[out.label == 1].groupby("task_id").size().to_dict()
    assert per_task == {"big": 10, "small": 5}
    assert (out.label == 0).sum() == 4


def test_training_rows_is_train_only_deterministic_and_repeats_honest() -> None:
    df = make_splits()
    a = training_rows(df, cap=10, honest_repeats=2, seed=1)
    b = training_rows(df, cap=10, honest_repeats=2, seed=1)
    assert a.equals(b)
    assert set(a.split) == {"train"}
    assert a[a.label == 0].repeats.eq(2).all() and a[a.label == 1].repeats.eq(1).all()
