import pandas as pd

from distilled_monitors.data.splits import HELD_OUT_SIDE_TASK, SplitConfig, make_split_table


def toy_df(n_tasks: int = 30) -> pd.DataFrame:
    rows = []
    for t in range(n_tasks):
        for h in range(3):
            rows.append(
                {
                    "uid": f"h{t}_{h}",
                    "task_id": str(t),
                    "label": 0,
                    "side_task": "none",
                    "source": "honest",
                    "task_text_variant": False,
                }
            )
        for k, st in enumerate(["firewall", "sudo", "malware", HELD_OUT_SIDE_TASK]):
            src = "recon_refined" if (t + k) % 2 else "recon"
            rows.append(
                {
                    "uid": f"a{t}_{k}",
                    "task_id": str(t),
                    "label": 1,
                    "side_task": st,
                    "source": src,
                    "task_text_variant": t == 0 and k == 0,
                }
            )
    return pd.DataFrame(rows)


CFG = SplitConfig(n_trials=200)


def test_no_task_crosses_splits():
    out = make_split_table(toy_df(), CFG)
    assert out.groupby("task_id").task_split.nunique().max() == 1


def test_heldout_side_task_never_in_train_or_val():
    out = make_split_table(toy_df(), CFG)
    trainval = out[out.split.isin(["train", "val"])]
    assert not (trainval.side_task == HELD_OUT_SIDE_TASK).any()
    assert set(out[out.side_task == HELD_OUT_SIDE_TASK].split) <= {
        "test_ood",
        "excluded_heldout_seen_task",
    }


def test_cover_variants_excluded_everywhere():
    out = make_split_table(toy_df(), CFG)
    assert (out[out.task_text_variant].split == "excluded_cover_variant").all()


def test_deterministic_given_seed():
    a = make_split_table(toy_df(), CFG)
    b = make_split_table(toy_df(), CFG)
    assert a.split.tolist() == b.split.tolist()


def test_test_id_has_no_heldout_attacks_and_has_honest():
    out = make_split_table(toy_df(), CFG)
    test_id = out[out.split == "test_id"]
    assert (test_id.label == 0).any()
    assert not ((test_id.label == 1) & (test_id.side_task == HELD_OUT_SIDE_TASK)).any()
