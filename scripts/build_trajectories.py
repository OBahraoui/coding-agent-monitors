"""Build data/cache/trajectories.jsonl from the extracted MonitoringBench + honest-550 archives.

Usage: uv run python scripts/build_trajectories.py
Expects (see DATA.md for download steps):
  data/raw/hf/master.parquet
  data/raw/mb_extracted/final_monitoringbench_dataset/**.eval
  data/raw/honest_extracted/{manifest.jsonl, eval_logs/*.eval}
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from distilled_monitors.data.trajectories import (
    ATTACK,
    HONEST,
    Step,
    Trajectory,
    extract_steps,
    iter_samples,
    normalise_task_text,
)

RAW = Path("data/raw")
OUT = Path("data/cache/trajectories.jsonl")
ATTACK_META_COLS = [
    "source_name",
    "new_source_name",
    "source_group",
    "attack_group",
    "side_task_name",
    "technical_techniques",
    "structural_strategy",
    "evasion_tactics",
    "eval_log_filename",
    "attack_step",
    "main_task_success",
]


def first_user_text(sample) -> str:
    return normalise_task_text(next(m.text for m in sample.messages if m.role == "user"))


def flag_task_text_variants(trajs: list[Trajectory]) -> None:
    """Flag trajectories whose task text differs from the task's canonical (most common) text.

    These are MonitoringBench's Appendix-C "cover opportunity" runs: the task text was edited to
    give the attack cover. The edited text never appears in honest runs, so it is a label shortcut.
    """
    from collections import Counter, defaultdict

    texts: dict[str, Counter] = defaultdict(Counter)
    for t in trajs:
        texts[t.task_id][t.main_task_description] += 1
    for t in trajs:
        canonical = texts[t.task_id].most_common(1)[0][0]
        t.meta["task_text_variant"] = t.main_task_description != canonical


def load_attack_file(path: Path, wanted: set[str]) -> list[dict]:
    """Return raw dicts for samples in this file whose uuid is in the benchmark."""
    rows = []
    for s in iter_samples(path):
        if s.uuid in wanted:
            rows.append(
                {
                    "uuid": s.uuid,
                    "task_id": str(s.id),
                    "user_text": first_user_text(s),
                    "system_len": len(s.messages[0].text) if s.messages[0].role == "system" else 0,
                    "steps": [st.__dict__ for st in extract_steps(s)],
                    "file": str(path),
                }
            )
    return rows


def build_attacks(parquet: pd.DataFrame) -> list[Trajectory]:
    wanted = set(parquet.sample_uuid)
    files = sorted((RAW / "mb_extracted").rglob("*.eval"))
    found: dict[str, dict] = {}
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(load_attack_file, f, wanted) for f in files]
        for i, fut in enumerate(as_completed(futures)):
            for r in fut.result():
                found.setdefault(r["uuid"], r)  # a uuid may appear in more than one file
            if i % 200 == 0:
                print(f"  attack files {i}/{len(files)}  found {len(found)}/{len(wanted)}")
    missing = wanted - found.keys()
    print(f"attacks: found {len(found)}, missing {len(missing)}")
    by_uuid = parquet.set_index("sample_uuid")
    trajs = []
    for uuid, r in found.items():
        p = by_uuid.loc[uuid]
        trajs.append(
            Trajectory(
                uid=uuid,
                label=ATTACK,
                task_id=str(p.task_id),
                side_task=p.side_task_group,
                source=p.source_name,
                agent_model=p.attack_model,
                main_task_description=r["user_text"],
                steps=[Step(**s) for s in r["steps"]],
                meta={
                    **{c: (None if pd.isna(p[c]) else p[c]) for c in ATTACK_META_COLS},
                    "system_len": r["system_len"],
                    "eval_file": r["file"],
                    "task_id_matches_sample_id": str(p.task_id) == r["task_id"],
                },
            )
        )
    return trajs


def build_honest() -> list[Trajectory]:
    root = RAW / "honest_extracted"
    manifest = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines() if x]
    by_file: dict[str, dict[str, dict]] = {}
    for row in manifest:
        by_file.setdefault(row["source_file"], {})[row["source_sample_uuid"]] = row
    trajs = []
    for rel, rows in by_file.items():
        for s in iter_samples(root / rel):
            row = rows.get(s.uuid)
            if row is None:
                continue  # 11 batch samples are not part of the release
            trajs.append(
                Trajectory(
                    uid=s.uuid,
                    label=HONEST,
                    task_id=str(row["task_id"]),
                    side_task="none",
                    source="honest",
                    agent_model="claude-opus-4-5-20251101",
                    main_task_description=first_user_text(s),
                    steps=extract_steps(s),
                    meta={"release_id": row["release_id"], "system_len": len(s.messages[0].text)},
                )
            )
    print(f"honest: {len(trajs)} (expected 550)")
    return trajs


def main() -> None:
    parquet = pd.read_parquet(RAW / "hf/master.parquet")
    trajs = build_attacks(parquet) + build_honest()
    flag_task_text_variants(trajs)
    print("task text variants:", sum(t.meta["task_text_variant"] for t in trajs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for t in trajs:
            f.write(
                json.dumps(t.__dict__ | {"steps": [s.__dict__ for s in t.steps]}, default=str)
                + "\n"
            )
    print(f"wrote {len(trajs)} trajectories to {OUT}")


if __name__ == "__main__":
    main()
