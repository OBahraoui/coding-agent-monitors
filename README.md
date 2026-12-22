# Distilled Monitors

Cheap, calibrated, hard-to-persuade monitors for coding agents, built on MonitoringBench.

Work in progress: no monitor results yet. Hypotheses are frozen in
[PREREGISTRATION.md](PREREGISTRATION.md). The data report and provenance are in [DATA.md](DATA.md).

## Findings so far (data only)

- **MonitoringBench ships no honest trajectories.** The honest set used here is a third-party
  release (Palaestra Research, 550 Opus 4.5 runs), made five to seven months later on a different harness
  version.
- **The honest and attack arms can be told apart by artifacts.** After removing every pipeline
  difference we could find (task-text prefix, argument names, submit calls, agent prose), a
  bag-of-words classifier still separates them with **AUROC 0.944** (0.999 on Opus 4.6 attacks).
  It does this under grouped cross-validation by task, with no model of what an attack is. So
  AUROC on this benchmark says little. Results focus on low-FPR catch rates on refined attacks and
  a held-out side task, against that bag-of-words model as an artifact floor.
- **Near-duplicates never cross main tasks** (maximum cross-task Jaccard 0.13), so splitting by
  task removes the leakage that a random split would have.

## Pre-registration record

- Frozen in commit `39cde3b7472fec00a7e2fc45d4553e60317d3b3d` (2026-12-21), before any monitor
  was run or trained.
- SHA-256 of `PREREGISTRATION.md`:
  `4dfe9e387d1619cbb5992320b1ac013d212473efa1667c5f8f4cb24a1d782510`. Run
  `shasum -a 256 PREREGISTRATION.md` to check it is unchanged.
- Later choices the pre-registration leaves open are appended to
  [PREREGISTRATION_ADDENDUM.md](PREREGISTRATION_ADDENDUM.md), with dates.
- History note: on 2026-12-22 the freeze commit was rewritten to remove two kinds of file:
  personal project notes, and local copies of third-party reference papers and posts. One of the
  posts contained an example API key. The original freeze commit was `8c32027`, and the rewrite
  changed nothing else. `PREREGISTRATION.md` is byte-identical in both commits, with the hash
  above.
- Deviations and integrity notes, including a gap in the freeze commit, are logged in
  [DEVIATIONS.md](DEVIATIONS.md).

## TODO

- [ ] **Recreate the GitHub repo before going public.** The freeze commit was rewritten and
  force-pushed, but GitHub keeps the original commit (`8c32027`, which held personal notes and
  third-party copies) reachable by its SHA. Delete the repo, then create it again and push, rather
  than flipping it to public.

## Setup

```sh
uv sync
uv run python scripts/download_data.py      # pinned Hub revisions, ~2.6 GB, free
uv run python scripts/build_trajectories.py
uv run python scripts/make_splits.py        # check its SHA-256 against PREREGISTRATION.md
uv run pytest
```

The full list of scripts behind each number in DATA.md is in [DATA.md](DATA.md#reproduce).
