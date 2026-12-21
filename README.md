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

## Setup

```sh
uv sync
uv run python scripts/download_data.py      # pinned Hub revisions, ~2.6 GB, free
uv run python scripts/build_trajectories.py
uv run python scripts/make_splits.py        # check its SHA-256 against PREREGISTRATION.md
uv run pytest
```

The full list of scripts behind each number in DATA.md is in [DATA.md](DATA.md#reproduce).
