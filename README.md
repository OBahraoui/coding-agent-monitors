# Can cheap monitors catch misbehaving coding agents?

> **Work in progress. There are no test results yet.** The two prompted monitors have been scored on
> the 256 validation transcripts, only to choose the prompt and the score. None of
> A to D has scored a test set. Plans, code and numbers here may still change. Every change to the
> plan is logged.

Can a small, cheap model watch a coding agent for hidden malicious actions nearly as well as a much
larger one? This project compares four monitors on
[MonitoringBench](https://arxiv.org/abs/2605.09684), against a bag-of-words baseline:

| Monitor | What it is | Status |
|---|---|---|
| Bag-of-words | TF-IDF and logistic regression, almost free | Scored on validation |
| A. Strong baseline | Qwen3.8-27B-FP8, prompted | Scored on validation |
| B. Small baseline | Qwen3-4B-Instruct-2507, prompted | Scored on validation |
| C. Fine-tuned | Qwen3-4B, trained on ground-truth labels | Training code tested on 48 transcripts, full run not started |
| D. Cascade | C screens everything and escalates suspicious cases to A | Not started |

## Findings so far (data only)

- **MonitoringBench ships no honest trajectories.** The honest set used here is a third-party
  release (Palaestra Research, 550 Opus 4.5 runs), made five to seven months later on a different
  harness version.
- **The honest and attack arms can be told apart by artifacts.** After removing every pipeline
  difference we could find (task-text prefix, argument names, submit calls, agent prose), a
  bag-of-words classifier still separates them with **AUROC 0.944** (0.999 on Opus 4.6 attacks). It
  does this under grouped cross-validation by task, with no model of what an attack is. So AUROC on
  this pairing of attack and honest sets says little. The issue comes from combining two sources, not
  from MonitoringBench itself. Results will focus on catch rates at low false-positive rates, on
  refined attacks and a held-out side task, and every monitor has to beat that bag-of-words model.
- **Near-duplicates never cross main tasks** (maximum cross-task Jaccard 0.13), so splitting by task
  removes the leakage that a random split would have.

## Changes to the plan (2026-12-23)

- **No Claude models as monitors or teachers.** The original plan distilled a frontier model's
  reasoning. The fine-tuned monitor now learns from the benchmark's labels only.
- **The strong baseline is an open model, not a frontier one.** It is probably a weaker monitor, so
  H1's catch-rate target may be easier to reach than the one originally registered.
- **Fine-tuning is cleared.** It was on hold because Claude models generated the transcripts.
  [Anthropic's help page](https://support.claude.com/en/articles/12326764) allows training "specialized classifiers" that "don't compete with
  Anthropic's own models", and prohibits "Using Outputs as training targets for models". So the
  fine-tuned monitor trains only on the benchmark's labels, outputs only a verdict token, and its
  weights won't be released. The page doesn't discuss transcripts used as inputs, so that part is our
  reading.
- **Two cost targets will probably be missed** (H1 and H4), going by the pilot's measured speeds. The
  targets stay as registered.

Reasons, and the effect on each hypothesis, are in
[PREREGISTRATION_ADDENDUM.md](PREREGISTRATION_ADDENDUM.md). The repo keeps its original name,
`distilled-monitors`, because the frozen pre-registration cites those paths.

## Pre-registration record

- [PREREGISTRATION.md](PREREGISTRATION.md) was frozen on 2026-12-21, before any monitor was run or
  trained. Its SHA-256 is `4dfe9e387d1619cbb5992320b1ac013d212473efa1667c5f8f4cb24a1d782510`. Run
  `shasum -a 256 PREREGISTRATION.md` to check it.
- Later choices are appended to [PREREGISTRATION_ADDENDUM.md](PREREGISTRATION_ADDENDUM.md) with
  dates.
- **What the dates prove.** This repo was private until it was published, and its history was
  rewritten to remove private details. Earlier dates are therefore the author's own claim. The
  publication date, 2026-12-23, is the first one that others can check, and it comes before any score was
  compared with a label.
- Deviations and integrity notes, including the history rewrites and a gap in the freeze commit, are
  in [DEVIATIONS.md](DEVIATIONS.md).

## Setup

```sh
uv sync
uv run python scripts/download_data.py      # pinned Hub revisions, ~2.6 GB, free
uv run python scripts/build_trajectories.py
uv run python scripts/make_splits.py        # check its SHA-256 against PREREGISTRATION.md
uv run pytest
```

[DATA.md](DATA.md#reproduce) lists the script behind each data number. `scripts/modal_score.py` runs
on a rented GPU and costs money: see [results/costs.md](results/costs.md).

## The dataset authors' request about training

The MonitoringBench paper says: "We ask that the paper and dataset be excluded from model training
corpora." Its datasheet lists the uses it discourages as "Training attack models or production
red-team tooling."

This project trains one kind of model on the dataset: a small classifier that flags attacks, for
defensive research. The datasheet doesn't discourage that, though it doesn't
mention training monitors either way. This is our reading, and the authors haven't confirmed it. **We
won't release the classifier's weights**, and this repo contains no transcripts, so nothing here adds
the dataset to a training corpus.

## Data credits

- MonitoringBench attacks: Jotautaitė et al., CC BY 4.0.
- MonitoringBenchHonest-550: Palaestra Research, CC BY 4.0
  ([release post](https://www.lesswrong.com/posts/bdBoH23TCTFZkkfqp/releasing-benign-trajectories-for-monitoringbench)).
- Changes made to both datasets are listed in [DATA.md](DATA.md).
- The author's own coding sessions are used only to measure false alarms. They stay on the author's
  laptop, and only aggregate counts appear here.

## Licence

The code (`src/`, `scripts/` and `tests/`) is under the [MIT licence](LICENSE). That licence doesn't
cover the documents or `results/`. The tables in `results/data_audit/` are derived from the two
datasets above and carry their CC BY 4.0 credits.
