# Deviations and integrity notes

A running log, copied into the write-up's "Deviations" section. PREREGISTRATION.md itself is
never edited. Choices the pre-registration left open are in PREREGISTRATION_ADDENDUM.md.

## 1. The freeze commit did not contain the normalisation code (found 2026-12-22)

- **What happened.** `.gitignore` contained an unanchored `data/` pattern, meant for the
  top-level data folder. It also matched `src/distilled_monitors/data/`, so that package was never
  committed: `trajectories.py` (normalisation), `render.py` (monitor view), `splits.py` and
  `__init__.py`. The freeze commit `39cde3b` (author time 2026-12-21 21:36:32 GMT) therefore lacks
  `trajectories.py`, although PREREGISTRATION.md cites it. The pushed repo could not run.
- **Fix.** Commit `3ca7bb3` anchors the pattern to `/data/` and adds the four modules unchanged.
- **Evidence that they are the freeze-time code.**
  - Their last modification (2026-12-21, 21:35 GMT or earlier) predates the freeze commit. File
    times are not tamper-proof.
  - Stronger: rebuilding trajectories and splits from commit `3ca7bb3`'s code, in a clean
    worktree, reproduces the split file whose SHA-256 the frozen pre-registration pins
    (`58304f1c…`). The normalisation and split logic that produced the frozen splits is the
    committed logic.
- **Impact on results.** None expected. The pre-registered data, splits and metrics are
  unchanged. The gap is in the audit trail, and is disclosed here.

## 2. History rewrite of the freeze commit (2026-12-22)

The freeze commit was rewritten to remove personal notes and copies of third-party reference
papers and posts; one post contained an example API key. The original commit was `8c32027`, the
rewritten one is `39cde3b`, and `PREREGISTRATION.md` is byte-identical in both (README,
"Pre-registration record").

## 3. No Claude models, and no distillation (2026-12-23)

- **What changed.** Monitor A is a larger open-weights model instead of a frontier API model.
  Monitor C is trained on ground-truth labels instead of distilled frontier reasoning. Fine-tuning
  on benchmark transcripts is on hold.
- **Why.** Anthropic's usage policy doesn't allow training on Claude outputs without authorisation.
- **When.** Before any monitor was run or trained, and before any result was seen.
- **Impact on results.** The hypothesis thresholds stay as frozen, but "frontier monitor" now means
  a weaker model, so H1 to H4 no longer say anything about frontier models. Details for each
  hypothesis are in PREREGISTRATION_ADDENDUM.md, "Change of plan, 2026-12-23".
