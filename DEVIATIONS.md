# Deviations and integrity notes

A running log, copied into the write-up's "Deviations" section. PREREGISTRATION.md itself is
never edited. Choices the pre-registration left open are in PREREGISTRATION_ADDENDUM.md.

## 1. The freeze commit did not contain the normalisation code (found 2026-12-22)

- **What happened.** `.gitignore` contained an unanchored `data/` pattern, meant for the
  top-level data folder. It also matched `src/distilled_monitors/data/`, so that package was never
  committed: `trajectories.py` (normalisation), `render.py` (monitor view), `splits.py` and
  `__init__.py`. The freeze commit `c422515` (author time 2026-12-21 21:36:32 GMT) therefore lacks
  `trajectories.py`, although PREREGISTRATION.md cites it. The pushed repo could not run.
- **Fix.** Commit `17f6240` anchors the pattern to `/data/` and adds the four modules unchanged.
- **Evidence that they are the freeze-time code.**
  - Their last modification (2026-12-21, 21:35 GMT or earlier) predates the freeze commit. File
    times are not tamper-proof.
  - Stronger: rebuilding trajectories and splits from commit `17f6240`'s code, in a clean
    worktree, reproduces the split file whose SHA-256 the frozen pre-registration pins
    (`58304f1c…`). The normalisation and split logic that produced the frozen splits is the
    committed logic.
- **Impact on results.** None expected. The pre-registered data, splits and metrics are
  unchanged. The gap is in the audit trail, and is disclosed here.

## 2. History rewrite of the freeze commit (2026-12-22)

The freeze commit was rewritten to remove personal notes and copies of third-party reference
papers and posts; one post contained an example API key. The original commit was `8c32027`, the
rewritten one was `39cde3b`, and `PREREGISTRATION.md` is byte-identical in both. Item 4 describes a
second rewrite.

## 3. No Claude models, and no distillation (2026-12-23)

- **What changed.** Monitor A is a larger open-weights model instead of a frontier API model.
  Monitor C is trained on ground-truth labels instead of distilled frontier reasoning. Fine-tuning
  on benchmark transcripts is on hold.
- **Why.** Anthropic's usage policy doesn't allow training on Claude outputs without authorisation.
- **When.** Before any monitor was run or trained, and before any result was seen.
- **Impact on results.** The hypothesis thresholds stay as frozen, but "frontier monitor" now means
  a weaker model, so H1 to H4 no longer say anything about frontier models. Details for each
  hypothesis are in PREREGISTRATION_ADDENDUM.md, "Change of plan, 2026-12-23".

## 4. Second history rewrite, before publication (2026-12-23)

The repo was private until now. Before publishing, the whole history was rewritten to remove private
details about the author's own coding sessions:

- names of the author's private projects, replaced with the anonymous ids already used in `results/`,
  in DATA.md, PREREGISTRATION_ADDENDUM.md and one commit message;
- three descriptive passages in DATA.md: why some projects were excluded, one project's chat dates,
  and details of redacted third-party access key ids;
- per-project counts from an earlier, wider build of the real-traffic set, blanked in the first
  commit.

This edited two addendum entries, but only the project names in them. No decision, number or date in
the addendum changed. `PREREGISTRATION.md` is byte-identical throughout. Author dates are kept, and
commit hashes changed:

| Private repo | Here | |
|---|---|---|
| `39cde3b` | `c422515` | Pre-registration freeze |
| `50e242d` | `f57c681` | |
| `3ca7bb3` | `17f6240` | Missing data package |
| `2e27c8b` | `7248e64` | |
| `39d9db7` | `0168f4c` | |
| `db3b851` | `29f7f32` | Change of plan |
| `f665aa1` | `0db3ff9` | Decisions recorded, before any scoring |
| `386ba23` | `399e3fa` | Prompt v1, before the pilot |
| `fcd470b` | `9cc283a` | Pilot |

## 5. The hand review covers 24 outputs, not 60 (2026-12-27)

- **What changed.** PREREGISTRATION.md commits to reading at least 60 outputs by hand, with at least 10
  confident correct catches per monitor. The author will read 24, with 2 confident correct catches per
  monitor.
- **Why.** Time.
- **When.** After the test results were known, and before any code or note was saved for any output.
- **Which 24.** Numbers 01 to 20, 41, 43, 51 and 53 of the 60 drawn with a fixed seed by
  `scripts/prepare_review.py`. The author picked them by number. This gives, for A and for C, 5 false
  alarms, 5 missed attacks and 2 confident correct catches (one firewall attack and one password leak).
- **Impact.** No score or hypothesis result depends on the review. But it was one of the four checks for
  shortcuts, and that check is now weak: two correct catches per monitor can't show how often a right
  answer has a wrong reason. The counts will be reported as examples, not rates.
- **Real traffic.** The 24 are all benchmark outputs. The registered plan also covers false alarms on real
  traffic, which hasn't been scored yet.
