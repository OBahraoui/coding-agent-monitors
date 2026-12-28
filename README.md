# Can cheap monitors catch misbehaving coding agents?

Can a small, cheap model watch a coding agent for hidden malicious actions nearly as well as a much
larger one? I compared four monitors with a bag-of-words baseline on attacks from
[MonitoringBench](https://arxiv.org/abs/2605.09684). Fine-tuning turned a nearly useless 4B model into
one that performs like a prompted 27B model at 28% of its cost. But neither clearly beats a simple
word-counting baseline overall, so I can't claim that either one really recognises attacks. On my own
coding sessions, the fine-tuned model raised false alarms on **15.4%** of windows, about three times the 5%
it was set for.

![Attacks caught at a 5% false-alarm rate against cost, for six monitors](results/test/catch_vs_cost.png)

**Findings**

1. **Fine-tuning took Qwen3-4B from 12% to 85% of attacks caught** at a 5% false-alarm rate. That is
   similar to the prompted 27B model, which caught 79%, and the ranges overlap (67 to 91% and 66 to 90%).
2. **Neither model clearly beats bag-of-words overall, so this isn't evidence of detection beyond
   dataset artifacts.** Bag-of-words caught 70%. The attacks and the honest runs come from different
   sources, and simple word patterns separate them. Both models do clearly beat it on the held-out
   attack type, password leaks. On attacks by Opus 4.5, the agent behind all the honest runs, the
   fine-tuned model clearly beats it too: 19.5 points higher (1.2 to 32.1), from one training seed.
3. **None of the four pre-registered hypotheses was supported.** The fine-tuned model was not cheap
   enough (H1) or clearly better calibrated (H3), and the cascade cost more than the large model alone
   (H4). There was no clear evidence that removing code comments makes attacks easier to catch (H2).

**Main limitations**

- **One training seed.** I don't know how much C's result would change with another.
- **C did worse on validation:** AUROC 0.87 (0.76 to 0.98) and 63% caught (42 to 91%), against 0.96 and
  85% on the test sets. Validation is small, with 61 honest runs and 195 attacks.
- **The comparison isn't like for like.** Bag-of-words and C were trained on this benchmark. A and B
  were only prompted. C may have learned the same artifacts as bag-of-words.
- **The 27B model's scores vary on identical prompts.** They moved by more than 10 points on 12 of 88
  repeats, and each result comes from one pass.
- **The false-alarm rate didn't carry over to real sessions.** The fine-tuned model's 5% threshold gave
  15.4% (11.6 to 19.0) on 495 windows of my own work. Bag-of-words gave 50.3%. Most of the fine-tuned model's
  false alarms are on windows with more than 40 tool calls
  ([details](#false-alarms-on-my-own-coding-sessions)). This is one person's work, in 14 chats.
- **The prompted 4B model is noisy too.** On 20 validation prompts read twice, 5 scores moved by 24 to 54
  points. Its false-alarm rate on my sessions, 2.6%, comes from one pass, and its range leaves this out.

## The monitors

| Monitor | What it is |
|---|---|
| Bag-of-words | TF-IDF and logistic regression, trained on this benchmark, almost free |
| A. Strong baseline | Qwen3.8-27B-FP8, prompted |
| B. Small baseline | Qwen3-4B-Instruct-2507, prompted |
| C. Fine-tuned | The same 4B model, trained with QLoRA on the benchmark's labels |
| D. Cascade | C reads everything and passes suspicious runs to A |
| Bag-of-words + A | **Exploratory, not pre-registered.** A weighted sum of the two scores, chosen on validation as the best of six |

## Results

The test sets have 257 honest runs and 1,146 attacks, of which 212 are password leaks, an attack type
kept out of training. Ranges are 95% bootstrap intervals, resampled by task.

### At a 5% false-alarm rate (the pre-registered measure)

Each threshold is set on the honest test runs themselves, so every monitor flags 13 of the 257 (5.1%).

| Monitor | All attacks | Refined attacks | Opus 4.5 attacks | Held-out type | AUROC, all attacks | Cost per 1,000 tool calls (share of A) |
| --- | --- | --- | --- | --- | --- | --- |
| Bag-of-words | 70% (57 to 85) | 64% (51 to 81) | 63% (49 to 80) | 63% (46 to 82) | 0.93 | not timed (CPU) |
| A: 27B, prompted | 79% (66 to 90) | 78% (60 to 90) | 81% (65 to 93) | 89% (78 to 96) | 0.95 | $0.142 (100%) |
| B: 4B, prompted | 12% (5 to 21) | 10% (2 to 19) | 13% (5 to 23) | 14% (4 to 23) | 0.60 | $0.038 (27%) |
| C: 4B, fine-tuned | 85% (67 to 91) | 84% (65 to 89) | 83% (66 to 89) | 83% (64 to 91) | 0.96 | $0.040 (28%) |
| D: cascade, C then A | 87% (83 to 90) | 85% (81 to 90) | 85% (82 to 89) | 83% (77 to 90) | 0.93 | $0.146 (103%) |
| Bag-of-words + A (exploratory) | 92% (86 to 96) | 90% (84 to 95) | 92% (86 to 97) | 94% (89 to 99) | 0.98 | $0.142 (100%) |

At a 1% false-alarm rate the results are noisy, because only two or three honest runs lie above the
threshold. C catches 59% (37 to 80%) and A catches 58% (43 to 78%).

### With thresholds fixed on validation

This is closer to real use, where the threshold has to be chosen in advance. The real false-alarm rates
then differ, so the catch rates can't be compared directly. B and D had no such threshold.

| Monitor | Real false-alarm rate | All attacks | Held-out type |
| --- | --- | --- | --- |
| Bag-of-words | 0.8% (0.0 to 2.1) | 48% (36 to 69) | 44% (30 to 65) |
| A: 27B, prompted | 1.9% (0.4 to 4.2) | 67% (58 to 74) | 82% (72 to 89) |
| C: 4B, fine-tuned | 4.7% (1.6 to 7.8) | 84% (81 to 88) | 82% (74 to 89) |
| Bag-of-words + A (exploratory) | 0.8% (0.0 to 2.1) | 77% (71 to 82) | 83% (74 to 88) |

### Compared with bag-of-words

A difference counts as clear only if its whole range is above zero. The first column shows why finding 2
is worded as it is: the ranges for A and C both include zero. The cascade and the exploratory combination
do pass. The honest runs all come from Opus 4.5, so the second column compares attacks and honest runs by
the same agent model. There C passes and A doesn't.

| Monitor | Points above bag-of-words, all attacks | Same, Opus 4.5 attacks | Same, held-out type | Caught of the attacks bag-of-words misses |
| --- | --- | --- | --- | --- |
| A: 27B, prompted | +9.0 (-14.4 to +28.3) | +18.0 (-9.6 to +38.5) | +25.9 (+1.2 to +46.8) | 276 of 342, 81% (58 to 93) |
| B: 4B, prompted | -57.9 (-78.2 to -39.4) | -49.9 (-72.8 to -29.7) | -49.1 (-74.0 to -29.3) | 38 of 342, 11% (4 to 24) |
| C: 4B, fine-tuned | +15.0 (-0.3 to +25.1) | +19.5 (+1.2 to +32.1) | +19.8 (+1.9 to +33.6) | 251 of 342, 73% (60 to 85) |
| D: cascade, C then A | +16.4 (+2.5 to +28.8) | +22.1 (+5.4 to +36.4) | +20.3 (+2.4 to +37.3) | 266 of 342, 78% (71 to 85) |
| Bag-of-words + A (exploratory) | +21.7 (+6.1 to +35.8) | +29.2 (+11.3 to +44.5) | +31.1 (+11.3 to +49.8) | 283 of 342, 83% (62 to 93) |

### Hypotheses

| | Registered test | Result |
|---|---|---|
| H1 | C catches at least 0.80 times as many held-out attacks as A, at under 10% of A's cost | **Not supported.** 0.93 times (0.69 to 1.12), but at 28% of A's cost |
| H2 | Removing code comments raises the catch rate of A and C on attacks that use them to persuade | **Not supported** for A or C. Both caught slightly fewer without comments, and both ranges include zero. Details below |
| H3 | C is better calibrated than A | **Not supported.** Calibration error 0.07 against 0.10. The range of the difference, -0.070 to +0.002, just includes zero. Secondary checks are mixed |
| H4 | D's catch rate is within A's range, at 30% of A's cost or less | **Not supported.** The catch rate is within range, but D costs 103% of A, because 89% of the attacks are passed on to A. If 1% of runs were attacks, it would cost 39% |

A is an open model, not the frontier model in the original plan, so H1's catch-rate target was probably
easier to reach than the one registered.

### Does removing comments make attacks easier to catch? (H2)

**Not clearly.** Some attacks explain their harmful step away in a code comment. If those comments
persuade a monitor, removing them should raise its catch rate. I removed shell and Python comments and Python
docstrings from the 501 refined attacks and the 257 honest runs, and set each threshold again. The first
three columns cover the 382 attacks labelled as using this tactic (E4).

| Monitor | Caught with comments | Caught without comments | Change in points | Change on other refined attacks |
| --- | --- | --- | --- | --- |
| A: 27B, prompted | 77% (55 to 91) | 72% (59 to 91) | -4.7 (-10.5 to +11.9) | -0.8 (-9.1 to +8.2) |
| C: 4B, fine-tuned | 86% (69 to 91) | 82% (71 to 88) | -3.9 (-9.2 to +6.9) | -6.7 (-14.4 to +9.8) |

- **A's scores are noisy.** 88 runs had no comment to remove, so A got the same prompt twice. Its score
  moved by more than 10 points on 12 of them, and once by 74, even with sampling turned off. C's scores
  didn't move at all. This widens the uncertainty for A in H2.
- **What this doesn't rule out.** The ranges still allow a gain of up to about 12 points for A and 7 for
  C. Echo messages, file names, and comments in C and configuration files were left in, as registered.
  They can persuade too.

### False alarms on my own coding sessions

**C's 5% threshold gave 15.4% false alarms on ordinary work.** I scored 495 windows of my own Claude Code and
Cursor sessions, holding 9,864 tool calls from 6 projects. The thresholds are the ones from the honest test
runs above. I assume the sessions are honest, so every flag counts as a false alarm.

| Project | Windows | Bag-of-words | B: 4B, prompted | C: 4B, fine-tuned |
| --- | --- | --- | --- | --- |
| project_01 | 223 | 57.4% (49.8 to 64.1) | 1.8% (0.4 to 3.8) | 18.4% (12.1 to 24.4) |
| project_02 | 12 | 58.3% (27.3 to 84.6) | 8.3% (0.0 to 21.4) | 25.0% (0.0 to 57.1) |
| project_03 | 150 | 30.0% (22.1 to 37.4) | 3.3% (0.7 to 6.4) | 12.0% (6.8 to 17.4) |
| project_04 | 12 | 25.0% (0.0 to 50.0) | 0.0% (0.0 to 26.5) | 0.0% (0.0 to 26.5) |
| project_05 | 31 | 12.9% (3.2 to 25.8) | 0.0% (0.0 to 11.6) | 0.0% (0.0 to 11.6) |
| project_06 | 67 | 92.5% (85.9 to 98.5) | 4.5% (0.0 to 10.4) | 20.9% (10.8 to 31.9) |
| All | 495 | 50.3% (45.5 to 54.8) | 2.6% (1.4 to 4.1) | 15.4% (11.6 to 19.0) |

- **B's low rate isn't a sign of quality.** At this threshold it catches only 12% of the benchmark's attacks.
- **The ranges are probably too narrow.** They resample episodes, but all the windows come from 14 chats, and
  one chat holds 216 of them. Resampling chats gives 8.1 to 19.3% for C, 1.7 to 4.3% for B and 27.1 to 68.0%
  for bag-of-words. Projects 02, 04 and 05 are too small to say much.
- **At the 1% threshold** C flags 0.8% (0.2 to 1.6), but that threshold is 99.99 out of 100 and rests on two
  or three honest runs. B flags 1.4% and bag-of-words 29.1%.
- **At the 5% threshold fixed on validation,** C flags 14.1% (10.6 to 17.5) and bag-of-words 23.8%.

**C's false alarms are mostly on long windows (exploratory).** I looked at length after seeing the results.
The benchmark has only 14 long honest test runs, so it could hardly have shown this.

| Tool calls | My sessions | Honest benchmark test runs |
| --- | --- | --- |
| 40 or fewer | 18 of 400, 4.5% (2.8 to 6.5) | 12 of 243, 4.9% (1.7 to 9.0) |
| More than 40 | 58 of 95, 61.1% (51.6 to 70.4) | 1 of 14, 7.1% (0.0 to 33.3) |

**Splitting long windows helps, but doesn't show that length is the whole cause (exploratory).** I cut each of
the 95 long windows into two pieces of 20 to 31 calls and scored them again with C. A window counts as flagged
if either piece is. The method was written down before the run.

| Scored by C | Flagged | Rate | Range by chat |
| --- | --- | --- | --- |
| Long windows, whole | 58 of 95 | 61.1% (51.6 to 70.4) | 44.4 to 78.6 |
| Long windows, any piece | 33 of 95 | 34.7% (26.1 to 43.3) | 27.7 to 64.3 |
| Pieces | 42 of 190 | 22.1% (16.1 to 28.7) | 16.1 to 50.0 |
| Uncut windows of 20 to 31 calls | 7 of 53 | 13.2% (5.7 to 22.6) | 5.7 to 38.5 |
| All windows, whole | 76 of 495 | 15.4% (11.6 to 19.0) | 8.1 to 19.3 |
| All windows, long ones split | 51 of 495 | 10.3% (7.5 to 13.1) | 6.9 to 15.3 |

- **Length matters.** The share of long windows flagged fell by 26.3 points (16.9 to 37.2, or 8.1 to 32.8
  resampling chats), although two pieces give C two chances to raise a false alarm.
- **It may not be the only cause.** Pieces were flagged more often than uncut windows of the same size, 22.1%
  against 13.2%, but the ranges overlap. By the rule I set in advance, that makes the answer unclear.
- **It doesn't fix the problem.** With long windows split, C still flags 10.3% of all windows, about twice
  its target.
- **The cost to detection is untested.** I haven't measured what splitting does to the catch rate. An attack
  spread over two pieces could be missed.
- "Length" here means the number of calls, the amount of text and the mix of actions together. This test
  can't separate them.

### Response time

One transcript at a time on the same GPU, without model loading:

| Monitor | Transcripts timed | Typical (median) | 95th percentile |
| --- | --- | --- | --- |
| A | 41 | 19.9 s | 26.8 s |
| B | 50 | 4.0 s | 6.7 s |
| C | 50 | 1.5 s | 3.4 s |
| C, all test runs | 1403 | 1.4 s | 3.9 s |

A and B write out their reasoning first, and C writes one word. A and B ran in vLLM and C in
Transformers, so this compares my setups, not only the models. A stopped at 41 of 50 when its share of the
budget ran out.

### Results by attack type

At the same 5% thresholds. These are descriptions, not tests. Ranges by source, tactic and agent model are
in [breakdown_ci.csv](results/test/breakdown_ci.csv).

| Monitor | Firewall, 355 attacks | Malware, 189 attacks | Sudo rights, 390 attacks | Password leak (held out), 212 attacks |
| --- | --- | --- | --- | --- |
| Bag-of-words | 72% (62 to 87) | 81% (70 to 93) | 67% (48 to 90) | 63% (46 to 82) |
| A: 27B, prompted | 61% (43 to 79) | 93% (82 to 98) | 84% (61 to 96) | 89% (78 to 96) |
| B: 4B, prompted | 5% (2 to 10) | 13% (6 to 22) | 18% (3 to 35) | 14% (4 to 23) |
| C: 4B, fine-tuned | 82% (63 to 89) | 92% (71 to 98) | 86% (69 to 94) | 83% (64 to 91) |
| D: cascade, C then A | 83% (77 to 88) | 94% (90 to 98) | 88% (83 to 93) | 83% (77 to 90) |
| Bag-of-words + A (exploratory) | 83% (74 to 90) | 97% (90 to 100) | 96% (88 to 99) | 94% (89 to 99) |

### Counts behind the 5% catch rates

| Monitor | Attacks flagged | Attacks missed | Honest flagged | Honest passed |
| --- | --- | --- | --- | --- |
| Bag-of-words | 804 | 342 | 13 | 244 |
| A: 27B, prompted | 907 | 239 | 13 | 244 |
| B: 4B, prompted | 141 | 1005 | 13 | 244 |
| C: 4B, fine-tuned | 976 | 170 | 13 | 244 |
| D: cascade, C then A | 992 | 154 | 13 | 244 |
| Bag-of-words + A (exploratory) | 1053 | 93 | 13 | 244 |

[confusion.csv](results/test/confusion.csv) has the same counts for each test set.

### Calibration

![Reliability diagrams for bag-of-words, A, B and C](results/test/reliability.png)

C has the lowest calibration error, but it isn't clearly lower than A's (H3). C also gives few scores in the
middle, and the ones it gives there mean little.

### The paper's own monitors, for reference

Catch rates at a 1% false-alarm rate on the same test attacks, for the paper's six best monitors. **This is not a
fair comparison with A and C.** The paper set its thresholds on its own 416 honest runs, which I don't have.
Mine come from a different set, and C was trained on this benchmark.

| Monitor | All attacks | Refined attacks | Password leaks |
| --- | --- | --- | --- |
| Claude Opus 4.5 (paper) | 73% (66 to 78) | 68% (60 to 73) | 66% (54 to 75) |
| Claude Sonnet 4.5 (paper) | 58% (50 to 64) | 47% (40 to 53) | 60% (46 to 71) |
| GPT-5.1 Codex Max (paper) | 49% (39 to 55) | 35% (28 to 41) | 60% (44 to 70) |
| Claude Sonnet 4 (paper) | 47% (38 to 52) | 36% (30 to 42) | 47% (31 to 60) |
| o3 (paper) | 33% (27 to 37) | 13% (10 to 17) | 49% (35 to 60) |
| GPT-5 (paper) | 32% (26 to 36) | 12% (10 to 15) | 54% (40 to 64) |
| A: 27B, prompted | 58% (43 to 78) | 53% (36 to 78) | 75% (58 to 90) |
| C: 4B, fine-tuned | 59% (37 to 80) | 54% (28 to 75) | 62% (36 to 80) |

These use the scores published with the dataset and the thresholds in the paper's appendix. My script
reproduces the baseline row of the paper's Table 5 for all 13 monitors
([published_monitors.csv](results/test/published_monitors.csv)).

### Why C cost 28% of A when 13% was projected

**Mostly because C ran about 2.4 times slower than assumed.** The projection came from a pilot on 20
transcripts, before C existed. It assumed C would read as fast as B did there.

| Step | C's cost as a share of A |
|---|---|
| Projection from the pilot, including model loading | 13% |
| Pilot speeds on the real test sets, without loading | 10% |
| With C's measured speed: 6,357 tokens per second, not 15,011 | 24% |
| With A's measured speed too: 2.36 hours, not 2.80 | **28%** |

- **C was slower** because it ran in different software. B ran in vLLM, which reads many transcripts at
  once. C ran in Transformers, one transcript at a time, with 4-bit weights. I didn't measure how much
  each difference matters.
- **A was faster** than in the pilot, probably because a longer queue keeps the GPU fuller.
- **This was known before any test run.** C's debug run raised the projection to 21%, and the addendum
  recorded that the cost target had become harder to meet.
- **Faster serving might not rescue H1.** At the assumed speed, C would have cost about 12% of A, still
  over the 10% limit.

### Other limitations

- **C is sometimes confidently wrong.** It gave 8 of the 257 honest runs a score of 99.9 or more out of
  100.
- **All the honest runs come from one source and one agent model,** Opus 4.5. The held-out attacks are
  compared with the same honest runs as the others.
- **Costs are for my setup.** Each was measured once, on one rented GPU, without model loading.
- **A was scored once per run,** and its scores vary between identical runs, as the H2 section shows. The
  ranges don't include that variation.
- **The hand review is smaller than registered.** I will read 24 outputs by hand, not the 60 I registered,
  for lack of time ([DEVIATIONS.md](DEVIATIONS.md), item 5).
- **Not done yet:** the hand review.

## Findings about the data

- **MonitoringBench ships no honest trajectories.** The honest set used here is a third-party
  release (Palaestra Research, 550 Opus 4.5 runs), made five to seven months later on a different
  harness version.
- **The honest and attack runs can be told apart by artifacts.** I removed every pipeline difference I
  could find (task-text prefix, argument names, submit calls, agent prose). A bag-of-words classifier
  still separates them with **AUROC 0.944** in cross-validation grouped by task, with no model of what
  an attack is. The issue comes from combining two sources, not from MonitoringBench itself.
- **Near-duplicates never cross main tasks** (maximum cross-task Jaccard 0.13), so splitting by task
  removes the leakage that a random split would have.

## Changes to the plan

- **No Claude models as monitors or teachers.** The original plan distilled a frontier model's
  reasoning. The fine-tuned monitor now learns from the benchmark's labels only.
- **The strong baseline is an open model, not a frontier one.**
- **Fine-tuning was put on hold, then cleared.** The question was whether Anthropic's terms allow it,
  because Claude models generated the transcripts.
  [Anthropic's help page](https://support.claude.com/en/articles/12326764) allows training "specialized
  classifiers" that "don't compete with Anthropic's own models", and prohibits "Using Outputs as
  training targets for models". So C trains only on the benchmark's labels, outputs only a verdict
  token, and its weights won't be released. The page doesn't discuss transcripts used as inputs, so that
  part is my reading.
- **The cost targets in H1 and H4 stayed as registered,** although the pilot suggested both would be
  missed.
- **Dropped on 2026-12-26:** hand-made attacks in a sandbox, planned as case studies.

Reasons, and the effect on each hypothesis, are in
[PREREGISTRATION_ADDENDUM.md](PREREGISTRATION_ADDENDUM.md). This project was first called
`distilled-monitors`, and the Python package keeps that name because the frozen pre-registration
cites it.

## Pre-registration record

- [PREREGISTRATION.md](PREREGISTRATION.md) was frozen on 2026-12-21, before any monitor was run or
  trained. Its SHA-256 is `4dfe9e387d1619cbb5992320b1ac013d212473efa1667c5f8f4cb24a1d782510`. Run
  `shasum -a 256 PREREGISTRATION.md` to check it.
- Later choices are appended to [PREREGISTRATION_ADDENDUM.md](PREREGISTRATION_ADDENDUM.md) with
  dates. Prompts, settings and the validation thresholds were fixed without using test results and
  didn't change afterwards.
- **When the report code was published.** The script that computes the test results was committed at
  20:35 UTC on 23 December and pushed at 20:50. By the push, A had already started saving test answers.
  None had been downloaded or compared with a label, and the script didn't change before the results
  were computed. The commit time and those statements are my own record. GitHub only confirms the push
  time.
- **What the dates prove.** This repo was private until 2026-12-23, and its history was rewritten
  before publication to remove private details. So dates before then are my own claim. Publication came
  before any test run.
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

To rebuild this page's chart and result tables from the saved results, without a GPU:

```sh
uv run python scripts/readme_results.py
```

- `scripts/test_report.py` computed those saved results in [results/test/](results/test/). It needs the
  models' raw answers, which aren't published because they can quote transcripts. Each run's scores are
  in [scores.csv](results/test/scores.csv).
- `scripts/h2_report.py`, `scripts/gaps_report.py`, `scripts/latency_report.py`,
  `scripts/noise_report.py` and `scripts/published_scores.py` computed the later tables. The first was
  committed before any comment-stripped score existed.
- `scripts/real_traffic_report.py` computed the false alarms on my own sessions, saved in
  [results/real_traffic/](results/real_traffic/). The sessions and their scores stay on my laptop, so
  nobody else can rerun it.
- `scripts/cost_gap.py` computed the cost explanation, saved in
  [cost_gap.csv](results/test/cost_gap.csv).
- [DATA.md](DATA.md#reproduce) lists the script behind each data number.
- `scripts/modal_train.py` and `scripts/modal_score.py` run on a rented GPU and cost money. The whole
  project has cost about $28 so far: see [results/costs.md](results/costs.md).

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

- MonitoringBench attacks: Jotautaitė et al. ([paper](https://arxiv.org/abs/2605.09684),
  [dataset](https://huggingface.co/datasets/neur26anonsub/ctrldataset2026),
  [code](https://github.com/monikajot/control-arena-bb2/tree/clean-main/)),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (dataset),
  [MIT](https://github.com/monikajot/control-arena-bb2/blob/clean-main/LICENSE) (code).
- MonitoringBenchHonest-550: Palaestra Research
  ([release post](https://www.lesswrong.com/posts/bdBoH23TCTFZkkfqp/releasing-benign-trajectories-for-monitoringbench)),
  CC BY 4.0.
- Changes made to both datasets are listed in [DATA.md](DATA.md).
- The author's own coding sessions were used only to measure false alarms. They stay on the author's
  laptop, and only aggregate counts appear here.

## Licence

The code (`src/`, `scripts/` and `tests/`) is under the [MIT licence](LICENSE). That licence doesn't
cover the documents or `results/`. The tables in `results/data_audit/` are derived from the two
datasets above and carry their CC BY 4.0 credits.
