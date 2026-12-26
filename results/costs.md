# Cost log

**Cap: $28 on Modal in total for December 2026**, including storage. Raised to $29.50 on 2026-12-26 for H2. No other paid
provider is used. The spam practice run was skipped to save budget. Ask before any run projected to cost more than $5.

(The original cap, about $120 across an API account and a rented GPU, was dropped on 2026-12-23.)

## Spend

| Date | Item | Provider | Cost (USD) | Running total |
|---|---|---|---|---|
| 2026-12-21 | Day 1: data download, local analysis (no API or GPU use) | — | 0.00 | 0.00 |
| 2026-12-21 | Day 1b: real-traffic build, scrubber, pre-registration freeze (local only) | — | 0.00 | 0.00 |
| 2026-12-23 | Change of plan, cost projection (local only) | — | 0.00 | 0.00 |
| 2026-12-23 | Weight downloads, A and B (CPU) | Modal | 0.03 | 0.03 |
| 2026-12-23 | Pilot B, 20 val trajectories | Modal | 0.13 | 0.15 |
| 2026-12-23 | Pilot A, first attempt: failed at engine start, nothing scored | Modal | 0.14 | 0.30 |
| 2026-12-23 | Pilot A, 20 val trajectories | Modal | 0.31 | 0.60 |
| 2026-12-23 | Val, prompt v1, B (257 transcripts) | Modal | 0.42 | 1.02 |
| 2026-12-23 | Val, prompt v1, A (257 transcripts) | Modal | 1.67 | 2.69 |
| 2026-12-23 | Val, prompt v2, A (257 transcripts) | Modal | 1.70 | 4.41 |
| 2026-12-23 | Training debug run, first attempt: failed at model load, nothing trained | Modal | 0.02 | 4.43 |
| 2026-12-23 | Training debug run for C, 48 train transcripts | Modal | 0.68 | 5.11 |
| 2026-12-23 | A on both test sets (1,403 transcripts) | Modal | 5.91 | 11.02 |
| 2026-12-23 | Full training of C, one seed, 245 steps | Modal | 8.80 | 19.82 |
| 2026-12-24 | C on val (256 transcripts) | Modal | 0.38 | 20.20 |
| 2026-12-24 | B on both test sets (1,403 transcripts) | Modal | 1.68 | 21.88 |
| 2026-12-24 | C on both test sets (1,403 transcripts) | Modal | 1.63 | 23.51 |
| 2026-12-26 | Weight downloads, A and B, for H2 | Modal | 0.03 | 23.55 |
| 2026-12-26 | H2: A on 758 comment-stripped transcripts, and response times on 41 | Modal | 3.46 | 27.01 |
| 2026-12-26 | H2: C on 758 comment-stripped transcripts | Modal | 0.68 | 27.69 |
| 2026-12-26 | Response times of B on 50 transcripts | Modal | 0.23 | 27.92 |

Modal amounts come from `modal billing report`, read minutes after the runs, so they may still rise a
little. Running totals are rounded from unrounded amounts.

**Checked again on 2026-12-24 at 09:42 UTC: $23.52 billed, with no line for storage.** The Volume held
about 37 GiB for less than a day and was deleted that morning. At list price, with up to four more days
billed after deletion, storage adds at most about $0.60, so the total is about $24.

**After the H2 session, 2026-12-26: $27.92 billed, still with no line for storage.** The approved session
was estimated at $4.28 (`results/cost_estimates/h2_session.csv`) and cost $4.40. Its limits were $5.50 for
the session and $29.50 for the month. With all storage at list price, the month comes to at most about
$28.90. The second Volume was deleted the same day.

## Projection after the debug run

From `scripts/training_cost.py`; the table is in `results/training/budget.csv`. One full training run
is projected at $8.71. With one seed and every test run, the month comes to $25.60 before storage, and
$28.91 with a whole month of storage at list price, which is over the cap.

## Volume storage

Storage is billed separately from compute, and stopping compute does not stop it. Modal's list
price is $0.09 per GiB per month. The pricing page also lists 1 TiB per month free, but we budget at
list price. Deleted files can be billed for up to four more days.

- Keep on the Volume: A's and B's weights (39 GB if A is Qwen3.8-27B-FP8), the rendered val and test inputs, and predictions.
- Never upload: raw logs, `data/cache/trajectories.jsonl`, or any real traffic.
- [x] **2026-12-24: whole Volume deleted,** including A's weights, after checking that the predictions,
  inputs and checkpoints matched local copies byte for byte. `modal volume list` is empty.
- [x] **2026-12-26: second Volume (H2) deleted,** after the same check. `modal volume list` is empty.
