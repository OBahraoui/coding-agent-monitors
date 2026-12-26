"""How much do A's and C's scores move when the same prompt is scored twice? Local and free.

88 of the H2 transcripts have no comment to remove, so both views send the identical prompt. This is a
description added after the H2 result, not a registered test.

Usage: uv run python scripts/noise_report.py    Writes results/test/repeat_noise.csv
"""

from __future__ import annotations

import pandas as pd

from distilled_monitors.eval.metrics import threshold_at_fpr


def main() -> None:
    d = pd.read_csv("results/test/h2_scores.csv")
    rows = []
    for m in ("A", "C"):
        old, new = d[f"{m} standard"], d[f"{m} stripped"]
        honest = d.label == 0
        flags = [s > threshold_at_fpr(s[honest].to_numpy(), 0.05) for s in (old, new)]
        gap = (new - old).abs()[~d.changed]
        rows.append(
            {
                "monitor": m,
                "identical_prompts": len(gap),
                "median_change": gap.median(),
                "moved_over_10_points": (gap > 10).sum(),
                "largest_change": gap.max(),
                "flag_changed": (flags[0] != flags[1])[~d.changed].sum(),
            }
        )
    t = pd.DataFrame(rows).round(2)
    t.to_csv("results/test/repeat_noise.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
