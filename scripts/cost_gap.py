"""Why C cost 28% of A when the pilot projected 13%. Local and free.

Moves from the projection to the measurement one step at a time. Needs data/predictions/, which is
not in git; the result is saved in results/test/cost_gap.csv.

Usage: uv run python scripts/cost_gap.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from test_report import C_FILE, input_tokens, throughput

PILOT = Path("results/pilot")
TEST_SETS = ["test_id", "test_ood"]


def main() -> None:
    projected = pd.read_csv(PILOT / "pilot_val20_projection.csv")
    projected = projected[projected.split.isin(TEST_SETS)].groupby("monitor").usd.sum()
    pilot = pd.read_csv(PILOT / "pilot_val20_summary.csv").set_index("model")
    budget = pd.read_csv("results/training/budget.csv").set_index("item").usd

    a, c = input_tokens("test_v1", "A"), input_tokens("test_c", C_FILE[:-6])
    # C was assumed to read at the speed B reached in the pilot, and to write one token.
    c_pilot = c.sum() / pilot.read_tok_per_s["B"]
    writing = len(a) * pilot.mean_output_tokens["A"] / pilot.write_tok_per_s["A"]
    a_pilot = a.sum() / pilot.read_tok_per_s["A"] + writing
    a_real = a.sum() * throughput("test_v1", "A")
    c_real = c.sum() * throughput("test_c", C_FILE[:-6])

    a_debug, c_debug = budget["A: score both test sets"], budget["C: score both test sets"]
    steps = [
        ("projection from the pilot, with model loading",
         projected["C (one token)"] / projected["A"]),
        ("projection after C's debug run, with model loading", c_debug / a_debug),
        ("pilot speeds, answering time only", c_pilot / a_pilot),
        ("C at its measured speed, A at its pilot speed", c_real / a_pilot),
        ("both at their measured speeds", c_real / a_real),
        ("if C had run at the assumed speed, A as measured", c_pilot / a_real),
    ]  # fmt: skip
    rows = [("C's cost as a share of A", s, v) for s, v in steps]
    rows += [
        ("C, input tokens per second", "assumed", pilot.read_tok_per_s["B"]),
        ("C, input tokens per second", "measured", c.sum() / c_real),
        ("A, hours to answer the test sets", "at pilot speed", a_pilot / 3600),
        ("A, hours to answer the test sets", "measured", a_real / 3600),
    ]
    table = pd.DataFrame(rows, columns=["quantity", "case", "value"]).round(4)
    table.to_csv("results/test/cost_gap.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
