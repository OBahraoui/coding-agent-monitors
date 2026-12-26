"""Response time per transcript, one at a time on one L40S. From saved timings, local and free.

A and B were timed on 50 random test transcripts, in random order. A stopped at 41, when its share of the
budget ran out. C's test run already read one transcript at a time,
so its times are given for the same 50 and for all 1,403. Model loading isn't included.

Usage: uv run python scripts/latency_report.py    Writes results/test/latency.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from c_val import C_FILE

FOLDER = Path("data/predictions")
TIMED = Path("data/modal_inputs/lat50.jsonl")


def rows(path: Path) -> pd.DataFrame:
    return pd.DataFrame(map(json.loads, path.open()))


def main() -> None:
    c = rows(FOLDER / "test_c" / C_FILE)
    timed = {m: FOLDER / "lat50" / f"{m}.latency.jsonl" for m in ("A", "B")}
    data = {m: rows(p) for m, p in timed.items() if p.exists()}
    picked = [json.loads(x)["uid"] for x in TIMED.open()]
    data["C"] = c[c.uid.isin(picked)]
    data["C, all test runs"] = c
    table = pd.DataFrame(
        {
            "transcripts": len(d),
            "p50_s": d.seconds.median(),
            "p95_s": d.seconds.quantile(0.95),
            "max_s": d.seconds.max(),
            "median_input_tokens": d.input_tokens.median(),
        }
        for d in data.values()
    )
    table.insert(0, "monitor", list(data))
    table.round(2).to_csv("results/test/latency.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
