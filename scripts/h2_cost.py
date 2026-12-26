"""Projected cost of the H2 session from measured speeds. Local and free.

Usage: uv run python scripts/h2_cost.py      Writes results/cost_estimates/h2_session.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from modal_score import USD_PER_HOUR
from test_report import C_FILE, input_tokens, throughput

from distilled_monitors.eval.cost import GIB, storage_usd

INPUTS = Path("data/modal_inputs")
BILLED = 23.52  # modal billing report, 2026-12-26, before the session
CAP = 29.50
WEIGHTS_GIB = 39e9 / GIB
# One prompt at a time. Reading: the pilot's speeds. Writing: ASSUMED from memory bandwidth.
ALONE = {"A": (2544, 22, 350), "B": (15011, 80, 228)}  # read tok/s, write tok/s, answer tokens
LOAD_S = {"A": 320, "B": 140, "C": 60}  # slowest load seen, or more


def prompt_tokens(name: str) -> int:
    return sum(json.loads(x)["prompt_tokens"] for x in (INPUTS / f"{name}.jsonl").open())


def main() -> None:
    own = input_tokens("test_v1", "A").sum() / prompt_tokens("test_v1")  # A's own tokenizer
    a_s = prompt_tokens("h2_v1") * own * throughput("test_v1", "A")
    c_own = input_tokens("test_c", C_FILE[:-6]).sum() / prompt_tokens("test_c")
    c_s = prompt_tokens("h2_c") * c_own * throughput("test_c", C_FILE[:-6])
    timed = prompt_tokens("lat50")

    def alone(m: str) -> float:
        read, write, answer = ALONE[m]
        return timed / read + 50 * answer / write

    usd = USD_PER_HOUR / 3600
    rows = [
        ("download weights, A and B", 0.03),
        ("H2, A: load and 758 transcripts", (LOAD_S["A"] + a_s) * usd),
        ("H2, C: load and 758 transcripts", (LOAD_S["C"] + c_s) * usd),
        ("response times, A: 50 transcripts", alone("A") * usd),
        ("response times, B: load and 50 transcripts", (LOAD_S["B"] + alone("B")) * usd),
    ]
    session = sum(x for _, x in rows)
    storage = storage_usd(WEIGHTS_GIB * GIB, 0.7 + 4) + storage_usd(WEIGHTS_GIB * GIB, 0.3 + 4)
    rows += [
        ("session, GPU and downloads", session),
        ("billed before the session", BILLED),
        ("storage at list price, both Volumes, with 4 extra days each", storage),
        ("month in total, worst case for storage", session + BILLED + storage),
        ("most the session may cost and stay under the monthly cap", CAP - BILLED - storage),
    ]
    t = pd.DataFrame(rows, columns=["item", "usd"]).round(2)
    t.to_csv("results/cost_estimates/h2_session.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
