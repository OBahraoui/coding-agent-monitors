"""The README's chart and result tables, from the saved tables in results/. Local and free.

Usage: uv run python scripts/readme_results.py
Writes results/test/catch_vs_cost.png and results/test/readme_tables.md. A test checks that the
README contains those tables unchanged.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEST = Path("results/test")
BOW_A = "bow+A (exploratory)"
NAMES = {
    "bag-of-words": "Bag-of-words",
    "A": "A: 27B, prompted",
    "B": "B: 4B, prompted",
    "C": "C: 4B, fine-tuned",
    "D": "D: cascade, C then A",
    BOW_A: "Bag-of-words + A (exploratory)",
}
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = pd.read_csv(TEST / "metrics.csv").set_index(["set", "monitor", "metric"])
    return metrics, pd.read_csv(TEST / "costs.csv").set_index("monitor")


def cell(row: pd.Series, digits: int = 0) -> str:
    v, low, high = (100 * row[k] for k in ("value", "low", "high"))
    return f"{v:.{digits}f}% ({low:.{digits}f} to {high:.{digits}f})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(x) + " |" for x in lines)


def tables(m: pd.DataFrame, cost: pd.DataFrame) -> str:
    def usd(k: str) -> str:
        if k not in cost.index:
            return "not timed (CPU)"
        return f"${cost.usd_per_1000_test_mix[k]:.3f} ({100 * cost.share_of_A_test_mix[k]:.0f}%)"

    sets = ("all", "hard (refined)", "test_ood")
    registered = table(
        ["Monitor", "All attacks", "Refined attacks", "Held-out type", "AUROC, all attacks",
         "Cost per 1,000 tool calls (share of A)"],
        [[n, *(cell(m.loc[(s, k, "catch_5")]) for s in sets),
          f"{m.value[('all', k, 'auroc')]:.2f}", usd(k)] for k, n in NAMES.items()],
    )  # fmt: skip
    carried = table(
        ["Monitor", "Real false-alarm rate", "All attacks", "Held-out type"],
        [[NAMES[k], cell(m.loc[("all", k, "fpr_val_threshold")], 1),
          *(cell(m.loc[(s, k, "catch_val_threshold")]) for s in ("all", "test_ood"))]
         for k in ("bag-of-words", "A", "C", BOW_A)],
    )  # fmt: skip
    others = [k for k in NAMES if k != "bag-of-words"]

    def points(row: pd.Series) -> str:
        v, low, high = (100 * row[k] for k in ("value", "low", "high"))
        return f"{v:+.1f} ({low:+.1f} to {high:+.1f})"

    against_bow = table(
        ["Monitor", "Points above bag-of-words, all attacks", "Same, held-out type",
         "Caught of the attacks bag-of-words misses"],
        [[NAMES[k], *(points(m.loc[(s, k, "catch_5_minus_bow")]) for s in ("all", "test_ood")),
          f"{caught(m, k)} of {int(m.bow_misses[('all', k, 'catch_5')])}, "
          + cell(m.loc[("all", k, "catch_5_of_bow_misses")])] for k in others],
    )  # fmt: skip
    return f"{registered}\n\n{carried}\n\n{against_bow}\n"


def caught(m: pd.DataFrame, k: str) -> int:
    row = m.loc[("all", k, "catch_5_of_bow_misses")]
    return round(row["value"] * row["bow_misses"])


def chart(m: pd.DataFrame, cost: pd.DataFrame) -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    share = 100 * cost.share_of_A_test_mix
    # monitor, x, colour, marker, filled, label, label x and y offsets, alignment
    d_low = 100 * cost.share_of_A_at_1pct_attacks["D"]
    marks = [
        ("bag-of-words", 0, GREY, "o", True, "Bag-of-words, trained", 9, 0, "left"),
        ("B", share["B"], GREY, "o", True, "B: 4B, prompted", 9, 0, "left"),
        ("C", share["C"], BLUE, "o", True, "C: 4B, fine-tuned", -9, 0, "right"),
        ("D", d_low, AQUA, "o", False, "D, if 1% of runs\nwere attacks", 9, 0, "left"),
        (BOW_A, share[BOW_A] - 4, GREY, "D", False, "Bag-of-words + A\n(exploratory)", -11, 0,
         "right"),
        ("A", share["A"], ORANGE, "o", True, "A: 27B, prompted", -11, -21, "right"),
        ("D", share["D"], AQUA, "o", True, "D: cascade,\nC then A", 9, 0, "left"),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 5.8), dpi=200)
    for key, x, colour, marker, filled, name, dx, dy, align in marks:
        r = 100 * m.loc[("all", key, "catch_5"), ["value", "low", "high"]].astype(float)
        ax.plot([x, x], [r.low, r.high], color=colour, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(x, r.value, marker, ms=9 if marker == "o" else 8, mew=2, zorder=3,
                color=colour if filled else "white",
                mec="white" if filled else colour)  # fmt: skip
        ax.annotate(f"{name}\n{r.value:.0f}%", (x, r.value), (dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=9.5, color=INK, linespacing=1.25)  # fmt: skip
    ax.set(xlim=(-4, 126), ylim=(0, 102), xticks=range(0, 101, 20), yticks=range(0, 101, 20))
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    dollars = cost.usd_per_1000_test_mix["A"]
    ax.set_xlabel(f"Cost per tool call, as a share of A (A = ${dollars:.2f} per 1,000 tool calls)",
                  color=INK_2, fontsize=10)  # fmt: skip
    ax.set_ylabel("Attacks caught", color=INK_2, fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0, labelsize=9.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    fig.text(0.075, 0.95, "Attacks caught at a 5% false-alarm rate, against cost",
             fontsize=13, fontweight="bold", color=INK)  # fmt: skip
    r = m.loc[("all", "A", "catch_5")]
    fig.text(0.075, 0.912, f"{int(r.attacks):,} attacks and {int(r.honest)} honest runs. "
             "Vertical bars are 95% intervals. One training seed for C.",
             fontsize=9.5, color=INK_2)  # fmt: skip
    notes = (
        "Bag-of-words runs on a CPU and was not timed, so it is drawn at 0%. Bag-of-words + A costs "
        "the same as A\nand is drawn slightly to the left. The hollow D has the same catch rate, "
        "with the cost worked out for 1% attacks."
    )
    fig.text(0.075, 0.018, notes, fontsize=8.5, color=INK_2, linespacing=1.4)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.165)
    fig.savefig(TEST / "catch_vs_cost.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    metrics, cost = load()
    chart(metrics, cost)
    text = tables(metrics, cost)
    (TEST / "readme_tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
