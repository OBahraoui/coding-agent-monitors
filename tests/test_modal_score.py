"""Static checks on the Modal job, with no network and nothing run."""

import importlib.util
from pathlib import Path

import pytest

from distilled_monitors.eval.cost import container_usd_per_hour

PATH = Path(__file__).parents[1] / "scripts" / "modal_score.py"
spec = importlib.util.spec_from_file_location("modal_score", PATH)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


def test_price_used_by_the_spending_stop_matches_the_cost_module() -> None:
    assert pytest.approx(container_usd_per_hour(), abs=1e-3) == job.USD_PER_HOUR


def test_timeout_covers_the_longest_planned_run_and_is_bounded() -> None:
    assert 3 * 3600 <= job.TIMEOUT <= 4 * 3600
