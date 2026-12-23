"""Static checks on the Modal jobs, with no network and nothing run."""

import importlib.util
from pathlib import Path

import pytest

from distilled_monitors.eval.cost import container_usd_per_hour


def load(name: str):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["modal_score", "modal_train"])
def job(request):
    return load(request.param)


def test_price_used_by_the_spending_stop_matches_the_cost_module(job) -> None:
    assert pytest.approx(container_usd_per_hour(), abs=1e-3) == job.USD_PER_HOUR


def test_timeout_covers_the_longest_planned_run_and_is_bounded(job) -> None:
    longest_hours, limit_hours = {"modal_score": (2.7, 4), "modal_train": (3.6, 5)}[job.__name__]
    assert 1.1 * longest_hours * 3600 <= job.TIMEOUT <= limit_hours * 3600
