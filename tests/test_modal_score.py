"""Static checks on the Modal jobs, with no network and nothing run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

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


def test_timing_sends_one_prompt_at_a_time_saves_and_stops_when_money_runs_out() -> None:
    sent, saved = [], []

    def answer(p: dict):
        sent.append(p["uid"])
        output = SimpleNamespace(token_ids=[1, 2, 3])
        return [SimpleNamespace(prompt_token_ids=[1] * 7, outputs=[output])], 1.5

    prompts = [{"uid": str(i)} for i in range(30)]
    rows = load("modal_score").time_one_by_one(
        prompts, answer, lambda: len(sent) < 25, lambda rows: saved.append(len(rows))
    )
    assert sent == [str(i) for i in range(25)] and saved == [10, 20, 25]
    assert rows[0] == {"uid": "0", "seconds": 1.5, "input_tokens": 7, "output_tokens": 3}
