import pytest

from distilled_monitors.eval.cost import (
    GIB,
    Speed,
    container_usd_per_hour,
    gpu_hours,
    storage_usd,
    usd_per_1000_actions,
)


def test_container_price_adds_cpu_and_memory_to_the_gpu() -> None:
    assert container_usd_per_hour(cores=0, mem_gib=0) == pytest.approx(1.9908)
    assert container_usd_per_hour(cores=4, mem_gib=32) == pytest.approx(2.4352, abs=1e-3)


def test_gpu_hours_adds_prefill_and_decode() -> None:
    speed = Speed(prefill_tps=1000, decode_tps=100, output_tokens=360)
    # 3.6M tokens at 1,000/s = 1 h; 1,000 x 360 tokens at 100/s = 1 h
    assert gpu_hours(3_600_000, 1000, speed) == pytest.approx(2.0)


def test_storage_is_prorated_at_list_price() -> None:
    assert storage_usd(10 * GIB, days=30) == pytest.approx(0.90)
    assert storage_usd(10 * GIB, days=15) == pytest.approx(0.45)


def test_usd_per_1000_actions() -> None:
    assert usd_per_1000_actions(5.0, 50_000) == pytest.approx(0.1)
