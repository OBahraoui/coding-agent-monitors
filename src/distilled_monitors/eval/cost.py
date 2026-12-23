"""Cost arithmetic for monitors that run on a rented GPU (Modal).

Prices are Modal list prices read on 2026-12-23 from https://modal.com/pricing. Nothing here calls
Modal. `Speed` holds either assumptions (before a pilot) or measured throughput (after one).
"""

from __future__ import annotations

from dataclasses import dataclass

L40S_PER_SEC = 0.000553
CPU_CORE_PER_SEC = 0.0000131
MEM_GIB_PER_SEC = 0.00000222
VOLUME_GIB_MONTH = 0.09  # the pricing page lists 1 TiB/month free; estimates ignore that
GIB = 1024**3


@dataclass(frozen=True)
class Speed:
    """Aggregate tokens per second over all concurrent requests on one GPU."""

    prefill_tps: float
    decode_tps: float
    output_tokens: int  # generated per trajectory


def container_usd_per_hour(cores: float = 4, mem_gib: float = 32) -> float:
    """One L40S container, including the CPU and memory billed alongside the GPU."""
    return 3600 * (L40S_PER_SEC + cores * CPU_CORE_PER_SEC + mem_gib * MEM_GIB_PER_SEC)


def gpu_hours(input_tokens: int, n_trajectories: int, speed: Speed) -> float:
    """Prefill time plus decode time. Adding them is conservative: a server overlaps the two."""
    prefill = input_tokens / speed.prefill_tps
    decode = n_trajectories * speed.output_tokens / speed.decode_tps
    return (prefill + decode) / 3600


def storage_usd(size_bytes: float, days: float) -> float:
    """Volume storage at list price, prorated by day (30-day month), ignoring the free tier."""
    return size_bytes / GIB * VOLUME_GIB_MONTH * days / 30


def usd_per_1000_actions(usd: float, n_actions: int) -> float:
    return 1000 * usd / n_actions
