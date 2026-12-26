"""Exp015: Open-Ended Architecture Search for Native Asynchronous Multimodal Robot Learning."""

from __future__ import annotations

EXP015_VERSION = "0.1.0"
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
A100_CU_PER_HOUR_ESTIMATE = 13.08

__all__ = [
    "A100_CU_PER_HOUR_ESTIMATE",
    "DEFAULT_SEEDS",
    "EXP015_VERSION",
]
