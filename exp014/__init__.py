"""Exp014: Diagnosing Asynchronous Representation and Control Bottlenecks."""

from __future__ import annotations

EXP014_VERSION = "0.14.0"
DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303)
CONFIRM_SEEDS: tuple[int, ...] = (101, 202, 303, 404, 505)
FULL_STATE_DIM = 25
LEGACY_STATE_DIM = 12

__all__ = [
    "CONFIRM_SEEDS",
    "DEFAULT_SEEDS",
    "EXP014_VERSION",
    "FULL_STATE_DIM",
    "LEGACY_STATE_DIM",
]
