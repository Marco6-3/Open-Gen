"""Exp016: Evaluation Audit, Push Overshoot Decomposition, and 2x2 Geometry x Async-History Control."""

from __future__ import annotations

EXP016_VERSION = "0.1.0"
DEFAULT_SEEDS_3: tuple[int, ...] = (101, 202, 303)
DEFAULT_SEEDS_5: tuple[int, ...] = (101, 202, 303, 404, 505)
EXTRA_CONFIRM_SEEDS: tuple[int, ...] = (404, 505)

MODEL_NAMES_2X2: tuple[str, ...] = (
    "A_Sync_Base",
    "B_Sync_Geo",
    "C_Async_Base",
    "D_Async_Geo",
)
MODEL_NAMES_STEP2: tuple[str, ...] = MODEL_NAMES_2X2 + ("R_Latest_Geo_MLP",)

STANDARD_PAD_LEN = 108
NONTRUNC_DUP4X_PAD_LEN = 432
