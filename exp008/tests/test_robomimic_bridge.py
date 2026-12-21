"""Unit tests for robomimic Lift-PH low_dim bridge and strict anti-fabrication guards."""

from __future__ import annotations

import pytest

from exp008.robomimic_bridge import (
    DEFAULT_ROBOMIMIC_PATH,
    guard_no_mix_with_native_timing_pool,
    load_robomimic_lift_ph,
)


def test_robomimic_refuses_synthetic_force() -> None:
    with pytest.raises(ValueError, match="synthesizing high-frequency force"):
        load_robomimic_lift_ph(DEFAULT_ROBOMIMIC_PATH, max_demos_train=2, max_demos_valid=1, synthesize_force=True)


def test_robomimic_masks_missing_fields_and_blocks_mixing() -> None:
    tr, va, meta = load_robomimic_lift_ph(DEFAULT_ROBOMIMIC_PATH, max_demos_train=3, max_demos_valid=2)
    assert len(tr) == 3 and len(va) == 2
    assert meta["force_valid"] is False
    assert meta["native_clock_present"] is False
    assert "force_100hz" in meta["missing_fields"]
    assert "t_sample_ns" in meta["missing_fields"]
    # Channel 31 (force_valid) MUST be strictly 0.0 everywhere
    for rec in tr + va:
        assert rec.force_valid is False
        assert rec.native_clock_present is False
        assert (rec.obs_32[:, 31] == 0.0).all()
    # Refuses mixing into S1/S2 native timing pools
    with pytest.raises(ValueError, match="Refusing to mix"):
        guard_no_mix_with_native_timing_pool(tr)
