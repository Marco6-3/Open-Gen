"""Unit tests for Exp016 contracts, checkpoint binding, splits, invariance, and 2x2 models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from exp015.contracts import SENSOR_DIM, count_parameters, forward_exp015_model
from exp016 import (
    MODEL_NAMES_2X2,
    MODEL_NAMES_STEP2,
    NONTRUNC_DUP4X_PAD_LEN,
    STANDARD_PAD_LEN,
)
from exp016.checkpoints_and_splits import (
    CheckpointBindingError,
    collate_exp016_fixed_width,
    load_verified_phase2_checkpoint,
    verify_all_exp016_splits_disjoint,
)
from exp016.models import SharedSnapshotAndGeometryExtractor, build_exp016_model


def _make_batch(bsz: int = 4, n_tok: int = 24, t_shift: float = 0.0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1234)
    times = torch.linspace(0.0, 0.56, n_tok, dtype=torch.float32).unsqueeze(0).expand(bsz, -1).clone() + t_shift
    arr = times + 0.015
    vals = torch.randn((bsz, n_tok, SENSOR_DIM), generator=g, dtype=torch.float32) * 0.25
    src = (torch.arange(n_tok) % 3).unsqueeze(0).expand(bsz, -1).clone()
    w = torch.full((bsz, n_tok), 0.02, dtype=torch.float32)
    mask = torch.ones((bsz, n_tok), dtype=torch.bool)
    qt = torch.full((bsz, 1), 0.60 + t_shift, dtype=torch.float32)
    return {
        "times": times,
        "arrival_times": arr,
        "vals": vals,
        "source_ids": src,
        "weights": w,
        "valid_mask": mask,
        "q_times": qt,
    }


def test_disjoint_splits_all_8() -> None:
    res = verify_all_exp016_splits_disjoint(n_episodes=256)
    assert res["disjoint"] is True
    assert res["total_unique_seeds"] == 3 * 8 * 256


def test_checkpoint_binding_rejects_missing_and_mismatch(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    rec = {
        "phase": "phase2_confirm",
        "status": "completed",
        "task": "push",
        "arch": "OCG-BilinearJ-CT",
        "seed": 303,
        "checkpoint_sha256": "deadbeef",
        "config_hash": "cfg1",
    }
    ledger.write_text(json.dumps(rec) + "\n", encoding="utf-8")

    # Missing file must fail immediately
    with pytest.raises(CheckpointBindingError):
        load_verified_phase2_checkpoint("push", "OCG-BilinearJ-CT", 303, tmp_path, ledger, torch.device("cpu"))

    # Wrong task lookup must fail immediately
    with pytest.raises(CheckpointBindingError):
        load_verified_phase2_checkpoint("reach", "OCG-BilinearJ-CT", 303, tmp_path, ledger, torch.device("cpu"))

    # Corrupted hash file must fail immediately
    p = tmp_path / "phase2_confirm__push__OCG-BilinearJ-CT__2M__s303" / "ckpt_best.pt"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"corrupt")
    with pytest.raises(CheckpointBindingError):
        load_verified_phase2_checkpoint("push", "OCG-BilinearJ-CT", 303, tmp_path, ledger, torch.device("cpu"))


def test_param_budgets_2m_and_8m() -> None:
    for name in MODEL_NAMES_2X2:
        p2 = count_parameters(build_exp016_model(name, d_out=29, scale="2M"))
        assert 1_900_000 <= p2 <= 2_100_000, f"{name} 2M params out of range: {p2}"
        p8 = count_parameters(build_exp016_model(name, d_out=29, scale="8M"))
        assert 7_600_000 <= p8 <= 8_400_000, f"{name} 8M params out of range: {p8}"
    pr = count_parameters(build_exp016_model("R_Latest_Geo_MLP", d_out=29, scale="2M"))
    assert 100_000 <= pr <= 600_000


def test_shared_extractor_byte_identical_across_B_D_R() -> None:
    b = _make_batch(bsz=3, n_tok=18)
    ext = SharedSnapshotAndGeometryExtractor(use_explicit_geometry=True)
    ref = ext(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"], b["arrival_times"])
    for name in ("B_Sync_Geo", "D_Async_Geo", "R_Latest_Geo_MLP"):
        m = build_exp016_model(name, d_out=29, scale="2M")
        got = m.extractor(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"], b["arrival_times"])
        assert torch.equal(ref.raw_snapshot, got.raw_snapshot)
        assert torch.equal(ref.age_feats, got.age_feats)
        assert torch.equal(ref.geo_feats, got.geo_feats)
        assert torch.equal(ref.has_mod, got.has_mod)


@pytest.mark.parametrize("name", MODEL_NAMES_STEP2)
def test_zero_future_leakage_and_clock_shift_and_simultaneous_perm(name: str) -> None:
    torch.manual_seed(7)
    m = build_exp016_model(name, d_out=29, scale="2M").eval()
    b0 = _make_batch(bsz=2, n_tok=15)
    with torch.no_grad():
        p0, _, _ = forward_exp015_model(m, b0)

    # Future unarrived spike (+1e6) must have zero effect
    bf = {k: v.clone() for k, v in b0.items()}
    fut_t = torch.full((2, 3), 0.55, dtype=torch.float32)
    fut_a = torch.full((2, 3), 0.65, dtype=torch.float32)  # arrives AFTER t_now=0.60
    fut_v = torch.full((2, 3, SENSOR_DIM), 1e6, dtype=torch.float32)
    bf["times"] = torch.cat([bf["times"], fut_t], dim=1)
    bf["arrival_times"] = torch.cat([bf["arrival_times"], fut_a], dim=1)
    bf["vals"] = torch.cat([bf["vals"], fut_v], dim=1)
    bf["source_ids"] = torch.cat([bf["source_ids"], torch.tensor([[0, 1, 2]]).expand(2, -1)], dim=1)
    bf["weights"] = torch.cat([bf["weights"], torch.full((2, 3), 0.02)], dim=1)
    bf["valid_mask"] = torch.cat([bf["valid_mask"], torch.ones((2, 3), dtype=torch.bool)], dim=1)
    with torch.no_grad():
        pf, _, _ = forward_exp015_model(m, bf)
    assert torch.max(torch.abs(p0 - pf)).item() < 1e-5, f"Future leakage detected in {name}"

    # Simultaneous timestamp permutation invariance
    bs = _make_batch(bsz=2, n_tok=9)
    bs["times"] = torch.full((2, 9), 0.40, dtype=torch.float32)
    bs["arrival_times"] = torch.full((2, 9), 0.42, dtype=torch.float32)
    perm = torch.tensor([8, 3, 0, 5, 2, 7, 1, 6, 4])
    bsp = {k: (v[:, perm] if v.shape[1] == 9 else v) for k, v in bs.items()}
    with torch.no_grad():
        ps1, _, _ = forward_exp015_model(m, bs)
        ps2, _, _ = forward_exp015_model(m, bsp)
    assert torch.max(torch.abs(ps1 - ps2)).item() < 1e-4, f"Simultaneous perm drift in {name}"

    # Global clock-shift invariance (+1000s): exact in float64, bounded by float32 ULP (~6e-5) in float32
    b1k_64 = {
        k: (v.to(torch.float64) + 1000.0 if k in ("times", "arrival_times", "q_times") else v)
        for k, v in b0.items()
    }
    with torch.no_grad():
        p1k_64, _, _ = forward_exp015_model(m, b1k_64)
    assert torch.max(torch.abs(p0 - p1k_64)).item() < 1e-5, f"Float64 clock shift drift in {name}"
    b1k = {k: (v + 1000.0 if k in ("times", "arrival_times", "q_times") else v) for k, v in b0.items()}
    with torch.no_grad():
        p1k, _, _ = forward_exp015_model(m, b1k)
    assert torch.max(torch.abs(p0 - p1k)).item() < 5e-4, f"Float32 clock shift drift in {name}"


def test_fixed_width_collation_and_batch_invariance() -> None:
    items = []
    for n in (12, 30, 8):
        items.append(
            {
                "times": torch.linspace(0.0, 0.5, n).numpy(),
                "arrival_times": (torch.linspace(0.0, 0.5, n) + 0.01).numpy(),
                "vals": torch.randn((n, SENSOR_DIM)).numpy(),
                "source_ids": (torch.arange(n) % 3).numpy(),
                "weights": torch.full((n,), 0.02).numpy(),
                "q_times": torch.tensor([0.60], dtype=torch.float64).numpy(),
                "q_targets": torch.zeros((1, 29)).numpy(),
            }
        )
    b_full = collate_exp016_fixed_width(items, fixed_max_len=STANDARD_PAD_LEN)
    assert b_full["times"].shape == (3, STANDARD_PAD_LEN)
    b_nt = collate_exp016_fixed_width(items, fixed_max_len=NONTRUNC_DUP4X_PAD_LEN)
    assert b_nt["times"].shape == (3, NONTRUNC_DUP4X_PAD_LEN)

    m = build_exp016_model("D_Async_Geo", d_out=29, scale="2M").eval()
    b_single = collate_exp016_fixed_width([items[0]], fixed_max_len=STANDARD_PAD_LEN)
    with torch.no_grad():
        pf, _, _ = forward_exp015_model(m, b_full)
        ps, _, _ = forward_exp015_model(m, b_single)
    assert torch.max(torch.abs(pf[0:1] - ps)).item() < 1e-5
