"""Basic smoke tests for exp016_diag offline diagnostics."""

from __future__ import annotations

from pathlib import Path

from exp016_diag.offline_analyses import (
    analyze_step1c_grasp_s303_offsets,
    extract_step2_3_per_seed_table,
)


def test_offline_grasp_s303_and_step2_3_tables() -> None:
    npz = Path("exp016/evidence/trajectories/step1c_entitygraph_grasp_s303_400ms.npz")
    res = analyze_step1c_grasp_s303_offsets(npz)
    assert res["n_episodes"] == 48
    assert res["steady_offset_unclassified_breakdown"]["count"] == 35
    assert res["passed_reference"]["count"] == 12

    s23 = extract_step2_3_per_seed_table(Path("exp016/evidence"))
    assert len(s23["paired_bdr_2m"]["push"]) == 5
    assert len(s23["paired_bdr_2m"]["grasp"]) == 5
    assert len(s23["table_8m"]) == 12
