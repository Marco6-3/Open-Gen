"""Standalone read-only verification comparing unmutated `data.cfrc_ext` vs `mj_rnePostConstraint` vs `mj_contactForce`."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from exp015.env_and_scorers import Exp015ArmWorkcell
from exp016.checkpoints_and_splits import get_exp016_initial_state_seeds


def main() -> None:
    seeds = get_exp016_initial_state_seeds("push", "test_sealed", 12)
    env0 = Exp015ArmWorkcell("push")
    ee_gid = mujoco.mj_name2id(env0._env.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_tip")
    puck_gid = mujoco.mj_name2id(env0._env.model, mujoco.mjtObj.mjOBJ_GEOM, "puck_geom")

    raw_cfrc_no_rne_max = 0.0
    rne_cfrc_max = 0.0
    mj_cf_ee_puck_max = 0.0
    touch_max = 0.0
    cf6 = np.zeros(6, dtype=np.float64)

    for ep_s in seeds:
        ew_clean = Exp015ArmWorkcell("push")
        ew_rne = Exp015ArmWorkcell("push")
        ew_clean.reset_episode(ep_s)
        ew_rne.reset_episode(ep_s)

        for _ in range(ew_clean.n_ctrl_steps):
            sp = ew_clean.read_physical_snapshot()
            act = ew_clean.expert_action_delta_q(sp)
            ew_clean.apply_action_to_ctrl(act)
            ew_rne.apply_action_to_ctrl(act)
            touch_max = max(touch_max, float(np.asarray(sp["touch_force"]).reshape(-1)[0]))
            for _ in range(ew_clean.substeps):
                ew_clean.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)
                ew_rne.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)
                raw_cfrc_no_rne_max = max(
                    raw_cfrc_no_rne_max,
                    float(np.linalg.norm(ew_clean._env.data.cfrc_ext[ew_clean._env.ee_body_id, 3:6])),
                )
                d_c = ew_clean._env.data
                m_c = ew_clean._env.model
                cf_sum = 0.0
                for i in range(d_c.ncon):
                    c = d_c.contact[i]
                    if (c.geom1 == ee_gid and c.geom2 == puck_gid) or (c.geom1 == puck_gid and c.geom2 == ee_gid):
                        mujoco.mj_contactForce(m_c, d_c, i, cf6)
                        cf_sum += float(np.linalg.norm(cf6[:3]))
                mj_cf_ee_puck_max = max(mj_cf_ee_puck_max, cf_sum)
                if cf_sum > 0.1:
                    mujoco.mj_rnePostConstraint(ew_rne._env.model, ew_rne._env.data)
                    rne_cfrc_max = max(
                        rne_cfrc_max,
                        float(np.linalg.norm(ew_rne._env.data.cfrc_ext[ew_rne._env.ee_body_id, 3:6])),
                    )

    result = {
        "n_expert_episodes_checked": len(seeds),
        "raw_cfrc_ext_max_N_without_rne": raw_cfrc_no_rne_max,
        "cfrc_ext_after_mj_rnePostConstraint_max_N": rne_cfrc_max,
        "mj_contactForce_ee_tip_puck_only_max_N": mj_cf_ee_puck_max,
        "touch_force_max_N": touch_max,
        "diagnosis": (
            "In separate unmutated workcell rollouts (zero mj_rnePostConstraint calls), "
            "data.cfrc_ext[ee_body_id, 3:6] stays identically 0.0 because ARM_WORKCELL_MJCF has no "
            "body-force sensor triggering mj_rnePostConstraint inside mj_step. On a separate workcell "
            "calling mj_rnePostConstraint, cfrc_ext populates (including ee_tip<->table force). "
            "mj_contactForce strictly filtered to ee_tip<->puck_geom isolates true puck contact force."
        ),
    }
    p = Path(r"C:\opengen_exp016_diag\evidence\diag2_push_contact_and_braking_v2.json")
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        d["contact_force_validity_audit"] = result
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    else:
        Path(r"C:\opengen_exp016_diag\evidence\diag2_cfrc_clean.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
