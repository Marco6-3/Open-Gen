"""Offline evidence check. Run from the root with Python 3.10+."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path("exp008")
base = root / "evidence/l4_results"
for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    sha, name = line.split(maxsplit=1)
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != sha:
        raise ValueError(name)

def read(name):
    return json.loads((base / name).read_bytes())

draw = read("exp008a_draw2d_48.json")
sim = read("exp008_mujoco3d_summary.json")
proof = read("real_ckpt_drive_restore_proof_v2.json")
assert read("l4_lifecycle.json")["released_verified"]
assert proof["restore_verified"] and (proof["restored_step"], proof["resumed_step"]) == (350,351)
assert proof["ckpt_sha256"] in (root / "PRIVATE_SHA256SUMS.txt").read_text()
assert draw["measured_train_steps_total"] == 14400
assert sim["measured_train_steps_total"] == 21000
assert sim["measured_closed_loop_episodes_total"] == 10920
with (base / "exp008_mujoco3d_trials.csv").open(newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["split"] == "confirm_601_605_sealed"]
conditions = sorted({r["condition"] for r in rows})
assert len(conditions) == 4
for cond in conditions:
    scores = {}
    for model in ("PI","A","B","C","D","D2","E"):
        group = [r for r in rows if r["condition"] == cond and r["policy"] == model]
        assert len(group) == 5 and {int(r["seed"]) for r in group} == set(range(601,606))
        scores[model] = mean(float(r["force_rmse_n"]) for r in group)
    print(cond, {k:round(v,4) for k,v in scores.items()})
    assert scores["PI"] < scores["C"] < min(scores[k] for k in ("A","B","D","D2","E"))
print("PASS: manifest, L4 reports, 350->351 restore record and 4 x 7 x 5 confirmation aggregates")
