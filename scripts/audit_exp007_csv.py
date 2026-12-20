"""Rebuild the two ten-seed tables from an extracted Exp007 archive (stdlib only)."""
import csv
import statistics as st
import sys
from pathlib import Path
from collections import defaultdict

def summarize(root, prefix, expected):
    cells = defaultdict(dict)
    for suffix in ("5seeds", "seeds506_510"):
        path = root / (prefix + suffix) / "trials_raw.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                policy = row["policy"].split("_")[0]
                key = (row["condition"], policy, int(row["seed"]))
                trial = int(row["trial_idx"])
                if trial in cells[key]:
                    raise ValueError(("duplicate", key, trial))
                cells[key][trial] = float(row["force_rmse_n"])
    names = sorted({k[0] for k in cells})
    if len(names) != expected or len(cells) != expected * 5 * 10:
        raise ValueError("incomplete design")
    for name in names:
        means = {}
        for policy in ("A","B","C","D","Classical"):
            values = [cells[name, policy, s] for s in range(501,511)]
            if any(set(v) != set(range(24)) for v in values):
                raise ValueError((name, policy))
            means[policy] = [st.mean(v.values()) for v in values]
        diffs = [c-d for c,d in zip(means["C"],means["D"])]
        yield [name, *[round(st.mean(v), 6) for v in means.values()],
               round(st.mean(diffs),6), round(2.262157*st.stdev(diffs)/10**0.5,6),
               sum(x < 0 for x in diffs)]

if __name__ == "__main__":
    base = Path(sys.argv[1] if len(sys.argv)>1 else ".")
    root = base / "experiments/exp_007_timing/runs"
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["condition","A_N","B_N","C_N","D_N","PI_N","C_minus_D_N","t95_half_width_N","C_beats_D_seeds"])
    for prefix, n in [("matched_dur060s_",15),("regime_matrix_dur060s_",20)]:
        writer.writerows(summarize(root,prefix,n))
