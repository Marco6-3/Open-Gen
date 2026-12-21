"""Isolated S2 MJCF builder entry point (re-exporting exp008.mjcf_assets S2 APIs)."""

from __future__ import annotations

import json
from pathlib import Path

from exp008.mjcf_assets import (
    DEFAULT_MENAGERIE_PANDA_DIR,
    DEFAULT_OUT_DIR,
    PAD_SPECS,
    PadSpec,
    build_s2_pad_mjcf,
    compute_finger_mass_and_inertia,
)

__all__ = [
    "PAD_SPECS",
    "PadSpec",
    "build_s2_pad_mjcf",
    "compute_finger_mass_and_inertia",
]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build S2 parameterized fingertip pad MJCF variants")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--panda-dir", type=Path, default=DEFAULT_MENAGERIE_PANDA_DIR)
    args = parser.parse_args()
    out = {
        k: build_s2_pad_mjcf(v, args.out_dir / f"panda_s2_{k}.xml", args.panda_dir)
        for k, v in PAD_SPECS.items()
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
