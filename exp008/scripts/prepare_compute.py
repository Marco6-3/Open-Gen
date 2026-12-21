"""Offline preparation for a fresh Linux checkout. Does not request a GPU."""
import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

EXPECTED = "c5b4169fa236e1ec2b88c0a9015ae9bf7c1255abbdb50e9e60d36e7f412dae91"


def extract(archive, root):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("wrong private v2 payload")
    root.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.name.startswith("cache/") or member.isdir():
                continue
            parts = member.name.split("/")[1:]
            if not member.isfile() or any(s in ("", ".", "..") or "\\" in s or ":" in s for s in parts):
                raise ValueError(member.name)
            target = root.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dst, tf.extractfile(member) as src:
                shutil.copyfileobj(src, dst)
    for rel in ("datasets/stage2_2048/manifest.json", "mujoco_menagerie/franka_emika_panda/panda.xml"):
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    print("Verified and prepared", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    extract(args.payload, args.cache)
