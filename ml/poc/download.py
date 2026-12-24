"""Download the pretrained weights and the two public datasets (not stored in Git).

Usage: python -m ml.poc.download --data data
"""
import argparse
import subprocess
import urllib.request
from pathlib import Path

from .model import BACKBONES, weights_path


def git(*args, cwd=None):
    subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--per-class", type=int, default=150)
    a = ap.parse_args()
    root = Path(a.data)
    (root / "weights").mkdir(parents=True, exist_ok=True)
    for name, (_, url) in BACKBONES.items():
        dst = weights_path(name, root / "weights")
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
    if not (root / "plantdoc").exists():
        git("clone", "--depth", "1", "https://github.com/pratikkayal/PlantDoc-Dataset.git",
            str(root / "plantdoc"))
    pv = root / "pv"
    if not pv.exists():
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
            "https://github.com/spMohanty/PlantVillage-Dataset.git", str(pv))
    files = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", "HEAD", "raw/color"],
                           cwd=pv, check=True, capture_output=True).stdout.decode().split("\0")
    by_class = {}
    for f in sorted(filter(None, files)):
        by_class.setdefault(f.split("/")[2], []).append(f)
    import random
    rng = random.Random(42)
    chosen = ["leaf-map.json"]
    for cls in sorted(by_class):
        chosen += rng.sample(by_class[cls], min(a.per_class, len(by_class[cls])))
    spec = pv / ".git" / "poc-paths"
    spec.write_bytes("\0".join(f":(literal){p}" for p in chosen).encode())
    git("checkout", "HEAD", "--pathspec-from-file=.git/poc-paths", "--pathspec-file-nul", cwd=pv)


if __name__ == "__main__":
    main()
