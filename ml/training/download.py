import argparse
import random
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

from ml.poc.download import git
from ml.poc.model import BACKBONES, weights_path

IMAGENETTE = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
SEED = 42
CHUNK = 2000


def fetch(url: str, dst: Path):
    if not dst.exists():
        part = dst.with_suffix(dst.suffix + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(dst)


def plantvillage(pv: Path, per_class: int):
    if not pv.exists():
        git("clone", "--depth", "1", "--filter=blob:none", "--no-checkout",
            "https://github.com/spMohanty/PlantVillage-Dataset.git", str(pv))
    listing = subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD", "leaf-map.json",
                              "raw/color", "raw/segmented"],
                             cwd=pv, check=True, capture_output=True).stdout.decode().split("\0")
    ids = {}
    for line in filter(None, listing):
        info, path = line.split("\t", 1)
        ids[path] = info.split()[2]
    by_class, segmented = {}, set()
    for f in sorted(p for p in ids if p.startswith("raw/")):
        _, kind, cls, _ = f.split("/")
        if kind == "color":
            by_class.setdefault(cls, []).append(f)
        else:
            segmented.add(f)
    rng = random.Random(SEED)
    chosen = ["leaf-map.json"]
    for cls in sorted(by_class):
        for f in rng.sample(by_class[cls], min(per_class, len(by_class[cls]))):
            chosen.append(f)
            mask = f.replace("raw/color", "raw/segmented").rsplit(".", 1)[0] + "_final_masked.jpg"
            if mask in segmented:
                chosen.append(mask)
    subprocess.run(["git", "read-tree", "HEAD"], cwd=pv, check=True)
    subprocess.run(["git", "update-index", "-q", "--refresh"], cwd=pv, capture_output=True)
    changed = subprocess.run(["git", "diff-files", "--name-only", "--diff-filter=M", "-z"],
                             cwd=pv, check=True, capture_output=True).stdout.decode().split("\0")
    for f in filter(None, changed):
        print("broken file, downloading again:", f)
        (pv / f).unlink()
    todo = [f for f in chosen if not (pv / f).exists()]
    for i in range(0, len(todo), CHUNK):
        part = todo[i:i + CHUNK]
        objects = "\n".join(sorted({ids[f] for f in part})).encode()
        for attempt in range(5):
            done = subprocess.run(
                ["git", "-c", "fetch.negotiationAlgorithm=noop", "fetch", "--quiet", "origin",
                 "--no-tags", "--no-write-fetch-head", "--filter=blob:none", "--stdin"],
                cwd=pv, input=objects)
            if done.returncode == 0:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit("the download failed five times; start the command again to continue")
        subprocess.run(["git", "checkout-index", "-f", "-z", "--stdin"], cwd=pv, check=True,
                       input="\0".join(part).encode())
        print(f"PlantVillage {i + len(part)}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Download everything the training needs (nothing of it is stored in Git, NFR-16).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--per-class", type=int, default=400)
    a = ap.parse_args()
    root = Path(a.data)
    (root / "weights").mkdir(parents=True, exist_ok=True)
    for name, (_, url) in BACKBONES.items():
        fetch(url, weights_path(name, root / "weights"))
    fetch(IMAGENETTE, root / "imagenette.tgz")
    if not (root / "imagenette2-320").exists():
        with tarfile.open(root / "imagenette.tgz") as tar:
            tar.extractall(root, filter="data")
    if not (root / "plantdoc").exists():
        git("clone", "--depth", "1", "https://github.com/pratikkayal/PlantDoc-Dataset.git",
            str(root / "plantdoc"))
    plantvillage(root / "pv", a.per_class)
    print("done")


if __name__ == "__main__":
    main()
