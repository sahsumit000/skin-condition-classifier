"""Split images into data/{train,val,test}/<class>/ (70/15/15).

Folder per class:  python prepare_data.py --source raw
HAM10000:          python prepare_data.py --metadata HAM10000_metadata.csv --source ham_images
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

p = argparse.ArgumentParser()
p.add_argument("--source", required=True, type=Path)
p.add_argument("--metadata", type=Path)
p.add_argument("--out", default=Path("data"), type=Path)
args = p.parse_args()

if args.out.exists():
    raise SystemExit(f"{args.out} already exists. Delete it first to avoid mixing splits.")

files = [f for f in args.source.rglob("*") if f.suffix.lower() in EXTS]

# class -> group -> images. A group never crosses splits.
groups = defaultdict(lambda: defaultdict(list))
if args.metadata:
    by_id = {f.stem: f for f in files}
    with open(args.metadata, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["image_id"] in by_id:
                groups[row["dx"]][row["lesion_id"]].append(by_id[row["image_id"]])
else:
    for f in files:
        groups[f.parent.name][str(f)].append(f)

if not groups:
    raise SystemExit("No images found. Check --source and --metadata.")

random.seed(42)
for label, items in groups.items():
    keys = sorted(items)
    random.shuffle(keys)
    n = len(keys)
    for i, key in enumerate(keys):
        split = "train" if i < 0.7 * n else "val" if i < 0.85 * n else "test"
        dest = args.out / split / label
        dest.mkdir(parents=True, exist_ok=True)
        for f in items[key]:
            shutil.copy2(f, dest / f.name)
    print(f"{label}: {sum(map(len, items.values()))} images")
