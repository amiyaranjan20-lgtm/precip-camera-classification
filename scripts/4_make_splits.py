#!/usr/bin/env python3
"""
Step 4 - Storm-based cross-validation folds (following Jin et al. 2026: split by event, never by frame).

Every storm (rain/snow) and every dry day is ONE group. Whole groups go to one fold, so frames
from the same storm are never in both training and testing. Groups are dealt to K folds class by
class, largest first, in a snake order (0,1,..,K-1,K-1,..,0) so every fold gets a fair share of
each class.

For fold k:  test = fold k,  val = fold k+1 (mod K),  train = the other folds.

Your own corrections are picked up from the folders (no csv editing needed):
  - a frame MOVED to Frames_v1/_rejected/          -> left out
  - a frame MOVED to another class folder in train_pool, e.g. train_pool/no_precip -> train_pool/rain
                                                   -> relabelled to that class
  - a frame deleted                                -> left out

Output: Frames_v1/splits.csv  (image, label, storm, station, day, greyscale, fold)
Run:
  python scripts/4_make_splits.py --frames "/Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1"
"""
import argparse
from pathlib import Path

import pandas as pd

FRAMES = "/Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default=FRAMES)
    ap.add_argument("--k", type=int, default=5, help="number of folds")
    args = ap.parse_args()

    root = Path(args.frames)
    idx = pd.read_csv(root / "frame_index.csv", keep_default_na=False)
    idx = idx.drop_duplicates("image")                         # a few index rows were duplicated
    tp = idx[idx.role.isin(["train_pool", "test_fog"])].copy()   # fog frames join only if you moved them into train_pool

    # where is each frame now? (picks up frames you moved or deleted)
    where = {}
    for cls_dir in (root / "train_pool").iterdir():
        if cls_dir.is_dir():
            for f in cls_dir.glob("*.jpg"):
                where[f.name] = cls_dir.name
    tp["name"] = tp.image.map(lambda s: Path(s).name)
    tp["now"] = tp.name.map(where)
    rejected = {f.name for f in (root / "_rejected").glob("*.jpg")} if (root / "_rejected").is_dir() else set()
    fog_unused = (tp.role == "test_fog") & tp.now.isna()      # fog frames left in test_fog: not training data
    tp = tp[~fog_unused].copy()
    print(f"fog frames moved into train_pool: {int((tp.role == 'test_fog').sum())}")
    gone = tp.now.isna()
    moved = ~gone & (tp.now != tp.label)
    print(f"your corrections: {int(gone.sum())} frames removed "
          f"({len(rejected & set(tp.name))} in _rejected), {int(moved.sum())} moved to another class")
    if moved.any():
        print(tp[moved].groupby(["label", "now"]).size().rename("frames").to_string())
    tp = tp[~gone].copy()
    tp["image"] = "train_pool/" + tp["now"] + "/" + tp["name"]      # where each frame actually is now (incl. fog moved in)
    tp["label_original"] = tp.label
    tp["label"] = tp.now

    fold_of = {}
    for lab, g in tp.groupby("label_original"):          # a moved frame stays with its own storm
        sizes = g.groupby("storm").size().sort_values(ascending=False)
        order = list(range(args.k)) + list(range(args.k - 1, -1, -1))
        for i, storm in enumerate(sizes.index):
            fold_of[storm] = order[i % len(order)]
    tp["fold"] = tp.storm.map(fold_of)

    cols = ["image", "label", "storm", "station", "day", "greyscale", "fold"]
    tp[cols].to_csv(root / "splits.csv", index=False)

    print("frames per fold and class:")
    print(tp.groupby(["fold", "label"]).size().unstack(fill_value=0).to_string())
    print("\nstorms per fold and class:")
    print(tp.groupby(["fold", "label"]).storm.nunique().unstack(fill_value=0).to_string())
    print(f"\nwrote {root / 'splits.csv'}  ({len(tp)} frames, {tp.storm.nunique()} groups, {args.k} folds)")


if __name__ == "__main__":
    main()
