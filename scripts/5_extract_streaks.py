#!/usr/bin/env python3
"""
Step 5 - Streak image (after Jin et al. 2026) for EVERY extracted frame (training pool and held-out tests).

For each frame in frame_index.csv: read t-2, t-1, t, t+1, t+2 s from the video (1 s spacing), align the
neighbours (ECC; homography for the hand-held phone), median background,
ABSDIFF, keep changes well above each pixel's own flicker, drop specks, Sobel, max-pool to 640x360.
Same code as streak_preview.py (imported from it), so what you saw in the preview is what you get.

Output (nothing in the existing frame folders is changed):
  Frames_v1/streak/<same file name as the frame>.png   3 channels:  B = cleaned ABSDIFF, G = Sobel, R = 0
  Frames_v1/streak_index.csv   image, streak_png, streak_frac, sobel_mean, change, frozen, max_shift_px

Frames whose 5 images are identical (frozen video) are flagged `frozen=True`; training leaves them out.
Re-running skips frames already done (safe to stop with Ctrl+C and start again).

Run (needs the raw videos; about 25 min for 3,446 frames):
  python scripts/5_extract_streaks.py
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from streak_preview import read_at, streak_images, ROOT, FRAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--frames", default=FRAMES)
    ap.add_argument("--step_s", type=float, default=1.0, help="spacing between the 5 frames (s); 1 s was used")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (for a quick test)")
    args = ap.parse_args()
    root, frames = Path(args.root), Path(args.frames)
    out = frames / "streak"
    out.mkdir(exist_ok=True)

    idx = pd.read_csv(frames / "frame_index.csv", keep_default_na=False).drop_duplicates("image")
    idx["t_s"] = idx.t_s.astype(float)
    idx["name"] = idx.image.map(lambda s: Path(s).name)
    if args.limit:
        idx = idx.head(args.limit)
    csv_path = frames / "streak_index.csv"
    done = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame(columns=["image"])
    todo = idx[~idx.image.isin(set(done.image))]
    print(f"{len(idx)} frames, {len(done)} already done, {len(todo)} to do")

    rows, t0, n = [], time.time(), 0
    try:
        for path, g in todo.groupby("path"):
            cap = cv2.VideoCapture(str(root / path))
            phone = g.station.iloc[0] == "phone"
            for r in g.sort_values("t_s").itertuples(index=False):
                fr = [read_at(cap, r.t_s + k * args.step_s) for k in (-2, -1, 0, 1, 2)]
                n += 1
                if any(f is None for f in fr):                       # too close to the video start/end
                    fr = [read_at(cap, r.t_s + k * args.step_s) for k in (0, 1, 2, 3, 4)]   # shift the window
                    if any(f is None for f in fr):
                        rows.append(dict(image=r.image, streak_png="", frozen=True, note="video edge"))
                        continue
                _, diff, sob, info = streak_images(
                    fr, motion=cv2.MOTION_HOMOGRAPHY if phone else cv2.MOTION_EUCLIDEAN)
                png = Path(r.name).with_suffix(".png").name
                cv2.imwrite(str(out / png), np.dstack([diff, sob, np.zeros_like(diff)]))
                rows.append(dict(image=r.image, streak_png=f"streak/{png}", sobel_mean=round(float(sob.mean()), 3),
                                 **{k: v for k, v in info.items() if k != "thr"}))
                if n % 100 == 0:
                    rate = n / (time.time() - t0)
                    print(f"  {n}/{len(todo)}  ({rate:.2f} frames/s, ~{(len(todo) - n) / rate / 60:.0f} min left)", flush=True)
            cap.release()
    finally:                                                          # save progress even after Ctrl+C
        res = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(csv_path, index=False)
        print(f"\nsaved {len(res)} rows to {csv_path}")

    full = idx.merge(res, on="image", how="left")
    print("\nstreak pixels (%) by role and class:")
    print(full.groupby(["role", "label"]).streak_frac.agg(["mean", "median", "max", "count"]).round(3))
    print("\nfrozen / unusable windows:", int(full.frozen.fillna(True).astype(bool).sum()))


if __name__ == "__main__":
    main()
