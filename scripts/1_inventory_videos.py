#!/usr/bin/env python3
"""
Step 1 - List all field videos.

What it does : reads every .mp4 under the "Labeled Data" folder (sorted by hand into rain, snow, no_precip,
               mixed/foggy, unusable and phone) and records duration, fps, resolution, start time
               (from the file name) and whether the picture is colour or greyscale. Nothing is changed.
Input        : the video folder (not public: raw research-camera videos)
Output       : data/labels/video_inventory.csv
Run          : python scripts/1_inventory_videos.py --root "/Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data"
"""
import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "labels" / "video_inventory.csv"))
args = ap.parse_args()

root = Path(args.root).expanduser()
rows = []
files = sorted(p for p in root.rglob("*.mp4") if not p.name.startswith("._"))
for i, p in enumerate(files, 1):
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # is the picture colour or grey? (check one frame 10 s in)
    cap.set(cv2.CAP_PROP_POS_MSEC, 10_000)
    ok, fr = cap.read()
    gray = bool(ok and fr is not None and float(abs(fr[..., 0].astype(int) - fr[..., 2].astype(int)).mean()) < 1.0)
    cap.release()
    dur = n / fps if fps else float("nan")
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", p.name)
    start = datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S") if m else None
    rows.append(dict(folder=str(p.parent.relative_to(root)), file=p.name,
                     size_MB=round(p.stat().st_size / 1e6, 1),
                     start_filename=start,
                     end_from_duration=start + timedelta(seconds=dur) if start and dur == dur else None,
                     duration_min=round(dur / 60, 1), fps=round(fps, 2), width=w, height=h,
                     opened=ok, grayscale=gray))
    if i % 25 == 0:
        print(f"{i}/{len(files)}")

df = pd.DataFrame(rows)
out = Path(args.out).expanduser()
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"\n{len(df)} videos -> {out}")
print(df.groupby("folder").agg(videos=("file", "size"), hours=("duration_min", lambda s: round(s.sum() / 60, 1))))
print("\nresolutions:\n", df.groupby(["width", "height", "fps"]).size())
print("\nfiles that failed to open:", df.loc[~df.opened, "file"].tolist())



