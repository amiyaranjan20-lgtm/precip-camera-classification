#!/usr/bin/env python3
"""
Step 3 - Per-event visual check before extracting the training frames (between the dry run and the real run of step 2).

Reads candidates_all.csv (written by extract_dataset.py --dry_run) and makes ONE sheet per
event in train_pool: a storm (rain/snow) or a dry day (no_precip). Each sheet shows ~20 frames
spread over the event, straight from the videos, stamped with the time.
  red border + "AUTO-OFF gap_dry"      frames switched off automatically (dry rule in the sensor gap)
  red border + "AUTO-OFF light_precip" frames switched off automatically (drizzle the gauge did not measure)

It also writes data/labels/event_review.csv. Fill in ONE row per event:
  decision = keep      the label is right (only frames not switched off are used)      [blank = keep]
             keep_all  right, AND rescue the frames switched off automatically
             drop      wrong or unclear: use none of this event
             partial   right only at some times: write them in keep_windows,
                       e.g. 07:40-08:10; 21:30-23:00  (a window may cross midnight: 23:30-01:15)
  notes     = anything (e.g. "snow on ground", "lens wet after 08:00")
Rule: precipitation = rain or snow visibly FALLING. Snow lying on the ground is no_precip.

Running it again keeps the decisions you already wrote.

Run (after the dry run):
  python scripts/3_make_review_sheets.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = "/Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data"
OUT = "/Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1"


def thumb(img, text, width, flagged):
    h, w = img.shape[:2]
    img = img.copy()
    img[: int(0.10 * h), : int(0.34 * w)] = 0           # hide the burned-in clock (it runs ~57 min fast)
    th = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    if flagged:
        cv2.rectangle(th, (0, 0), (th.shape[1] - 1, th.shape[0] - 1), (0, 0, 255), 6)
    cv2.rectangle(th, (0, th.shape[0] - 22), (th.shape[1], th.shape[0]), (0, 0, 0), -1)
    cv2.putText(th, text, (6, th.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (80, 80, 255) if flagged else (255, 255, 255), 1, cv2.LINE_AA)
    return th


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--frames", default=OUT, help="folder with candidates_all.csv (Frames_v1)")
    ap.add_argument("--review", default=str(here.parent / "data" / "labels" / "event_review.csv"))
    ap.add_argument("--per_sheet", type=int, default=20)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--thumb_w", type=int, default=512)
    args = ap.parse_args()

    root, frames = Path(args.root), Path(args.frames)
    cand_path = frames / "candidates_all.csv"
    if not cand_path.is_file():
        raise SystemExit(f"Cannot start: {cand_path} not found. Run extract_dataset.py --dry_run first.")
    if not root.is_dir():
        raise SystemExit(f"Cannot start: {root} not found (is the drive plugged in?)")
    C = pd.read_csv(cand_path, keep_default_na=False)
    C = C[C.role == "train_pool"].copy()
    C["time"] = pd.to_datetime(C["time"], format="mixed", errors="coerce")

    # pick frames for every event
    picks = []
    for unit, g in C.groupby("storm"):
        g = g.sort_values("time")
        k = min(args.per_sheet, len(g))
        idx = np.unique(np.linspace(0, len(g) - 1, k).round().astype(int))
        picks.append(g.iloc[idx])
    P = pd.concat(picks)

    # read the frames video by video (one seek per frame)
    imgs = {}
    for i, (path, g) in enumerate(P.groupby("path"), 1):
        cap = cv2.VideoCapture(str(root / path))
        for ix, r in g.sort_values("t_s").iterrows():
            cap.set(cv2.CAP_PROP_POS_MSEC, float(r.t_s) * 1000.0)
            ok, fr = cap.read()
            if ok and fr is not None:
                imgs[ix] = fr
        cap.release()
        print(f"  [{i}/{P.path.nunique()}] {path}", flush=True)

    sheets = frames / "review_sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    rows = []
    for unit, g in P.groupby("storm"):
        all_g = C[C.storm == unit]
        tiles = []
        for ix, r in g.sort_values("time").iterrows():
            if ix not in imgs:
                continue
            flagged = r.auto_excl != ""
            t = r.time.strftime("%m-%d %H:%M") if pd.notna(r.time) else "no time"
            txt = f"{t}  {r.label}" + (f"  AUTO-OFF {r.auto_excl}" if flagged else "")
            tiles.append(thumb(imgs[ix], txt, args.thumb_w, flagged))
        if not tiles:
            continue
        while len(tiles) % args.cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + args.cols]) for i in range(0, len(tiles), args.cols)])
        n_off = int((all_g.auto_excl != "").sum())
        head_txt = (f"{unit} | {all_g.label.iloc[0]} | {all_g.station.iloc[0]} | "
                    f"{all_g.time.min():%Y-%m-%d %H:%M} to {all_g.time.max():%m-%d %H:%M} | "
                    f"{len(all_g)} candidate frames, {n_off} auto-off")
        head = np.zeros((40, grid.shape[1], 3), np.uint8)
        cv2.putText(head, head_txt, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        name = f"{unit}.jpg"
        cv2.imwrite(str(sheets / name), np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(dict(unit=unit, label=all_g.label.iloc[0], station=all_g.station.iloc[0],
                         first=f"{all_g.time.min():%Y-%m-%d %H:%M}", last=f"{all_g.time.max():%Y-%m-%d %H:%M}",
                         n_candidates=len(all_g), n_auto_off=n_off,
                         auto_reason=";".join(sorted(set(all_g.auto_excl) - {""})),
                         sheet=name, decision="", keep_windows="", notes=""))

    R = pd.DataFrame(rows).sort_values(["label", "first"])
    rp = Path(args.review)
    if rp.is_file():                                   # keep decisions already written
        old = pd.read_csv(rp, keep_default_na=False).set_index("unit")
        for col in ("decision", "keep_windows", "notes"):
            R[col] = R.unit.map(old[col]).fillna("") if col in old else ""
    R.to_csv(rp, index=False)
    print(f"\nwrote {len(R)} sheets to {sheets}")
    print(f"review table: {rp}  ({R.label.value_counts().to_dict()})")
    print("Fill in 'decision' (keep / keep_all / drop / partial) and 'keep_windows' for partial, then rerun the dry run.")


if __name__ == "__main__":
    main()
