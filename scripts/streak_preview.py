#!/usr/bin/env python3
"""
Streak-image functions (used by 5_extract_streaks.py) and a quick preview (step 5a, no training, ~5 min).

For a handful of training frames (rain / snow / dry, day / night, Apogee / Greenville / 4K greyscale,
plus phone and fog) it reads 5 frames from the video, step_s seconds apart (t-2, t-1, t, t+1, t+2 s by default), and shows

   original | median background | ABSDIFF(original, background) x4 | Sobel(Y of ABSDIFF)

ABSDIFF and Sobel-on-Y follow the CIEGA-NET code (absdiff.py, read_data.py); the background is the
pixel-wise median of the 5 frames instead of their learned CTA/FTA network.

It also checks how much the image changes with time, which was used to choose the frame spacing:
1 s separated rain from no precipitation better than 4 s, so 1 s is used.

Output: Frames_v1/streak_preview/*.jpg  +  printed streak energy per sample
Run:
  python scripts/streak_preview.py --step_s 1
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = "/Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data"
FRAMES = "/Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1"
MASK_BOXES = [(0.0, 0.0, 0.34, 0.10), (0.70, 0.85, 0.87, 0.95)]   # same boxes as the extraction
FULL_W, FULL_H = 1920, 1080   # streaks are computed at full HD (thin rain streaks vanish at 640x360)
W, H = 640, 360                # output size, reached by max-pooling (keeps thin streaks)


def read_at(cap, t_s, size=None):
    """Frame at t_s seconds, overlay boxes masked; 4K is reduced to 1920x1080 (full detail otherwise)."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t_s, 0) * 1000.0)
    ok, fr = cap.read()
    if not ok or fr is None:
        return None
    h, w = fr.shape[:2]
    for x0, y0, x1, y1 in MASK_BOXES:
        fr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    size = size or (FULL_W, FULL_H)
    if (w, h) != size:
        fr = cv2.resize(fr, size, interpolation=cv2.INTER_AREA)
    return fr


def align_to(ref_y, y, scale=4, motion=cv2.MOTION_EUCLIDEAN):
    """Euclidean ECC alignment of y onto ref_y (on a small copy), for hand-held or shaking cameras."""
    small = lambda a: cv2.resize(a, (a.shape[1] // scale, a.shape[0] // scale), interpolation=cv2.INTER_AREA)
    homo = motion == cv2.MOTION_HOMOGRAPHY
    warp = np.eye(3, 3, dtype=np.float32) if homo else np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(small(ref_y).astype(np.float32), small(y).astype(np.float32), warp,
                             motion, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4), None, 5)
    except cv2.error:
        return y, 0.0
    if homo:                                   # scale the homography from the small copy to full size
        S = np.diag([scale, scale, 1]).astype(np.float32)
        warp = S @ warp @ np.linalg.inv(S)
        out = cv2.warpPerspective(y, warp, (y.shape[1], y.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        return out, float(np.hypot(warp[0, 2], warp[1, 2]))
    warp[:, 2] *= scale
    out = cv2.warpAffine(y, warp, (y.shape[1], y.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, float(np.hypot(warp[0, 2], warp[1, 2]))


def maxpool(a, k):
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))


def streak_images(frames, align=True, alpha=3.0, beta=6.0, min_area=4, pool=3, motion=cv2.MOTION_EUCLIDEAN):
    """CIEGA-style streak image, computed at full resolution:
    Y channel -> (align neighbours) -> median background -> ABSDIFF -> keep only changes that are large
    compared with how much THAT pixel flickers in the neighbour frames (grass, codec noise) ->
    drop specks smaller than min_area -> Sobel -> max-pool to 640x360."""
    ys = [cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb)[:, :, 0] for f in frames]
    change = max(float(cv2.absdiff(ys[k], ys[2]).mean()) for k in (0, 1, 3, 4))
    frozen = change < 0.5            # a real 4-s refresh changes the image by ~2-5 grey levels on average
    shifts = []
    if align:
        for k in (0, 1, 3, 4):
            ys[k], sh = align_to(ys[2], ys[k], motion=motion); shifts.append(sh)
    st = np.stack(ys).astype(np.int16)
    bg = np.median(st, axis=0)
    diff = np.abs(st[2] - bg)
    flicker = np.median(np.abs(st[[0, 1, 3, 4]] - bg), axis=0)      # per-pixel noise from the neighbours
    mask = (diff > alpha * flicker + beta).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool); keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[lab]
    clean = np.where(mask, diff, 0).astype(np.uint8)
    gx = cv2.Sobel(clean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clean, cv2.CV_32F, 0, 1, ksize=3)
    sob = np.clip(np.sqrt(gx ** 2 + gy ** 2), 0, 255).astype(np.uint8)
    info = dict(frozen=frozen, change=round(change, 2), thr=f"{alpha:g}*flicker+{beta:g}", max_shift_px=round(max(shifts) if shifts else 0.0, 1),
                streak_frac=round(100 * float(mask.mean()), 3))
    return bg.astype(np.uint8), maxpool(clean, pool), maxpool(sob, pool), info


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--frames", default=FRAMES)
    ap.add_argument("--step_s", type=float, default=1.0, help="spacing between the 5 frames (s)")
    ap.add_argument("--per_group", type=int, default=1)
    ap.add_argument("--no_align", action="store_true", help="skip the ECC alignment")
    args = ap.parse_args()
    root, frames = Path(args.root), Path(args.frames)
    out = frames / "streak_preview_v2"
    out.mkdir(exist_ok=True)

    idx = pd.read_csv(frames / "frame_index.csv", keep_default_na=False).drop_duplicates("image")
    idx["t_s"] = idx.t_s.astype(float)
    tp = idx[idx.role == "train_pool"]
    shuffled = tp.sample(frac=1, random_state=0)
    picks = shuffled.groupby(["label", "station", "greyscale", "day"]).head(args.per_group)
    others = idx[idx.role.isin(["test_phone", "test_fog"])].sample(frac=1, random_state=0)
    extra = others.groupby(["role", "label"]).head(1)
    picks = pd.concat([picks, extra])
    print(f"{len(picks)} sample frames")

    # 1) refresh-interval check on the first rain sample: change of the image vs. frame t
    r0 = picks[picks.label == "rain"].iloc[0]
    cap = cv2.VideoCapture(str(root / r0.path))
    base = read_at(cap, r0.t_s)
    print(f"\nrefresh check ({r0.path} at {r0.t_s:.0f} s): mean |frame(t+dt) - frame(t)|")
    for dt in [0.04, 0.5, 1, 2, 3, 4, 5, 6, 8]:
        f = read_at(cap, r0.t_s + dt)
        if f is not None and base is not None:
            print(f"  dt = {dt:>4} s : {cv2.absdiff(f, base).mean():.2f}")
    cap.release()

    # 2) streak panels
    rows = []
    for i, r in enumerate(picks.itertuples(index=False)):
        cap = cv2.VideoCapture(str(root / r.path))
        fr = [read_at(cap, r.t_s + k * args.step_s) for k in (-2, -1, 0, 1, 2)]
        cap.release()
        if any(f is None for f in fr):
            print("  skipped (video edge):", r.image)
            continue
        bg, diff, sob, info = streak_images(fr, align=not args.no_align)
        energy = float(sob.mean())
        tag = f"{r.label} | {r.station} | {'grey' if str(r.greyscale) == 'True' else 'colour'} | " \
              f"{'day' if str(r.day) == 'True' else 'night'} | {r.role}"
        small = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
        panel = np.hstack([label(small(fr[2]), "original  " + tag),
                           label(cv2.cvtColor(small(bg), cv2.COLOR_GRAY2BGR), f"median background (shift {info['max_shift_px']} px)"),
                           label(cv2.cvtColor(np.clip(diff.astype(np.int16) * 4, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                                 f"ABSDIFF > {info['thr']} (x4)  {info['streak_frac']} % px" + ("  FROZEN" if info["frozen"] else "")),
                           label(cv2.cvtColor(sob, cv2.COLOR_GRAY2BGR), f"Sobel  mean {energy:.2f}")])
        name = f"{i:02d}_{r.role}_{r.label}_{r.station}.jpg"
        cv2.imwrite(str(out / name), panel, [cv2.IMWRITE_JPEG_QUALITY, 90])
        rows.append(dict(file=name, role=r.role, label=r.label, station=r.station,
                         greyscale=r.greyscale, day=r.day, sobel_mean=round(energy, 2), **info))
        print(f"  {name}: Sobel mean {energy:.1f}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "preview_stats.csv", index=False)
    print("\nmean streak energy by class:")
    print(res.groupby(["role", "label"])[["sobel_mean", "streak_frac"]].agg(["mean", "min", "max"]).round(3))
    print("\nfrozen windows (5 identical frames):", int(res.frozen.sum()), "of", len(res))
    print(f"\npanels in {out}")


if __name__ == "__main__":
    main()
