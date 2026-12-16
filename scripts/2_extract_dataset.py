#!/usr/bin/env python3
"""
Step 2 - Build the labelled frame dataset from the sorted field videos.

What it does
  1. Scans every .mp4/.MOV under --root ("Labeled Data") and reads duration/size.
  2. Works out, for every video, WHICH SECONDS are rain / snow / no_precip, using
       a) AtmosVUE periods (label_periods_stationA.csv)        Apogee, before 24 Oct 07:15 and 9 Nov 07:51 - 3 Dec 15:00
       b) rain gauge rate + Logan airport (KLGU) reports        Apogee, sensor gap 24 Oct - 9 Nov
       c) your manual labels (manual_labels_clean.csv)          Jan-Feb 2026 and 4 Dec (override a and b)
     The time of a frame = start time in the FILE NAME + position in the video
     (the burned-in overlay runs ~57 min fast and is ignored).
  3. Decides the ROLE of each frame:
       train_pool      Apogee + Greenville frames for training/validation (split by storm later)
       test_phone      your phone clips (held out)
       test_fog        mixed/foggy folder (held out: fog must NOT be called precipitation)
       test_unusable   unusable folder (held out: lens drops / blur robustness)
  4. Balances train_pool: caps frames per storm, matches class sizes to the smallest
     precipitation class, and matches the day/night mix of no_precip to the precip classes.
  5. Extracts the chosen frames (OpenCV seek), masks the timestamp and "Camera 01" boxes,
     resizes everything (4K included) to 1280x720, tags colour/greyscale, and writes
     <out>/<role>/<class>/<station>_<event>_<class>_<YYYYMMDD_HHMM>_t<sec>.jpg + frame_index.csv

Default paths (no arguments needed):
  label files         : data/labels/ in this repository
  videos (read only)  : /Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data
  output frames       : /Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1

Run FIRST with --dry_run (no frames written, prints the plan and writes candidates_all.csv), then check every
storm with scripts/3_make_review_sheets.py, then run without --dry_run:
  python scripts/2_extract_dataset.py --dry_run
  python scripts/3_make_review_sheets.py
  python scripts/2_extract_dataset.py

After extraction, every frame in train_pool/ was checked by eye: wrong frames were moved to the right class folder,
faint precipitation and wet/blurred-lens frames were moved to test_unusable/, and fog frames were moved from
test_fog/ to train_pool/fog/. scripts/4_make_splits.py reads the folders as they are after this check.
"""
import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ["rain", "snow", "no_precip"]
SENSOR_GAP = (pd.Timestamp("2026-10-24 07:15"), pd.Timestamp("2026-11-09 07:51"))
SENSOR_END = pd.Timestamp("2026-12-03 15:00")
# burned-in text boxes as fractions (x0, y0, x1, y1): timestamp top-left, "Camera 01" bottom-right
MASK_BOXES = [(0.0, 0.0, 0.34, 0.10), (0.70, 0.85, 0.87, 0.95)]
OUT_W, OUT_H = 1280, 720
DAY_START_H, DAY_END_H = 7.5, 17.0          # late-autumn / winter daylight in Logan (local time)


# ----------------------------------------------------------------------------- helpers
def parse_start(name):
    m = re.search(r"(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})", name)
    return datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S") if m else None


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (n / fps if fps else 0.0), fps, w, h


def station_of(folder, start, width):
    if folder.split("/")[0].lower() == "phone":
        return "phone"
    if start is not None and pd.notna(start) and start.year == 2026 and start.month <= 3:      # last winter
        return "apogee" if width >= 3000 else "greenville"
    return "apogee"


def role_of(folder, station):
    top = folder.lower()
    if top.startswith("phone"):
        return "test_phone"
    if top.startswith("unusable"):
        return "test_unusable"
    if top.startswith("mixed/foggy"):
        return "test_fog"
    return "train_pool"                                     # Apogee and Greenville both train (decision 12 Dec)


def is_day(ts):
    h = ts.hour + ts.minute / 60
    return DAY_START_H <= h < DAY_END_H


# ----------------------------------------------------------------------------- label sources
def load_atmos_periods(path):
    p = pd.read_csv(path)
    for col in ("use_start", "use_end", "start"):
        p[col] = pd.to_datetime(p[col], format="mixed")
    p["type"] = p["type"].replace({"no_precip": "no_precip"})
    p = p[p["type"].isin(CLASSES)].copy()
    return p


def load_gauge(path):
    g = pd.read_excel(path, sheet_name=0, header=1).iloc[:, :3]
    g.columns = ["doy", "Pc", "Pri"]
    g["t"] = (pd.Timestamp("2025-12-31") + pd.to_timedelta(g["doy"], unit="D")).dt.round("1min")
    g = g.dropna(subset=["t"]).drop_duplicates("t").set_index("t").sort_index()
    return pd.to_numeric(g["Pri"], errors="coerce").fillna(0.0)


def load_airport(path):
    a = pd.read_csv(path)
    a["valid_local"] = pd.to_datetime(a["valid_local"], format="mixed")
    a["precip"] = np.select([a.wxcodes.str.contains("SN"), a.wxcodes.str.contains("RA|DZ")], ["snow", "rain"], "")
    a["fog"] = a.wxcodes.str.contains("FG")
    return a


def gap_segments(t0, t1, gauge, airport, wet_mmh=0.2):
    """Rain/snow/no_precip intervals inside [t0, t1] during the sensor gap (gauge + airport)."""
    segs = []
    minutes = pd.date_range(pd.Timestamp(t0).ceil("1min"), pd.Timestamp(t1).floor("1min"), freq="1min")
    if len(minutes) == 0:
        return segs
    r = gauge.reindex(gauge.index.union(minutes)).sort_index()
    wet = (r >= wet_mmh)
    for m in minutes:
        win_wet = wet[m - pd.Timedelta("60min"): m + pd.Timedelta("60min")]
        near = airport[(airport.valid_local - m).abs() <= pd.Timedelta("90min")]
        precip_types = set(near.precip) - {""}
        if bool(wet.get(m, False)) and not win_wet.empty:
            if precip_types == {"rain"}:
                lab = "rain"
            elif precip_types == {"snow"}:
                lab = "snow"
            else:
                lab = None                                  # wet but type unknown / mixed -> skip
        elif not win_wet.any() and not precip_types and not near.fog.any():
            lab = "no_precip"
        else:
            lab = None
        if lab:
            segs.append((m, m + pd.Timedelta("60s"), lab, f"G{m:%m%d}"))
    return segs


# ----------------------------------------------------------------------------- per-video labelling
def labelled_intervals(v, atmos, gauge, airport, manual):
    """List of (start_s, end_s, label, event_id, source) in seconds from the video start."""
    out = []
    man = manual[manual.file == v.file]
    if len(man):                                            # manual labels win
        for _, m in man.iterrows():
            if m.status == "review":
                continue
            lab = m.label if m.label in CLASSES else None
            if lab:
                ev = f"M{pd.Timestamp(v.start):%m%d}"
                out.append((float(m.start_s), float(m.end_s), lab, ev, "manual" + ("_verify" if m.status == "verify" else "")))
        return out
    if pd.isna(v.start) or v.role == "test_phone":
        if v.folder_label in CLASSES:                       # phone clips: folder label, whole clip
            out.append((0.0, v.duration, v.folder_label, "PH", "folder"))
        return out
    if v.role in ("test_fog", "test_unusable"):
        out.append((0.0, v.duration, v.role.replace("test_", ""), v.role[5:8].upper(), "folder"))
        return out
    t0, t1 = pd.Timestamp(v.start), pd.Timestamp(v.start) + pd.Timedelta(seconds=v.duration)
    # a) AtmosVUE periods (outside the gap, up to the end of the export)
    if t1 > pd.Timestamp("2026-08-01") and t0 < SENSOR_END:
        hit = atmos[(atmos.use_end > t0) & (atmos.use_start < t1)]
        for _, p in hit.iterrows():
            a, b = max(p.use_start, t0), min(p.use_end, t1)
            if a >= SENSOR_GAP[0] and b <= SENSOR_GAP[1]:
                continue
            out.append(((a - t0).total_seconds(), (b - t0).total_seconds(), p["type"], p.period_id.split("_")[0], "atmosvue"))
    # b) gauge + airport inside the sensor gap
    a, b = max(t0, SENSOR_GAP[0]), min(t1, SENSOR_GAP[1])
    if a < b:
        for s, e, lab, ev in gap_segments(a, b, gauge, airport):
            out.append(((s - t0).total_seconds(), (min(e, t1) - t0).total_seconds(), lab, ev, "gauge+airport"))
    return out


STRONG_CODES = {"62", "63", "65", "67", "72", "73", "75", "81", "82", "84", "85", "86"}


def light_periods(atmos):
    """AtmosVUE rain/snow periods that the camera most likely cannot see:
    gauge measured nothing AND only slight intensity codes."""
    codes = atmos.wmo_codes.fillna("").astype(str).str.split()
    strong = codes.apply(lambda c: bool(STRONG_CODES & set(c)))
    light = (atmos["type"].isin(["rain", "snow"])) & (atmos.gauge_mm.fillna(0) <= 0) & ~strong
    return set(atmos.loc[light, "period_id"].str.split("_").str[0])


def parse_windows(text):
    """'07:40-08:10; 21:00-02:00' -> [(460, 490), (1260, 120)] in minutes of the day."""
    out = []
    for part in str(text).replace(",", ";").split(";"):
        part = part.strip()
        if "-" not in part:
            continue
        a, b = [x.strip() for x in part.split("-", 1)]
        ha, ma = map(int, a.split(":"))
        hb, mb = map(int, b.split(":"))
        out.append((ha * 60 + ma, hb * 60 + mb))
    return out


def in_windows(ts, wins):
    if pd.isna(ts):
        return False
    m = ts.hour * 60 + ts.minute
    for a, b in wins:
        if (a <= b and a <= m <= b) or (a > b and (m >= a or m <= b)):    # a > b: window crosses midnight
            return True
    return False


def apply_review(C, review_path):
    """Decide which train_pool candidates are used, from the auto-exclusion flags and your event review.
    decision per unit (storm or dry day):  keep (or blank) | keep_all | drop | partial (+ keep_windows)"""
    C["decision"] = ""
    rv = pd.DataFrame(columns=["unit", "decision", "keep_windows"])
    p = Path(review_path).expanduser()
    if p.is_file():
        rv = pd.read_csv(p, keep_default_na=False)
    dec = dict(zip(rv.unit, rv.decision.astype(str).str.strip().str.lower()))
    win = dict(zip(rv.unit, rv.keep_windows))
    use = []
    for r in C.itertuples(index=False):
        d = dec.get(r.storm, "")
        if d == "drop":
            use.append(False)
        elif d == "keep_all":
            use.append(True)
        elif d == "partial":
            use.append(in_windows(r.time, parse_windows(win.get(r.storm, ""))))
        else:
            use.append(r.auto_excl == "")
    C["use"] = use
    C["decision"] = C.storm.map(dec).fillna("")
    return C, p.is_file()


def storm_ids(cands):
    """Group precipitation candidates of one class into storms (gaps > 3 h start a new storm)."""
    cands = cands.sort_values("time").copy()
    cands["storm"] = ""
    for (st, lab), g in cands.groupby(["station", "label"]):
        if lab in ("rain", "snow"):
            new = g.time.diff().gt(pd.Timedelta("3h")).cumsum()
            first = g.groupby(new).time.transform("min")
            cands.loc[g.index, "storm"] = st[:2] + "_" + lab + "_" + first.dt.strftime("%Y%m%d_%H%M")
        else:
            cands.loc[g.index, "storm"] = st[:2] + "_" + lab + "_" + g.time.dt.strftime("%Y%m%d")
    return cands


# ----------------------------------------------------------------------------- balancing
def spread_pick(g, n, seed):
    """Pick n rows spread evenly over storms (round robin), and evenly in time inside each storm."""
    if n >= len(g):
        return g
    per = {s: d.sort_values("time") for s, d in g.groupby("storm")}
    quota = {s: 0 for s in per}
    left = n
    while left > 0:
        open_ = [s for s in per if quota[s] < len(per[s])]
        if not open_:
            break
        for s in open_:
            if left == 0:
                break
            quota[s] += 1
            left -= 1
    picks = []
    for s, d in per.items():
        k = quota[s]
        if k:
            idx = np.linspace(0, len(d) - 1, k).round().astype(int)
            picks.append(d.iloc[np.unique(idx)])
    return pd.concat(picks)


def common_day_fraction(c, target, wanted=0.5):
    """One day fraction for ALL classes, as close to `wanted` as the data allow,
    so time of day cannot act as a shortcut for the class."""
    lo, hi = 0.0, 1.0
    for lab, g in c.groupby("label"):
        n_day, n_night = int(g.day.sum()), int((~g.day).sum())
        lo = max(lo, (target - n_night) / target)      # need at least this many day frames
        hi = min(hi, n_day / target)                   # cannot take more day frames than exist
    if lo <= hi:
        return float(np.clip(wanted, lo, hi)), True
    return wanted, False                               # not achievable for every class; best effort per class


def pick_day_night(g, target, f, rng):
    n_day = int(round(target * f))
    d, nt = g[g.day], g[~g.day]
    n_day = min(n_day, len(d))
    n_night = min(target - n_day, len(nt))
    n_day = min(len(d), target - n_night)              # top up from the other half if one side is short
    return pd.concat([spread_pick(d, n_day, rng), spread_pick(nt, n_night, rng)])


def balance_train(c, args):
    rng = args.seed
    grey = c[c.grey_camera]
    if len(grey) > args.grey_noprecip_max:                      # few frames from the greyscale Greenville camera
        c = pd.concat([c[~c.grey_camera], spread_pick(grey, args.grey_noprecip_max, rng)])
    capped = []
    for (lab, storm), g in c.groupby(["label", "storm"]):
        cap = args.cap_per_storm if lab != "no_precip" else args.cap_per_dry_day
        capped.append(spread_pick(g, cap, rng))
    c = pd.concat(capped)
    n_rain, n_snow = (c.label == "rain").sum(), (c.label == "snow").sum()
    target = int(min(args.per_class, max(min(n_rain, n_snow), 1)))
    f, ok = common_day_fraction(c, target, args.day_fraction)
    t = target
    while not ok and t > int(0.8 * target):          # shrink a little until every class can share one day fraction
        t -= 10
        f, ok = common_day_fraction(c, t, args.day_fraction)
    if ok and t < target:
        print(f"note: per-class size lowered from {target} to {t} so all classes share the same day/night mix")
        target = t
    elif not ok:
        print(f"note: no common day fraction found; using {args.day_fraction:.2f} as best effort")
    keep = [pick_day_night(c[c.label == lab], target, f, rng) for lab in CLASSES]
    return pd.concat(keep), target, f


# ----------------------------------------------------------------------------- extraction
def mask_and_resize(fr):
    h, w = fr.shape[:2]
    for x0, y0, x1, y1 in MASK_BOXES:
        fr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = 0
    return cv2.resize(fr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


def extract(plan, root, out):
    rows = []
    for path, g in plan.groupby("path"):
        cap = cv2.VideoCapture(str(root / path))
        for _, r in g.sort_values("t_s").iterrows():
            cap.set(cv2.CAP_PROP_POS_MSEC, r.t_s * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            grey = float(np.abs(fr[..., 0].astype(np.int16) - fr[..., 2].astype(np.int16)).mean()) < 2.0
            img = mask_and_resize(fr)
            g8 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            tstr = r.time.strftime("%Y%m%d_%H%M") if pd.notna(r.time) else "notime"
            name = f"{r.station}_{r.event}_{r.label}_{tstr}_t{int(r.t_s):05d}.jpg"
            d = out / r.role / r.label
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append({**r.to_dict(), "image": str(Path(r.role) / r.label / name), "greyscale": grey,
                         "brightness": round(float(g8.mean()), 1),
                         "sharpness": round(float(cv2.Laplacian(g8, cv2.CV_64F).var()), 1)})
        cap.release()
        print(f"  {path}: {len(g)} frames", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent                     # scripts/
    data = here.parent / "data" / "labels"
    ap.add_argument("--root", default="/Volumes/Amiya_USU/aPOGEE BACKUP/Labeled Data",
                    help='"Labeled Data" folder on the external drive')
    ap.add_argument("--atmos_periods", default=str(data / "label_periods_stationA.csv"))
    ap.add_argument("--gauge", default=str(data / "Precipitation_Measurements_in_Apogee_Backyard.xlsx"))
    ap.add_argument("--airport", default=str(data / "klgu_gap_2026-10-24_to_11-09.csv"))
    ap.add_argument("--manual", default=str(data / "manual_labels_clean.csv"))
    ap.add_argument("--review", default=str(data / "event_review.csv"),
                    help="your per-event decisions (made with make_review_sheets.py); optional")
    ap.add_argument("--out", default="/Volumes/Amiya_USU/aPOGEE BACKUP/Frames_v1")
    ap.add_argument("--step_precip_s", type=float, default=8.0, help="candidate spacing in rain/snow")
    ap.add_argument("--step_dry_s", type=float, default=120.0, help="candidate spacing in no_precip")
    ap.add_argument("--step_test_s", type=float, default=30.0, help="spacing for held-out test sets")
    ap.add_argument("--step_phone_s", type=float, default=2.0, help="spacing for the short phone clips")
    ap.add_argument("--day_fraction", type=float, default=0.5, help="share of daytime frames, the same in every class")
    ap.add_argument("--edge_s", type=float, default=60.0, help="skip this many seconds at each labelled edge (if long enough)")
    ap.add_argument("--cap_per_storm", type=int, default=250)
    ap.add_argument("--cap_per_dry_day", type=int, default=60)
    ap.add_argument("--per_class", type=int, default=1000, help="upper limit per class in train_pool")
    ap.add_argument("--test_cap", type=int, default=400, help="max frames per class in each held-out test set")
    ap.add_argument("--grey_noprecip_max", type=int, default=60, help="frames from greyscale-camera videos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    root, out = Path(args.root).expanduser(), Path(args.out).expanduser()
    # friendly checks before doing any work
    problems = []
    if not root.is_dir():
        problems.append(f"video folder not found: {root}  (is the external drive connected?)")
    for name in ("atmos_periods", "gauge", "airport", "manual"):
        p = Path(getattr(args, name)).expanduser()
        if not p.is_file():
            problems.append(f"missing file for --{name}: {p}")
    try:
        import openpyxl  # noqa: F401  (needed to read the gauge .xlsx)
    except ImportError:
        problems.append("package 'openpyxl' is missing: run  python -m pip install openpyxl")
    if problems:
        raise SystemExit("Cannot start:\n  - " + "\n  - ".join(problems))
    atmos = load_atmos_periods(args.atmos_periods)
    gauge = load_gauge(args.gauge)
    airport = load_airport(args.airport)
    manual = pd.read_csv(args.manual, keep_default_na=False)
    removed_grey = set(manual.loc[manual.status == "grey_no_precip_keep_few", "file"])

    # 1. scan videos
    vids = []
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mp4", ".mov") and not p.name.startswith("._"))
    print(f"scanning {len(files)} videos ...")
    for p in files:
        folder = str(p.parent.relative_to(root))
        start = parse_start(p.name)
        dur, fps, w, h = video_meta(p)
        st = station_of(folder, start, w)
        top = folder.split("/")[-1].lower()
        vids.append(dict(path=str(p.relative_to(root)), file=p.name, folder=folder, start=start, duration=dur,
                         fps=fps, width=w, station=st, role=role_of(folder, st),
                         folder_label=top if top in CLASSES else ""))
    V = pd.DataFrame(vids)

    # 2. candidates
    cands = []
    for v in V.itertuples(index=False):
        for s, e, lab, ev, src in labelled_intervals(v, atmos, gauge, airport, manual):
            if e - s > 4 * args.edge_s and src != "manual":
                s, e = s + args.edge_s, e - args.edge_s
            step = args.step_phone_s if v.role == "test_phone" else args.step_test_s if v.role != "train_pool" else (args.step_dry_s if lab == "no_precip" else args.step_precip_s)
            for t in np.arange(s, max(e, s + 0.1), step):
                if t > v.duration - 0.5:
                    break
                ts = pd.Timestamp(v.start) + pd.Timedelta(seconds=float(t)) if pd.notna(v.start) else pd.NaT
                cands.append(dict(path=v.path, file=v.file, folder=v.folder, station=v.station, role=v.role,
                                  label=lab, event=ev, source=src, t_s=round(float(t), 2), time=ts,
                                  day=bool(is_day(ts)) if pd.notna(ts) else True,
                                  grey_camera=v.file in removed_grey))
    C = pd.DataFrame(cands)
    C = storm_ids(C)
    light = light_periods(atmos)
    C["auto_excl"] = ""
    C.loc[(C.source == "gauge+airport") & (C.label == "no_precip"), "auto_excl"] = "gap_dry"
    C.loc[(C.source == "atmosvue") & C.label.isin(["rain", "snow"]) & C.event.isin(light), "auto_excl"] = "light_precip"
    C, have_review = apply_review(C, args.review)
    # folder disagreement flag (for your review, not used for labels)
    C["folder_conflict"] = C.folder.str.split("/").str[0].isin(CLASSES) & (C.folder.str.split("/").str[0] != C.label)

    # 3. selection
    train = C[(C.role == "train_pool") & C.use]
    sel_train, target, day_frac = balance_train(train, args)
    tests = []
    for role, g in C[C.role != "train_pool"].groupby("role"):
        for lab, gl in g.groupby("label"):
            grey = gl[gl.grey_camera]
            gl = gl[~gl.grey_camera]
            tests.append(spread_pick(gl.assign(storm=gl.storm.fillna("x")), args.test_cap, args.seed))
            if len(grey):
                tests.append(spread_pick(grey.assign(storm=grey.storm.fillna("x")), args.grey_noprecip_max, args.seed))
    plan = pd.concat([sel_train] + tests).sort_values(["role", "label", "time"])

    out.mkdir(parents=True, exist_ok=True)
    C.to_csv(out / "candidates_all.csv", index=False)
    plan.to_csv(out / "extraction_plan.csv", index=False)

    print("\n=== candidates (before balancing) ===")
    print(C.groupby(["role", "label", "source"]).size().to_string())
    tp = C[C.role == "train_pool"]
    print("\n=== train_pool: auto-excluded candidates (camera unlikely to see the label) ===")
    print(tp[tp.auto_excl != ""].groupby(["label", "auto_excl"]).size().to_string() if (tp.auto_excl != "").any() else "none")
    units = tp.groupby("storm").decision.first()
    if have_review:
        print(f"\nevent review: {int((units != '').sum())} of {len(units)} events have a decision "
              f"({units.value_counts().to_dict()})")
    else:
        print(f"\nevent review: no {Path(args.review).name} yet ({len(units)} events to review)")
    print("train_pool candidates used:", tp.use.sum(), "of", len(tp))
    print(f"\n=== train_pool after balancing: {target} per class, day fraction in every class {day_frac:.2f} ===")
    print(sel_train.groupby(["label", "day"]).size().unstack(fill_value=0).rename(columns={True: "day", False: "night"}).to_string())
    print("\nstorms per class in train_pool:", sel_train.groupby("label").storm.nunique().to_dict())
    print("\n=== held-out test sets ===")
    print(plan[plan.role != "train_pool"].groupby(["role", "label"]).size().to_string())
    nconf = int(sel_train.folder_conflict.sum())
    print(f"\nframes whose label differs from the folder they sit in: {nconf} (see extraction_plan.csv, column folder_conflict)")
    print(f"frames from 'verify' manual rows: {int((plan.source == 'manual_verify').sum())}")
    if args.dry_run:
        print(f"\nDRY RUN: nothing extracted. Plan saved to {out / 'extraction_plan.csv'}")
        return

    # 4. extract
    print(f"\nextracting {len(plan)} frames to {out} ...")
    idx = extract(plan, root, out)
    idx.to_csv(out / "frame_index.csv", index=False)
    print(f"\nDone: {len(idx)} frames. Index: {out / 'frame_index.csv'}")
    print(idx.groupby(["role", "label", "greyscale"]).size().to_string())


if __name__ == "__main__":
    main()
