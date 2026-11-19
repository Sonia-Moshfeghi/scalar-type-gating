"""
Raw readers. Every reader returns ONE canonical long-format DataFrame:

    scene_id : str    one recording (never split across train/val/test)
    frame    : int    raw frame index at source_fps
    track_id : int    unique within scene
    x, y     : float  position in raw units
    type     : str    one of Config.type_names

Everything downstream (preprocess.py) only sees this schema.
"""
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- SDD
# annotations.txt columns (space separated, label quoted):
# track_id xmin ymin xmax ymax frame lost occluded generated "label"
SDD_COLS = ["track_id", "xmin", "ymin", "xmax", "ymax",
            "frame", "lost", "occluded", "generated", "label"]

# Mapping is a modelling decision -- report it in the paper.
SDD_TYPE_MAP = {
    "Pedestrian": "pedestrian",
    "Biker": "cyclist",
    "Skater": "cyclist",      # wheeled, non-motorised; closest kinematic class
    "Car": "vehicle",
    "Bus": "vehicle",
    "Cart": "vehicle",        # golf carts on campus
}


def read_sdd(root: str) -> pd.DataFrame:
    """
    root/annotations/<scene>/<videoN>/annotations.txt
    Position = bounding-box centre. Rows flagged lost=1 are dropped.
    """
    root = Path(root)
    # official download: annotations/<scene>/<video>/  |  GitHub mirror: <scene>/<video>/
    files = (sorted(root.glob("annotations/*/*/annotations.txt"))
             or sorted(root.glob("*/*/annotations.txt")))
    if not files:
        raise FileNotFoundError(
            f"no SDD annotations under {root}/annotations/*/*/ or {root}/*/*/")

    frames = []
    for f in files:
        df = pd.read_csv(f, sep=" ", header=None, names=SDD_COLS)
        df = df[df["lost"] == 0]
        df["label"] = df["label"].str.strip('"')
        df["type"] = df["label"].map(SDD_TYPE_MAP)
        unknown = df["type"].isna()
        if unknown.any():
            print(f"[sdd] {f}: dropping {unknown.sum()} rows with unmapped labels "
                  f"{sorted(df.loc[unknown, 'label'].unique())}")
            df = df[~unknown]
        df["x"] = (df["xmin"] + df["xmax"]) / 2.0
        df["y"] = (df["ymin"] + df["ymax"]) / 2.0
        df["scene_id"] = f"{f.parent.parent.name}/{f.parent.name}"   # e.g. deathCircle/video0
        frames.append(df[["scene_id", "frame", "track_id", "x", "y", "type"]])

    out = pd.concat(frames, ignore_index=True)
    return _validate(out)


# ------------------------------------------------------------ generic
GENERIC_REQUIRED = ["scene_id", "frame", "track_id", "x", "y", "type"]


def read_generic(path: str, type_map: dict | None = None) -> pd.DataFrame:
    """
    Use this for COSMOS (or any tracker output). Convert your raw data ONCE to
    a CSV (or several in a directory) with columns:

        scene_id, frame, track_id, x, y, type

    `type` may be any string; pass `type_map` to map it onto Config.type_names,
    e.g. {"car": "vehicle", "truck": "vehicle", "person": "pedestrian"}.
    """
    p = Path(path)
    files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no CSV files at {path}")

    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    missing = [c for c in GENERIC_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"generic CSV missing columns {missing}; "
                         f"required: {GENERIC_REQUIRED}")
    df["scene_id"] = df["scene_id"].astype(str)
    if type_map:
        df["type"] = df["type"].map(type_map)
        n_bad = df["type"].isna().sum()
        if n_bad:
            print(f"[generic] dropping {n_bad} rows whose type is not in type_map")
            df = df[df["type"].notna()]
    return _validate(df[GENERIC_REQUIRED].copy())


# ------------------------------------------------------------- checks
def _validate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["x", "y"])
    df["frame"] = df["frame"].astype(int)
    df["track_id"] = df["track_id"].astype(int)
    dup = df.duplicated(subset=["scene_id", "frame", "track_id"])
    if dup.any():
        print(f"[readers] dropping {dup.sum()} duplicate (scene, frame, track) rows")
        df = df[~dup]
    return df.sort_values(["scene_id", "track_id", "frame"]).reset_index(drop=True)


# ------------------------------------------------------------- COSMOS
# harrypotter1501/cosmos-trajectory, folder split/cosmos_l20_f2p5/{train,val,test}/*.npy
# Each file: one scene window, <=20 frames, ALREADY at 2.5 Hz.
# Columns: frame_id, track_id, label (0 vehicle, 1 pedestrian), pos_x, pos_y (pixels).
COSMOS_TYPE_MAP = {0: "vehicle", 1: "pedestrian"}


def _load_cosmos_npy(path):
    arr = np.load(path, allow_pickle=False)
    if arr.dtype.names:                                   # structured array
        names = {n.lower(): n for n in arr.dtype.names}
        cols = ["frame_id", "track_id", "label", "pos_x", "pos_y"]
        missing = [c for c in cols if c not in names]
        if missing:
            raise KeyError(f"{path}: missing fields {missing}")
        return np.stack([np.asarray(arr[names[c]], dtype=np.float64) for c in cols], 1)
    if arr.ndim != 2 or arr.shape[1] < 5:
        raise ValueError(f"{path}: unexpected shape {arr.shape}")
    return arr[:, :5].astype(np.float64)


def read_cosmos(root: str) -> pd.DataFrame:
    """
    root = .../split/cosmos_l20_f2p5  (contains train/ val/ test/)

    Returns the canonical schema plus a `split` column carrying the
    PROVIDER'S split, which preprocess() uses instead of re-splitting.
    frame_id is re-indexed 0..n-1 within each file: files are already at
    2.5 Hz, so no further resampling may happen.
    """
    root = Path(root)
    frames, n_files, n_bad = [], 0, 0
    for split in ("train", "val", "test"):
        files = sorted((root / split).glob("*.npy"))
        if not files:
            print(f"[cosmos] warning: no files in {root / split}")
        for f in files:
            n_files += 1
            try:
                a = _load_cosmos_npy(f)
            except (KeyError, ValueError) as e:
                n_bad += 1
                print(f"[cosmos] skip {e}")
                continue
            fr = a[:, 0]
            uniq = np.unique(fr)
            df = pd.DataFrame({
                "scene_id": f"{split}/{f.stem}",
                "frame": np.searchsorted(uniq, fr),
                "track_id": a[:, 1].astype(np.int64),
                "x": a[:, 3], "y": a[:, 4],
                "type": pd.Series(a[:, 2].astype(np.int64)).map(COSMOS_TYPE_MAP).to_numpy(),
                "split": split,
            })
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no COSMOS .npy files under {root}/{{train,val,test}}")
    out = pd.concat(frames, ignore_index=True)
    unk = out["type"].isna()
    if unk.any():
        print(f"[cosmos] dropping {unk.sum()} rows with labels outside {COSMOS_TYPE_MAP}")
        out = out[~unk]
    print(f"[cosmos] {n_files} files read ({n_bad} skipped), "
          f"{out.groupby('split')['scene_id'].nunique().to_dict()} scenes per split")
    return _validate(out)


# --------------------------------------------------------------- SinD
# Xu et al., ITSC 2022. Per recording folder: vehicle and pedestrian tracks in
# SEPARATE csv files (e.g. Veh_smoothed_tracks.csv, Ped_smoothed_tracks.csv),
# positions in metres, agent_type in {car, truck, bus, motorcycle, bicycle,
# tricycle, pedestrian}. Column names are matched case-insensitively and the
# frame rate is inferred from timestamp_ms, so small release differences are tolerated.
SIND_TYPE_MAP = {
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle",
    "bicycle": "cyclist", "motorcycle": "cyclist", "tricycle": "cyclist",   # two/three-wheelers
    "pedestrian": "pedestrian",
}


def _pick(cols, *names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def read_sind(root: str, type_map: dict | None = None) -> pd.DataFrame:
    """
    root contains one folder per recording, each holding *track*.csv files.
    Track ids of the vehicle and pedestrian files live in separate id spaces,
    so they are made unique per file. Returns the canonical schema; the
    detected frame rate is printed and must match --source-fps.
    """
    tmap = {**SIND_TYPE_MAP, **(type_map or {})}
    root = Path(root)
    files = sorted(f for f in root.rglob("*.csv") if "track" in f.name.lower()
                   and "meta" not in f.name.lower())
    if not files:
        raise FileNotFoundError(f"no *track*.csv files under {root}")

    frames, rates, offset = [], [], 0
    for f in files:
        df = pd.read_csv(f)
        c_tid = _pick(df.columns, "track_id", "trackid", "id")
        c_frm = _pick(df.columns, "frame_id", "frame", "frameid")
        c_x, c_y = _pick(df.columns, "x"), _pick(df.columns, "y")
        c_typ = _pick(df.columns, "agent_type", "class", "type")
        c_ts = _pick(df.columns, "timestamp_ms", "timestamp")
        missing = [n for n, c in [("track_id", c_tid), ("frame_id", c_frm), ("x", c_x),
                                  ("y", c_y), ("agent_type", c_typ)] if c is None]
        if missing:
            print(f"[sind] skip {f.name}: no columns {missing} (has {list(df.columns)[:12]})")
            continue
        if c_ts is not None:
            d = (df.sort_values([c_tid, c_frm]).groupby(c_tid)[c_ts].diff().dropna())
            d = d[d > 0]
            if len(d):
                rates.append(1000.0 / float(d.median()))
        # ids can be text (pedestrians are "P0", "P1", ...): renumber per file,
        # offset so vehicle and pedestrian ids can never collide
        codes, uniq = pd.factorize(df[c_tid].astype(str).str.strip(), sort=True)
        track = codes.astype(np.int64) + offset
        offset += len(uniq)
        frames.append(pd.DataFrame({
            "scene_id": f.parent.relative_to(root).as_posix() or f.parent.name,
            "frame": df[c_frm].astype(np.int64),
            "track_id": track,
            "x": df[c_x].astype(float), "y": df[c_y].astype(float),
            "type": df[c_typ].astype(str).str.strip().str.lower().map(tmap),
        }))
    if not frames:
        raise ValueError(f"no readable SinD track files under {root}")
    out = pd.concat(frames, ignore_index=True)
    bad = out["type"].isna()
    if bad.any():
        print(f"[sind] dropping {bad.sum()} rows with unmapped agent_type")
        out = out[~bad]
    if rates:
        print(f"[sind] detected frame rate ~{np.median(rates):.2f} Hz "
              f"(from timestamp_ms); --source-fps must match")
    print(f"[sind] {len(files)} track files, {out['scene_id'].nunique()} recordings, "
          f"types {out['type'].value_counts().to_dict()}")
    return _validate(out)
