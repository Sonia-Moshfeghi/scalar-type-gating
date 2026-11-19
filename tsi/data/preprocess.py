"""
Canonical DataFrame -> windowed scene samples on disk.

Pipeline
  1. scale units, resample to target_hz on a fixed global frame grid
  2. split scenes into train/val/test with a FIXED split_seed
     (the split never changes across model seeds -- otherwise seed
      variance is confounded with split variance)
  3. per scene: dense [tracks, time, 2] array, slide windows of t_obs+t_pred
  4. per window keep agents present at the current step with enough history,
     cap to max_agents nearest the window centre
  5. save one .pt file per split

A sample is a dict:
    pos   float32 [N, T, 2]   NaN where invalid
    valid bool    [N, T]
    type  int64   [N]
    scene str
    t0    int     window start (resampled steps)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .readers import read_sdd, read_generic, read_cosmos, read_sind


def load_raw(cfg, type_map=None) -> pd.DataFrame:
    if cfg.dataset == "sdd":
        return read_sdd(cfg.raw_path)
    if cfg.dataset == "generic":
        return read_generic(cfg.raw_path, type_map=type_map)
    if cfg.dataset == "cosmos":
        return read_cosmos(cfg.raw_path)
    if cfg.dataset == "sind":
        return read_sind(cfg.raw_path, type_map=type_map)
    raise ValueError(f"unknown dataset {cfg.dataset}")


def resample(df: pd.DataFrame, cfg) -> pd.DataFrame:
    # COSMOS files are already at 2.5 Hz with frames re-indexed 0..n-1
    step = 1 if cfg.dataset == "cosmos" else int(round(cfg.source_fps / cfg.target_hz))
    if step < 1:
        raise ValueError("target_hz must not exceed source_fps")
    df = df[df["frame"] % step == 0].copy()
    df["t"] = df["frame"] // step
    df["x"] = df["x"] * cfg.unit_scale
    df["y"] = df["y"] * cfg.unit_scale
    return df


def time_split(df, cfg):
    """
    Cut every recording into three contiguous time blocks (train, val, test).
    Each block becomes its own pseudo-scene, so no window spans two blocks and
    no future frame of a training window appears in validation or test.
    """
    parts = []
    for sc, g in df.groupby("scene_id", sort=False):
        t0, t1 = g["t"].min(), g["t"].max()
        span = t1 - t0 + 1
        b1 = t0 + int(round(cfg.split[0] * span))
        b2 = b1 + int(round(cfg.split[1] * span))
        for name, lo, hi in (("train", t0, b1), ("val", b1, b2), ("test", b2, t1 + 1)):
            blk = g[(g["t"] >= lo) & (g["t"] < hi)].copy()
            blk["scene_id"] = f"{sc}#{name}"
            blk["split"] = name
            parts.append(blk)
    return pd.concat(parts, ignore_index=True)


def split_scenes(scenes, cfg):
    scenes = sorted(scenes)
    rng = np.random.default_rng(cfg.split_seed)
    rng.shuffle(scenes)
    n = len(scenes)
    n_tr = int(round(cfg.split[0] * n))
    n_va = int(round(cfg.split[1] * n))
    if n >= 3:                      # guarantee every split is non-empty
        n_tr = min(max(n_tr, 1), n - 2)
        n_va = min(max(n_va, 1), n - n_tr - 1)
    return {
        "train": scenes[:n_tr],
        "val": scenes[n_tr:n_tr + n_va],
        "test": scenes[n_tr + n_va:],
    }


def scene_windows(sdf: pd.DataFrame, cfg, type_to_id: dict):
    """Yield window samples for one scene."""
    T = cfg.t_obs + cfg.t_pred
    tracks = sdf["track_id"].unique()
    t_min, t_max = int(sdf["t"].min()), int(sdf["t"].max())
    n_t = t_max - t_min + 1
    if n_t < T:
        return

    tid = {k: i for i, k in enumerate(tracks)}
    dense = np.full((len(tracks), n_t, 2), np.nan, dtype=np.float32)
    ti = sdf["track_id"].map(tid).to_numpy()
    tt = (sdf["t"].to_numpy() - t_min)
    dense[ti, tt, 0] = sdf["x"].to_numpy()
    dense[ti, tt, 1] = sdf["y"].to_numpy()

    # a track's type is its most frequent label
    track_type = (sdf.groupby("track_id")["type"]
                  .agg(lambda s: s.value_counts().index[0]))
    types = np.array([type_to_id[track_type[k]] for k in tracks], dtype=np.int64)

    cur = cfg.t_obs - 1
    for s in range(0, n_t - T + 1, cfg.window_stride):
        w = dense[:, s:s + T]                                # [K, T, 2]
        valid = ~np.isnan(w[..., 0])
        present = valid[:, cur]
        enough = valid[:, :cfg.t_obs].sum(1) >= cfg.min_obs_points
        keep = np.where(present & enough)[0]
        if len(keep) == 0:
            continue
        # need at least one agent with a complete future to score
        if not valid[keep][:, cfg.t_obs:].all(1).any():
            continue

        if len(keep) > cfg.max_agents:
            p = w[keep, cur]
            d = np.linalg.norm(p - p.mean(0, keepdims=True), axis=1)
            keep = keep[np.argsort(d)[:cfg.max_agents]]

        yield {
            "pos": torch.from_numpy(w[keep].copy()),
            "valid": torch.from_numpy(valid[keep].copy()),
            "type": torch.from_numpy(types[keep].copy()),
            "scene": str(sdf["scene_id"].iloc[0]),
            "t0": int(s + t_min),
        }


def preprocess(cfg, type_map=None, verbose=True):
    df = resample(load_raw(cfg, type_map), cfg)
    type_to_id = {n: i for i, n in enumerate(cfg.type_names)}
    unknown = set(df["type"].unique()) - set(type_to_id)
    if unknown:
        raise ValueError(f"types {unknown} not in cfg.type_names {cfg.type_names}")

    mode = cfg.split_mode
    if mode == "auto":
        mode = "time" if df["scene_id"].nunique() < 3 else "scene"
    provider = "split" in df.columns
    if mode == "time" and not provider:
        df = time_split(df, cfg)
        print("[preprocess] too few recordings for a scene split: using contiguous "
              "TIME blocks per recording (train | val | test, no window crosses a boundary)")
    if "split" in df.columns:                      # provider split (COSMOS) or time blocks
        splits = {k: sorted(df.loc[df["split"] == k, "scene_id"].unique().tolist())
                  for k in ("train", "val", "test")}
        if provider:
            print("[preprocess] using the dataset's own train/val/test split")
    else:
        splits = split_scenes(df["scene_id"].unique().tolist(), cfg)
    out = Path(cfg.processed_path)
    out.mkdir(parents=True, exist_ok=True)

    stats = {}
    coord_scale = None
    groups = {k: g for k, g in df.groupby("scene_id", sort=False)}   # one pass, not O(scenes x rows)
    for name in ("train", "val", "test"):                 # train first: sets coord_scale
        scene_list = splits[name]
        samples = []
        for sc in scene_list:
            samples.extend(scene_windows(groups[sc], cfg, type_to_id))
        if name == "train":
            coord_scale = _step_scale(samples)
        torch.save({"samples": samples, "scenes": scene_list,
                    "type_names": list(cfg.type_names),
                    "coord_scale": coord_scale}, out / f"{name}.pt")
        n_agents = sum(len(x["type"]) for x in samples)
        per_type = np.bincount(
            np.concatenate([x["type"].numpy() for x in samples]) if samples
            else np.zeros(0, int), minlength=cfg.n_types)
        stats[name] = {"scenes": len(scene_list), "windows": len(samples),
                       "agents": int(n_agents),
                       "per_type": dict(zip(cfg.type_names, per_type.tolist()))}
    stats["coord_scale"] = coord_scale
    if verbose:
        for k, v in stats.items():
            print(f"[preprocess] {k:<5} {v}")
    return stats


def _step_scale(samples) -> float:
    """
    Mean per-step displacement over the TRAIN split, used to normalise all
    network inputs/outputs to O(1). Computed on train only (no leakage) and
    reused unchanged for val/test.
    """
    steps = []
    for s in samples:
        p, v = s["pos"], s["valid"]
        d = (p[:, 1:] - p[:, :-1]).norm(dim=-1)
        ok = v[:, 1:] & v[:, :-1]
        if ok.any():
            steps.append(d[ok])
    if not steps:
        return 1.0
    m = float(torch.cat(steps).mean())
    return m if m > 1e-6 else 1.0
