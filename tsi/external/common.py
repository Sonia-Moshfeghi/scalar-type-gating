"""
Shared layer for external baselines (HEAT, Trajectron++).

Guarantees the external methods are scored exactly like the eight internal arms:
  * the same processed windows and the same train / val / test split
  * the same scored agents: full future observed, not stationary
    (total future displacement >= Config.stationary_thresh, raw units)
  * the same metrics in the same raw units (pixels or metres):
      ADE1 / FDE1   -- the single most probable (or only) trajectory
      minADE/minFDE -- best of K (K = 6 for multimodal methods; K = 1 for HEAT)
      MR            -- minFDE > Config.miss_threshold
  * per-type breakdown with the dataset's own type names
  * a record.json per (method, seed) in runs_ext/<dataset>/<method>/seed<k>/

Inputs to the external models are expressed in normalised units (raw / coord_scale,
the mean per-step displacement of the train split, exactly as the internal arms);
predictions are mapped back to raw units before scoring.
"""
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data.dataset import load_coord_scale

DT = 0.4  # seconds per step at 2.5 Hz


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_split(processed_path, split):
    blob = torch.load(Path(processed_path) / f"{split}.pt", weights_only=False)
    return blob["samples"]


def fill_track(pos, valid):
    """
    pos [T,2] with NaN, valid [T] -> (filled [T,2], first, last).
    Interior gaps are linearly interpolated; outside [first, last] stays NaN.
    """
    idx = np.where(valid)[0]
    out = np.full_like(pos, np.nan, dtype=np.float64)
    if len(idx) == 0:
        return out, None, None
    first, last = int(idx[0]), int(idx[-1])
    t = np.arange(first, last + 1)
    for d in range(2):
        out[first:last + 1, d] = np.interp(t, idx, pos[idx, d])
    return out, first, last


def scored_mask(sample, cfg):
    """Agents scored by the internal pipeline: full future valid and not stationary."""
    v = sample["valid"].numpy()
    p = sample["pos"].numpy()
    cur = cfg.t_obs - 1
    full = v[:, cfg.t_obs:].all(1)
    disp = np.linalg.norm(np.nan_to_num(p[:, -1]) - np.nan_to_num(p[:, cur]), axis=1)
    return full & (disp >= cfg.stationary_thresh)


class Scorer:
    """Accumulates per-agent errors (raw units) and writes the standard record."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rows = []      # (type, ade1, fde1, minade, minfde)

    def add(self, type_id, pred_top, pred_all, gt):
        """pred_top [T,2], pred_all [K,T,2], gt [T,2] -- raw units, global frame."""
        e1 = np.linalg.norm(pred_top - gt, axis=-1)
        ek = np.linalg.norm(pred_all - gt[None], axis=-1)            # [K,T]
        self.rows.append((int(type_id), e1.mean(), e1[-1], ek.mean(1).min(), ek[:, -1].min()))

    def summary(self):
        names = list(self.cfg.type_names)
        arr = np.array(self.rows, dtype=float) if self.rows else np.zeros((0, 5))

        def block(m):
            if not m.any():
                return {"n": 0}
            a = arr[m]
            return {"n": int(m.sum()), "ADE1": float(a[:, 1].mean()), "FDE1": float(a[:, 2].mean()),
                    "minADE": float(a[:, 3].mean()), "minFDE": float(a[:, 4].mean()),
                    "MR": float((a[:, 4] > self.cfg.miss_threshold).mean())}

        out = {"overall": block(np.ones(len(arr), bool))}
        for t, nm in enumerate(names):
            out[nm] = block(arr[:, 0] == t) if len(arr) else {"n": 0}
        return out


def write_record(root, dataset, method, seed, cfg, test, extra):
    d = Path(root, dataset, method, f"seed{seed}")
    d.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": dataset, "method": method, "seed": seed,
           "type_names": list(cfg.type_names), "test": test, **extra}
    (d / "record.json").write_text(json.dumps(rec, indent=2, default=float))
    return rec


def knn_radius(samples, cfg, k=8, q=0.9):
    """
    Distance (normalised units) within which a scored agent typically finds its
    k nearest neighbours: the q-quantile of the k-th neighbour distance on TRAIN.
    Used for radius-based methods (Trajectron++) so they see roughly the same
    neighbour set as the top-k internal arms.
    """
    scale = load_coord_scale(cfg.processed_path)
    cur = cfg.t_obs - 1
    dists = []
    for s in samples:
        p = s["pos"][:, cur].numpy() / scale
        if len(p) <= 1:
            continue
        D = np.linalg.norm(p[:, None] - p[None], axis=-1)
        np.fill_diagonal(D, np.inf)
        kk = min(k, len(p) - 1)
        dists.append(np.sort(D, axis=1)[:, kk - 1])
    return float(np.quantile(np.concatenate(dists), q)) if dists else 10.0


def load_cfg(processed_path):
    cfg = Config.from_json(Path(processed_path) / "data_config.json")
    cfg.processed_path = str(processed_path)
    return cfg
