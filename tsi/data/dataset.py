"""
Dataset + collate.

Each agent is expressed in its OWN frame: origin at its current (last
observed) position, x-axis along its current heading. This makes the model
translation- and rotation-invariant. Predictions are mapped back to the
global frame only for metrics.
"""
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


class WindowDataset(Dataset):
    def __init__(self, processed_path: str, split: str):
        blob = torch.load(Path(processed_path) / f"{split}.pt", weights_only=False)
        self.samples = blob["samples"]
        self.type_names = blob["type_names"]
        self.coord_scale = blob.get("coord_scale") or 1.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def load_coord_scale(processed_path: str) -> float:
    """Always read from TRAIN so val/test use the train normalisation."""
    blob = torch.load(Path(processed_path) / "train.pt", weights_only=False)
    return blob.get("coord_scale") or 1.0


def _heading(hist: torch.Tensor, valid: torch.Tensor, eps: float = 1e-3):
    """
    hist [N, t_obs, 2] (garbage where invalid), valid [N, t_obs]
    Heading from the last valid displacement; falls back to first->last
    observed displacement; 0 if the agent has not moved.
    """
    N, T, _ = hist.shape
    theta = torch.zeros(N)
    for n in range(N):
        idx = torch.nonzero(valid[n]).flatten()
        if len(idx) < 2:
            continue
        d = hist[n, idx[-1]] - hist[n, idx[-2]]
        if d.norm() < eps:
            d = hist[n, idx[-1]] - hist[n, idx[0]]
        if d.norm() >= eps:
            theta[n] = math.atan2(d[1].item(), d[0].item())
    return theta


def rotate(xy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotate xy[..., 2] by -theta (global -> local). theta broadcasts over leading dims."""
    c, s = torch.cos(theta), torch.sin(theta)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([c * x + s * y, -s * x + c * y], dim=-1)


def unrotate(xy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Inverse of rotate (local -> global)."""
    c, s = torch.cos(theta), torch.sin(theta)
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


def make_collate(t_obs: int, t_pred: int, stationary_thresh: float):
    def collate(batch):
        B = len(batch)
        N = max(len(b["type"]) for b in batch)
        T = t_obs + t_pred

        pos = torch.zeros(B, N, T, 2)
        valid = torch.zeros(B, N, T, dtype=torch.bool)
        types = torch.zeros(B, N, dtype=torch.long)
        agent_mask = torch.zeros(B, N, dtype=torch.bool)

        for b, s in enumerate(batch):
            n = len(s["type"])
            p = torch.nan_to_num(s["pos"], nan=0.0)
            pos[b, :n] = p
            valid[b, :n] = s["valid"]
            types[b, :n] = s["type"]
            agent_mask[b, :n] = True

        cur = t_obs - 1
        origin = pos[:, :, cur]                                   # [B, N, 2]
        theta = torch.zeros(B, N)
        for b in range(B):
            theta[b] = _heading(pos[b, :, :t_obs], valid[b, :, :t_obs])

        rel = pos - origin[:, :, None]                           # [B, N, T, 2]
        local = rotate(rel, theta[:, :, None])
        local = local * valid[..., None]                          # zero invalid

        hist_valid = valid[:, :, :t_obs]
        fut_valid = valid[:, :, t_obs:]
        target = agent_mask & fut_valid.all(-1)                   # scored agents

        # global velocity at the current step (for interaction geometry)
        prev_ok = hist_valid[:, :, cur - 1] if t_obs >= 2 else torch.zeros_like(agent_mask)
        vel = (pos[:, :, cur] - pos[:, :, cur - 1]) * prev_ok[..., None]

        disp = (pos[:, :, -1] - pos[:, :, cur]).norm(dim=-1)
        stationary = target & (disp < stationary_thresh)

        return {
            "hist": local[:, :, :t_obs],          # [B, N, t_obs, 2] local frame
            "hist_valid": hist_valid,             # [B, N, t_obs]
            "fut": local[:, :, t_obs:],           # [B, N, t_pred, 2] local frame
            "fut_valid": fut_valid,               # [B, N, t_pred]
            "fut_global": pos[:, :, t_obs:],      # [B, N, t_pred, 2]
            "origin": origin,                     # [B, N, 2] global
            "theta": theta,                       # [B, N]
            "vel": vel,                           # [B, N, 2] global
            "type": types,                        # [B, N]
            "agent_mask": agent_mask,             # [B, N]
            "target": target,                     # [B, N]
            "stationary": stationary,             # [B, N]
        }
    return collate


def make_loader(cfg, split: str, shuffle: bool, seed: int = 0):
    ds = WindowDataset(cfg.processed_path, split)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=shuffle,
        num_workers=cfg.num_workers, generator=g,
        collate_fn=make_collate(cfg.t_obs, cfg.t_pred, cfg.stationary_thresh),
    )
