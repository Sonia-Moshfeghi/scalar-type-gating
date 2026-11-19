"""Evaluation over a loader, with per-type breakdown and the CV anchor."""
import torch

from .losses import agent_metrics


def _to(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def summarize(rows, type_names, miss_threshold, exclude_stationary=True):
    cat = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}
    keep = ~cat["stationary"] if exclude_stationary else torch.ones_like(cat["stationary"])

    def block(mask):
        n = int(mask.sum())
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "minADE": float(cat["minADE"][mask].mean()),
            "minFDE": float(cat["minFDE"][mask].mean()),
            "MR": float((cat["minFDE"][mask] > miss_threshold).float().mean()),
            "ADE1": float(cat["ADE1"][mask].mean()),
            "FDE1": float(cat["FDE1"][mask].mean()),
        }

    res = {"overall": block(keep)}
    for t, name in enumerate(type_names):
        res[name] = block(keep & (cat["type"] == t))
    res["n_stationary_excluded"] = int((~keep).sum())
    return res


@torch.no_grad()
def evaluate(model, loader, cfg, interactions=True):
    model.eval()
    rows = []
    for batch in loader:
        batch = _to(batch, cfg.device)
        out = model(batch, interactions=interactions)
        rows.append(agent_metrics(out, batch, model.coord_scale))
    if not rows:
        return {}
    return summarize(rows, cfg.type_names, cfg.miss_threshold, cfg.exclude_stationary_eval)


@torch.no_grad()
def constant_velocity(loader, cfg):
    """
    CV anchor in the same units and on the same agents as the model.
    Uses the last observed displacement, extrapolated linearly.
    """
    rows = []
    for batch in loader:
        tgt = batch["target"]
        hist, hv = batch["hist"], batch["hist_valid"]
        # local frame: current position is the origin, heading is +x
        prev_ok = hv[:, :, -2]
        step = (hist[:, :, -1] - hist[:, :, -2]) * prev_ok[..., None]      # local velocity
        k = torch.arange(1, cfg.t_pred + 1, dtype=hist.dtype)[None, None, :, None]
        pred_local = step[:, :, None] * k                                  # [B,N,T,2]
        err = (pred_local - batch["fut"]).norm(dim=-1)[tgt]                # rotation-invariant
        rows.append({
            "minADE": err.mean(-1), "minFDE": err[:, -1],
            "ADE1": err.mean(-1), "FDE1": err[:, -1],
            "type": batch["type"][tgt], "stationary": batch["stationary"][tgt],
        })
    return summarize(rows, cfg.type_names, cfg.miss_threshold, cfg.exclude_stationary_eval)
