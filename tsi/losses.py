"""Winner-takes-all Laplace NLL + mode classification, and evaluation metrics."""
import torch
import torch.nn.functional as F

from .data.dataset import unrotate


def wta_loss(out, batch, coord_scale, cls_weight=1.0):
    """
    Regression: Laplace NLL of the best mode (by ADE in the local frame).
    Classification: cross-entropy pushing the score toward that best mode.
    Only fully-observed target agents contribute.
    """
    tgt = batch["target"]
    if not tgt.any():
        z = out["loc"].sum() * 0.0
        return z, {"reg": 0.0, "cls": 0.0}

    loc, scale, logits = out["loc"][tgt], out["scale"][tgt], out["logits"][tgt]  # [M,K,T,2]
    gt = (batch["fut"][tgt] / coord_scale)[:, None]                              # [M,1,T,2]

    ade = (loc - gt).norm(dim=-1).mean(-1)                                       # [M, K]
    best = ade.argmin(-1)
    idx = torch.arange(len(best), device=best.device)

    b = scale[idx, best]
    nll = (torch.log(2 * b) + (loc[idx, best] - gt[:, 0]).abs() / b).sum(-1).mean(-1)
    reg = nll.mean()
    cls = F.cross_entropy(logits, best)
    return reg + cls_weight * cls, {"reg": float(reg.detach()), "cls": float(cls.detach())}


@torch.no_grad()
def agent_metrics(out, batch, coord_scale):
    """
    Per-agent metrics in GLOBAL raw units for every target agent.
    minADE_K : min over modes of ADE
    minFDE_K : min over modes of FDE
    ADE_1/FDE_1 : the single most probable mode (deterministic protocol)
    Returns a dict of 1-D tensors aligned with the target agents.
    """
    tgt = batch["target"]
    loc = out["loc"] * coord_scale                                   # [B,N,K,T,2]
    th = batch["theta"][:, :, None, None].expand(loc.shape[:-1])
    glob = unrotate(loc, th) + batch["origin"][:, :, None, None]

    glob, gt = glob[tgt], batch["fut_global"][tgt][:, None]           # [M,K,T,2], [M,1,T,2]
    err = (glob - gt).norm(dim=-1)                                   # [M, K, T]
    ade_k, fde_k = err.mean(-1), err[..., -1]
    top = out["logits"][tgt].argmax(-1)
    i = torch.arange(len(top), device=top.device)

    return {
        "minADE": ade_k.min(-1).values.cpu(),
        "minFDE": fde_k.min(-1).values.cpu(),
        "ADE1": ade_k[i, top].cpu(),
        "FDE1": fde_k[i, top].cpu(),
        "type": batch["type"][tgt].cpu(),
        "stationary": batch["stationary"][tgt].cpu(),
    }
