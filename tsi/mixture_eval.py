"""
Diagnostic for the HEAT comparison: how much of the single-trajectory gap comes from
SaG being a multimodal model whose ADE1 is its most probable mode?

For each saved model (default: sag, edgetyped; every seed) on the test split:
  ADE1_top   -- most probable mode (what the tables report as ADE1)
  ADE1_mean  -- probability-weighted mean of the K modes, sum_k pi_k mu_k, i.e. the
                model's own estimate of the expected future (what a deterministic,
                ADE-trained model such as HEAT approximates)
  minADE6    -- best of the K modes
Same scored agents and units as every other table.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data.dataset import make_loader, load_coord_scale, unrotate
from .model.tsi import TSI
from .stats import mean_sd


@torch.no_grad()
def eval_model(model, cfg, device):
    sums = np.zeros(4)   # top ADE, mean ADE, top FDE, mean FDE
    n = 0
    for batch in make_loader(cfg, "test", shuffle=False):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(b)
        keep = b["target"] & ~b["stationary"]
        if not keep.any():
            continue
        loc = out["loc"] * model.coord_scale                              # [B,N,K,T,2] local
        pi = torch.softmax(out["logits"], -1)                             # [B,N,K]
        top = out["logits"].argmax(-1)
        idx = top[..., None, None, None].expand(*top.shape, 1, *loc.shape[-2:])
        top_loc = loc.gather(2, idx).squeeze(2)
        mean_loc = (pi[..., None, None] * loc).sum(2)
        th = b["theta"][..., None].expand(top_loc.shape[:-1])
        gt = b["fut_global"]
        for k, L in enumerate((top_loc, mean_loc)):
            g = unrotate(L, th) + b["origin"][:, :, None]
            e = (g - gt).norm(dim=-1)[keep]                               # [M, T]
            sums[k] += e.mean(-1).sum().item()
            sums[k + 2] += e[:, -1].sum().item()
        n += int(keep.sum())
    return {"ADE1_top": sums[0] / n, "ADE1_mean": sums[1] / n,
            "FDE1_top": sums[2] / n, "FDE1_mean": sums[3] / n, "n": n}


def run(root="runs", runs_ext="runs_ext", datasets=("sind", "cosmos", "sdd"),
        arms=("sag", "edgetyped"), device="cpu"):
    res = {}
    for ds in datasets:
        res[ds] = {}
        for arm in arms:
            rows = []
            for d in sorted(Path(root, ds, arm).glob("seed*")):
                if not (d / "best.pt").exists():
                    continue
                cfg = Config.from_json(d / "config.json")
                cfg.device = device
                m = TSI(cfg, load_coord_scale(cfg.processed_path)).to(device)
                m.load_state_dict(torch.load(d / "best.pt", map_location=device, weights_only=True))
                m.eval()
                m.inter_scale = 1.0
                rows.append(eval_model(m, cfg, device))
            res[ds][arm] = rows
            print(f"  {ds}/{arm}: {len(rows)} seeds", flush=True)
        heat = [json.loads(p.read_text())["test"]["overall"]
                for p in sorted(Path(runs_ext, ds, "heat").glob("seed*/record.json"))]
        res[ds]["heat"] = [{"ADE1": h["ADE1"], "FDE1": h["FDE1"], "n": h["n"]} for h in heat]

    print(f"\n{'=' * 84}\nSINGLE-TRAJECTORY ERROR: most probable mode vs. mixture mean (mean +/- sd over seeds)\n{'=' * 84}")
    for ds, r in res.items():
        print(f"\n  {ds.upper()}")
        print(f"    {'model':<26}{'ADE1 top mode':>18}{'ADE1 mixture mean':>20}{'FDE1 top':>14}{'FDE1 mean':>14}")
        for arm in arms:
            if not r.get(arm):
                continue
            f = lambda k: "{:.3f}+/-{:.3f}".format(*mean_sd([x[k] for x in r[arm]]))
            print(f"    {arm:<26}{f('ADE1_top'):>18}{f('ADE1_mean'):>20}{f('FDE1_top'):>14}{f('FDE1_mean'):>14}")
        if r.get("heat"):
            a, s = mean_sd([x["ADE1"] for x in r["heat"]])
            fa, fs = mean_sd([x["FDE1"] for x in r["heat"]])
            print(f"    {'HEAT (official)':<26}{'':>18}{f'{a:.3f}+/-{s:.3f}':>20}{'':>14}{f'{fa:.3f}+/-{fs:.3f}':>14}")
    out = Path(runs_ext, "_report")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mixture_mean.json").write_text(json.dumps(res, indent=2))
    print(f"\nWritten to {out / 'mixture_mean.json'}")
