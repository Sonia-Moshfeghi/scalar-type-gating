"""
Performance by traffic density (counterpart of GCRFormer's Fig. 4, with seeds and CIs).

Density of a scored agent = number of OTHER agents present in its scene window
at the current time step. Bins are the test-set tertiles of that count, computed
once per dataset from the data alone, so every arm is scored on identical bins.

For each dataset:
  - every arm, every seed: mean minADE / ADE1 per bin
  - paired by seed, SaG minus {none, edgetyped, nodetyped} per bin, 95% CI
  - trend: does the gap change from the low to the high bin?
    (per-seed gap_high - gap_low, 95% CI, Holm over the trend family)
Only scored, non-stationary agents are used, as in the headline metrics.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data.dataset import make_loader, load_coord_scale
from .model.tsi import TSI
from .losses import agent_metrics
from .stats import one_sample, holm

BINS = ("low", "medium", "high")
COMPARE = ("none", "edgetyped", "nodetyped")


def _to(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _counts(batch):
    """Other agents in the window, per agent: [B, N]."""
    n = batch["agent_mask"].sum(1, keepdim=True) - 1
    return n.expand_as(batch["agent_mask"])


def density_edges(cfg):
    """Tertile edges of the per-agent density on the test split."""
    vals = []
    for batch in make_loader(cfg, "test", shuffle=False):
        keep = batch["target"] & ~batch["stationary"]
        vals.append(_counts(batch)[keep])
    v = torch.cat(vals).numpy()
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    if q2 <= q1:                       # heavy ties: fall back to a split at the median
        q2 = q1 + 1
    return float(q1), float(q2)


def _bin(c, q1, q2):
    return torch.where(c <= q1, 0, torch.where(c <= q2, 1, 2))


@torch.no_grad()
def eval_by_density(model, cfg, q1, q2):
    model.eval()
    model.inter_scale = 1.0
    sums = np.zeros((3, 2))
    n = np.zeros(3)
    for batch in make_loader(cfg, "test", shuffle=False):
        b = _to(batch, cfg.device)
        out = model(b)
        m = agent_metrics(out, b, model.coord_scale)
        tgt = b["target"]
        cnt = _counts(b)[tgt].cpu()
        keep = ~m["stationary"]
        bins = _bin(cnt, q1, q2)[keep]
        ade, ade1 = m["minADE"][keep].numpy(), m["ADE1"][keep].numpy()
        for k in range(3):
            sel = (bins == k).numpy()
            sums[k, 0] += ade[sel].sum()
            sums[k, 1] += ade1[sel].sum()
            n[k] += sel.sum()
    means = sums / np.maximum(n, 1)[:, None]
    return {BINS[k]: {"minADE": float(means[k, 0]), "ADE1": float(means[k, 1]), "n": int(n[k])}
            for k in range(3)}


def run(root="runs", datasets=("sind", "cosmos", "sdd"), device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for ds in datasets:
        arm_dirs = sorted(p for p in Path(root, ds).iterdir() if p.is_dir() and not p.name.startswith("_"))
        if not arm_dirs:
            continue
        first = next(arm_dirs[0].glob("seed*"))
        cfg0 = Config.from_json(first / "config.json")
        cfg0.device = device
        q1, q2 = density_edges(cfg0)
        print(f"[{ds}] density tertile edges: <= {q1:g} | <= {q2:g} | > {q2:g} other agents", flush=True)
        per = {}
        for ad in arm_dirs:
            for sd in sorted(ad.glob("seed*")):
                if not (sd / "best.pt").exists():
                    continue
                cfg = Config.from_json(sd / "config.json")
                cfg.device = device
                model = TSI(cfg, load_coord_scale(cfg.processed_path)).to(device)
                model.load_state_dict(torch.load(sd / "best.pt", map_location=device, weights_only=True))
                seed = int(sd.name.replace("seed", ""))
                per.setdefault(ad.name, {})[seed] = eval_by_density(model, cfg, q1, q2)
            print(f"  {ds}/{ad.name}: {len(per.get(ad.name, {}))} seeds", flush=True)
        results[ds] = {"edges": [q1, q2], "per_seed": per}

    summary = _summarize(results)
    _print(summary)
    out = Path(root, "_report")
    out.mkdir(parents=True, exist_ok=True)
    (out / "density.json").write_text(json.dumps({"results": results, "summary": summary}, indent=2))
    _csv(out / "density.csv", summary)
    print(f"\nWritten to {out / 'density.json'} and density.csv")
    return summary


def _summarize(results):
    summary, trend_family = {}, []
    for ds, r in results.items():
        per = r["per_seed"]
        s = {"edges": r["edges"], "arms": {}, "gaps": {}, "trend": {}}
        for arm, seeds in per.items():
            s["arms"][arm] = {b: {m: one_sample([v[b][m] for v in seeds.values()])["mean"]
                                  for m in ("minADE", "ADE1")} | {"n": next(iter(seeds.values()))[b]["n"]}
                              for b in BINS}
        if "sag" in per:
            for other in COMPARE:
                if other not in per:
                    continue
                common = sorted(set(per["sag"]) & set(per[other]))
                for m in ("minADE", "ADE1"):
                    gaps = {b: [per["sag"][sd][b][m] - per[other][sd][b][m] for sd in common] for b in BINS}
                    s["gaps"][f"{other}:{m}"] = {}
                    for b in BINS:
                        st = one_sample(gaps[b])
                        base = np.mean([per[other][sd][b][m] for sd in common])
                        s["gaps"][f"{other}:{m}"][b] = {**st, "rel_pct": 100 * st["mean"] / base}
                    tr = one_sample([h - l for h, l in zip(gaps["high"], gaps["low"])])
                    s["trend"][f"{other}:{m}"] = tr
                    trend_family.append((ds, f"{other}:{m}", tr))
        summary[ds] = s
    for (ds, key, tr), padj in zip(trend_family, holm([t["p"] for _, _, t in trend_family])):
        summary[ds]["trend"][key]["p_holm"] = padj
    return summary


def _print(summary):
    for ds, s in summary.items():
        q1, q2 = s["edges"]
        print(f"\n{'=' * 92}\nDENSITY -- {ds.upper()}   bins: low <= {q1:g} < medium <= {q2:g} < high "
              f"(other agents in scene)\n{'=' * 92}")
        print(f"{'arm':<11}" + "".join(f"{b + ' ADE1':>16}" for b in BINS) + "".join(f"{'n ' + b:>10}" for b in BINS))
        for arm, a in sorted(s["arms"].items()):
            print(f"{arm:<11}" + "".join(f"{a[b]['ADE1']:>16.3f}" for b in BINS)
                  + "".join(f"{a[b]['n']:>10}" for b in BINS))
        if s["gaps"]:
            print("\n  SaG minus arm, per bin (95% CI); negative = SaG better.  trend = (high gap) - (low gap)")
            for key, g in s["gaps"].items():
                cells = "  ".join(f"{b}: {g[b]['mean']:+.3f} [{g[b]['ci'][0]:+.3f},{g[b]['ci'][1]:+.3f}]"
                                  for b in BINS)
                tr = s["trend"][key]
                tag = "changes with density" if tr["p_holm"] < .05 else "no detectable trend"
                print(f"    vs {key:<18}  {cells}\n      trend {tr['mean']:+.3f} "
                      f"[{tr['ci'][0]:+.3f},{tr['ci'][1]:+.3f}]  p_holm={tr['p_holm']:.4f}  {tag}")


def _csv(path, summary):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "arm", "bin", "minADE", "ADE1", "n", "edge_q1", "edge_q2"])
        for ds, s in summary.items():
            for arm, a in s["arms"].items():
                for b in BINS:
                    w.writerow([ds, arm, b, a[b]["minADE"], a[b]["ADE1"], a[b]["n"], *s["edges"]])
