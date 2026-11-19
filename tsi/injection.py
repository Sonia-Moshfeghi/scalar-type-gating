"""
Option B: does the EFFECTIVE interaction signal track reliance where alpha alone does not?

For every trained model, run the test split once and record, per agent and per
interaction layer, the residual that the layer actually adds to the agent state:

    injection_i = s * gate_i * m_i          (gate_i = alpha_{a_i} for sag; 1 otherwise;
                                             pairwise beta is already inside m_i)

Two readouts per type (averaged over layers, then over scored agents):
    inj_abs = mean ||injection_i||
    inj_rel = mean ||injection_i|| / ||h_i||      (relative to the state it is added to)

Each readout is compared, seed by seed, with that model's OWN per-type reliance
(the % ADE1 increase when interaction is zeroed at test time, from record.json),
exactly as section E of the report does for alpha and the post-hoc proxies.
Agents are restricted to scored, non-stationary agents, matching the metrics.
"""
import json
import math
from pathlib import Path

import torch

from .config import Config
from .data.dataset import make_loader, load_coord_scale
from .model.tsi import TSI
from .report import _kendall, _drops
from .stats import one_sample

ARMS = ("sag", "pairwise", "edgetyped", "nodetyped")


@torch.no_grad()
def injection_readout(model, loader, device, n_types):
    """Per-type mean ||injection|| and ||injection|| / ||h||."""
    captured = []

    def pre_hook(layer, args):
        h, _e, _nbr, _types, gate_i, _beta, s = args
        layer._tsi_cache = (h.detach(), gate_i.detach(), float(s))

    def o_hook(module, inp, out):
        captured.append(out.detach())

    hooks = []
    for layer in model.interaction.layers:
        hooks.append(layer.register_forward_pre_hook(pre_hook))
        hooks.append(layer.o.register_forward_hook(o_hook))

    sums_abs = torch.zeros(n_types, dtype=torch.float64)
    sums_rel = torch.zeros(n_types, dtype=torch.float64)
    counts = torch.zeros(n_types, dtype=torch.float64)
    model.eval()
    model.inter_scale = 1.0
    try:
        for batch in loader:
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            captured.clear()
            model(b)
            keep = b["target"] & ~b["stationary"]
            a_tot = torch.zeros_like(keep, dtype=torch.float64)
            r_tot = torch.zeros_like(keep, dtype=torch.float64)
            for layer, msg in zip(model.interaction.layers, captured):
                h, gate_i, s = layer._tsi_cache
                inj = s * gate_i * msg                                  # [B, N, d]
                a = inj.norm(dim=-1).double()
                a_tot += a
                r_tot += a / h.norm(dim=-1).double().clamp_min(1e-8)
            L = len(captured)
            for t in range(n_types):
                sel = keep & (b["type"] == t)
                if sel.any():
                    sums_abs[t] += (a_tot[sel] / L).sum().cpu()
                    sums_rel[t] += (r_tot[sel] / L).sum().cpu()
                    counts[t] += sel.sum().cpu()
    finally:
        for hk in hooks:
            hk.remove()
        for layer in model.interaction.layers:
            layer.__dict__.pop("_tsi_cache", None)
    c = counts.clamp_min(1)
    return (sums_abs / c).tolist(), (sums_rel / c).tolist(), counts.tolist()


def run(root="runs", datasets=("sind", "cosmos", "sdd"), arms=ARMS, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for ds in datasets:
        out[ds] = {}
        for arm in arms:
            seed_dirs = sorted(Path(root, ds, arm).glob("seed*"))
            rows = {}
            for d in seed_dirs:
                if not (d / "record.json").exists() or not (d / "best.pt").exists():
                    continue
                rec = json.loads((d / "record.json").read_text())
                cfg = Config.from_json(d / "config.json")
                cfg.device = device
                model = TSI(cfg, load_coord_scale(cfg.processed_path)).to(device)
                model.load_state_dict(torch.load(d / "best.pt", map_location=device,
                                                 weights_only=True))
                loader = make_loader(cfg, "test", shuffle=False)
                inj_abs, inj_rel, n = injection_readout(model, loader, device, cfg.n_types)
                rows[rec["seed"]] = {"names": rec["type_names"], "inj_abs": inj_abs,
                                     "inj_rel": inj_rel, "n": n,
                                     "drops": _drops(rec, rec["type_names"]),
                                     "alpha": rec.get("alpha")}
                print(f"  {ds}/{arm}/{d.name}: done", flush=True)
            if rows:
                out[ds][arm] = rows
    summary = _summarize(out)
    _print(summary)
    p = Path(root, "_report")
    p.mkdir(parents=True, exist_ok=True)
    (p / "injection.json").write_text(json.dumps({"per_seed": out, "summary": summary},
                                                 indent=2, default=str))
    print(f"\nWritten to {p / 'injection.json'}")
    return summary


def _agreement(readout_by_seed, drops_by_seed):
    taus, exact, top = [], 0, 0
    for s, v in readout_by_seed.items():
        d = drops_by_seed[s]
        if v is None or any(math.isnan(x) for x in d):
            continue
        taus.append(_kendall(v, d))
        exact += sorted(range(len(v)), key=lambda i: -v[i]) == sorted(range(len(d)), key=lambda i: -d[i])
        top += max(range(len(v)), key=lambda i: v[i]) == max(range(len(d)), key=lambda i: d[i])
    if not taus:
        return None
    return {"tau": sum(taus) / len(taus), "exact": exact, "top": top, "n": len(taus)}


def _summarize(out):
    summary = {}
    for ds, arms in out.items():
        summary[ds] = {}
        for arm, rows in arms.items():
            names = next(iter(rows.values()))["names"]
            drops = {s: r["drops"] for s, r in rows.items()}
            entry = {"names": names,
                     "inj_abs": {t: one_sample([r["inj_abs"][i] for r in rows.values()])["mean"]
                                 for i, t in enumerate(names)},
                     "inj_rel": {t: one_sample([r["inj_rel"][i] for r in rows.values()])["mean"]
                                 for i, t in enumerate(names)},
                     "agree": {}}
            for key in ("inj_abs", "inj_rel"):
                entry["agree"][key] = _agreement({s: r[key] for s, r in rows.items()}, drops)
            if arm == "sag":
                entry["agree"]["alpha"] = _agreement({s: r["alpha"] for s, r in rows.items()}, drops)
            summary[ds][arm] = entry
    return summary


def _print(summary):
    print(f"\n{'=' * 92}\nB. EFFECTIVE INJECTION vs EACH MODEL'S OWN RELIANCE (Kendall tau over seeds)\n"
          f"   inj_abs = ||alpha * message||   inj_rel = ||alpha * message|| / ||state||\n{'=' * 92}")
    for ds, arms in summary.items():
        print(f"\n  {ds.upper()}")
        for arm, e in arms.items():
            names = e["names"]
            print(f"    {arm:<10} inj_rel by type: " +
                  "  ".join(f"{t}={e['inj_rel'][t]:.3f}" for t in names))
            for key, a in e["agree"].items():
                if a:
                    print(f"      {key:<9} tau {a['tau']:+.2f}   exact {a['exact']}/{a['n']}   "
                          f"top {a['top']}/{a['n']}")
