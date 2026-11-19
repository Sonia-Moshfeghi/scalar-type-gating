"""
Cross-seed analysis.

1. mean +/- sd of every metric per arm
2. alpha per type, mean +/- sd, and ordering stability with a separation
   margin  |mean gap| / sd(gap)  per type pair  (>= 2 -> separated)
3. paired per-seed differences between arms with t-based 95% CIs
4. post-hoc per-type proxies from the edge-typed arm (contribution 2):
   do defensible proxies agree with EACH OTHER on a per-type ordering?
"""
import json
import statistics
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

# two-sided 95% t quantiles, df = 1..30
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(df):
    return _T95[df - 1] if 1 <= df <= 30 else 1.96


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    if len(xs) == 1:
        return float(xs[0]), 0.0
    return float(statistics.mean(xs)), float(statistics.stdev(xs))


def load_records(root, dataset):
    recs = []
    for p in sorted(Path(root, dataset).glob("*/seed*/record.json")):
        recs.append(json.loads(p.read_text()))
    return recs


def ordering_stability(alpha_runs, names):
    arr = np.array(alpha_runs)                               # [S, A]
    orders = [tuple(np.argsort(-r)) for r in arr]
    modal = max(set(orders), key=orders.count)
    pairs = {}
    for i, j in combinations(range(arr.shape[1]), 2):
        d = arr[:, i] - arr[:, j]
        m, sd = mean_sd(d.tolist())
        pairs[f"{names[i]}-{names[j]}"] = {
            "gap": m, "sd": sd,
            "margin": abs(m) / sd if sd > 1e-9 else float("inf"),
            "sign_consistent": bool(np.all(d > 0) or np.all(d < 0)),
        }
    return {"modal": [names[k] for k in modal],
            "fraction": orders.count(modal) / len(orders),
            "n_seeds": len(orders), "pairs": pairs}


def paired(recs_a, recs_b, metric="minADE", which="test_with"):
    A = {r["seed"]: r[which]["overall"][metric] for r in recs_a}
    B = {r["seed"]: r[which]["overall"][metric] for r in recs_b}
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 2:
        return None
    d = [A[s] - B[s] for s in seeds]
    m, sd = mean_sd(d)
    half = t95(len(d) - 1) * sd / len(d) ** 0.5
    return {"n": len(d), "diff": m, "ci95": [m - half, m + half],
            "separated": not (m - half <= 0 <= m + half)}


def aggregate(root="runs", dataset="sdd", metrics=("minADE", "minFDE", "MR", "ADE1", "FDE1")):
    recs = load_records(root, dataset)
    if not recs:
        print(f"no records under {root}/{dataset}")
        return {}
    names = recs[0]["type_names"]
    arms = sorted({r["arm"] for r in recs})
    by_arm = {a: [r for r in recs if r["arm"] == a] for a in arms}

    summary = {"dataset": dataset, "arms": {}, "paired": {}}
    for a, rs in by_arm.items():
        e = {"n_seeds": len(rs), "n_params": rs[0]["n_params"]}
        for which in ("test_with", "test_without"):
            e[which] = {m: mean_sd([r[which]["overall"].get(m) for r in rs]) for m in metrics}
            e[which + "_per_type"] = {
                t: {m: mean_sd([r[which][t].get(m) for r in rs]) for m in ("minADE", "ADE1")}
                for t in names}
        e["cv"] = {m: mean_sd([r["cv"]["overall"].get(m) for r in rs]) for m in ("ADE1", "FDE1")}
        e["ms_per_window"] = mean_sd([r["ms_per_window"] for r in rs])
        e["best_epoch"] = mean_sd([r.get("best_epoch") for r in rs])
        e["hit_max_epochs"] = sum(bool(r.get("hit_max_epochs")) for r in rs)
        runs = [r["alpha"] for r in rs if r["alpha"] is not None]
        if runs:
            cols = list(zip(*runs))
            e["alpha"] = {names[i]: mean_sd(list(cols[i])) for i in range(len(names))}
            # alpha's absolute level is not identifiable: alpha * W_o is what the
            # network uses, so scaling the message projection by c and alpha by 1/c
            # gives the same function. Only RELATIVE alpha (alpha_a / mean alpha)
            # is a well-defined measurement; orderings and margins use it.
            rel = [[x / (sum(r) / len(r)) for x in r] for r in runs]
            rcols = list(zip(*rel))
            e["alpha_rel"] = {names[i]: mean_sd(list(rcols[i])) for i in range(len(names))}
            if a != "shared":
                e["ordering"] = ordering_stability(rel, names)
        summary["arms"][a] = e

    for x, y in [("sag", "edgetyped"), ("sag", "shared"), ("sag", "fixed"),
                 ("sag", "pairwise"), ("sag", "nodetyped"), ("sag", "typefeat"),
                 ("sag", "none")]:
        if x in by_arm and y in by_arm:
            summary["paired"][f"{x}-{y}"] = {m: paired(by_arm[x], by_arm[y], m)
                                             for m in ("minADE", "ADE1")}
    if "sag" in by_arm:
        rs = by_arm["sag"]
        d = [r["test_with"]["overall"]["minADE"] - r["test_without"]["overall"]["minADE"]
             for r in rs]
        m, sd = mean_sd(d)
        half = t95(len(d) - 1) * sd / len(d) ** 0.5 if len(d) > 1 else float("nan")
        summary["interaction_effect_sag"] = {"diff": m, "ci95": [m - half, m + half]}

    out = Path(root, dataset, "_summary.json")
    out.write_text(json.dumps(summary, indent=2))
    print_summary(summary, names)
    return summary


def print_summary(s, names):
    print(f"\n{'=' * 78}\n{s['dataset'].upper()}  (mean +/- sd over seeds, test split)\n{'=' * 78}")
    print(f"{'arm':<11}{'seeds':>5}{'params':>11}   {'minADE':>19}{'minFDE':>19}{'ADE1':>19}{'MR':>9}")
    for a, e in s["arms"].items():
        w = e["test_with"]
        f = lambda k: f"{w[k][0]:.3f}+/-{w[k][1]:.3f}"
        print(f"{a:<11}{e['n_seeds']:>5}{e['n_params']:>11,}   {f('minADE'):>19}"
              f"{f('minFDE'):>19}{f('ADE1'):>19}{w['MR'][0]:>9.3f}")
    print("  best epoch (mean+/-sd): " + "  ".join(
        f"{a}={e['best_epoch'][0]:.0f}+/-{e['best_epoch'][1]:.0f}" for a, e in s["arms"].items()))
    capped = [a for a, e in s["arms"].items() if e["hit_max_epochs"]]
    if capped:
        print(f"  WARNING: still improving at the epoch cap for {capped} -- raise --max-epochs")
    anyarm = next(iter(s["arms"].values()))
    print(f"{'CV anchor':<26}{'':>18}{'':>15}{anyarm['cv']['ADE1'][0]:>9.3f}  (FDE {anyarm['cv']['FDE1'][0]:.3f})")

    for a, e in s["arms"].items():
        if "alpha" not in e:
            continue
        al = "  ".join(f"{t}={m:.3f}+/-{sd:.3f}" for t, (m, sd) in e["alpha"].items())
        rl = "  ".join(f"{t}={m:.3f}+/-{sd:.3f}" for t, (m, sd) in e["alpha_rel"].items())
        print(f"\n  alpha[{a}]      raw  {al}")
        print(f"  alpha[{a}] relative  {rl}   (alpha / mean alpha -- report this)")
        o = e.get("ordering")
        if o:
            print(f"    modal ordering {' > '.join(o['modal'])}  "
                  f"({o['fraction']:.0%} of {o['n_seeds']} seeds)")
            for p, v in o["pairs"].items():
                flag = "" if v["margin"] >= 2 else "   <-- not separated"
                print(f"    {p:<24} gap {v['gap']:+.3f} +/- {v['sd']:.3f}  margin {v['margin']:.1f}{flag}")

    if s["paired"]:
        print("\n  paired differences, 95% CI (t)")
        for k, v in s["paired"].items():
            for m, c in v.items():
                if c:
                    tag = "separated" if c["separated"] else "no separation"
                    print(f"    {k:<16}{m:<7} {c['diff']:+.3f} "
                          f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  {tag}")
    if "interaction_effect_sag" in s:
        c = s["interaction_effect_sag"]
        print(f"\n  SaG with - without interactions (minADE): {c['diff']:+.3f} "
              f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")


# ------------------------------------------------ proxy analysis (contribution 2)
@torch.no_grad()
def edgetyped_proxies(model, loader, cfg):
    """
    Per-type quantities one could defensibly extract from a trained edge-typed
    model. Weight-based proxies are Frobenius norms of the A^2 key/value blocks,
    averaged over incoming (receiver type) or outgoing (sender type) edges,
    and over layers. Activation-based proxies are the mean and max norm of the
    interaction message arriving at agents of each focal type.
    """
    assert cfg.arm == "edgetyped"
    A, names = cfg.n_types, list(cfg.type_names)
    prox = {}
    for kind in ("k", "v"):
        blocks = torch.stack([getattr(l, kind).detach().cpu()
                              for l in model.interaction.layers])     # [L, A2, d, d]
        fro = blocks.flatten(2).norm(dim=-1).mean(0).view(A, A)      # [recv, send]
        prox[f"||W{kind}||_in"] = fro.mean(1).tolist()
        prox[f"||W{kind}||_out"] = fro.mean(0).tolist()

    msgs = {t: [] for t in range(A)}
    hooks = []
    captured = []
    for l in model.interaction.layers:
        hooks.append(l.o.register_forward_hook(lambda m, i, o: captured.append(o.detach())))
    model.eval()
    for batch in loader:
        b = {k: (v.to(cfg.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        captured.clear()
        model(b)
        norm = torch.stack(captured).norm(dim=-1).mean(0)             # [B, N]
        for t in range(A):
            sel = (b["type"] == t) & b["agent_mask"]
            if sel.any():
                msgs[t].append(norm[sel].cpu())
    for h in hooks:
        h.remove()
    prox["msg_mean"] = [float(torch.cat(msgs[t]).mean()) if msgs[t] else float("nan") for t in range(A)]
    prox["msg_max"] = [float(torch.cat(msgs[t]).max()) if msgs[t] else float("nan") for t in range(A)]

    orderings = {k: [names[i] for i in np.argsort(-np.array(v))] for k, v in prox.items()}
    distinct = len({tuple(o) for o in orderings.values()})
    return {"proxies": prox, "orderings": orderings,
            "n_proxies": len(prox), "n_distinct_orderings": distinct}
