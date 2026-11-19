"""
Per-agent-type accuracy for every model: internal arms (runs/), single-output SaG
(runs_k1/), HEAT and Trajectron++ (runs_ext/, corrected best-of-6). Mean +/- sd over seeds.
"""
import csv
import json
from pathlib import Path

from .stats import mean_sd

LABEL = {"sag": "SaG (ours)", "sag_k1": "SaG single-output", "heat": "HEAT", "trajectron": "Trajectron++"}


def _rows_internal(root, ds, arm, tag):
    out = []
    for p in sorted(Path(root, ds, arm).glob("seed*/record.json")):
        r = json.loads(p.read_text())
        out.append({t: r["test_with"].get(t, {}) for t in r["type_names"]} | {"overall": r["test_with"]["overall"]})
    return out


def _rows_external(runs_ext, ds, m):
    out = []
    for p in sorted(Path(runs_ext, ds, m).glob("seed*/record.json")):
        r = json.loads(p.read_text())
        blk = r["test"]
        if m == "trajectron":
            if r.get("best_of_6_version") != 2:
                continue
            k, blk = min(r["best_of_6"].items(), key=lambda kv: kv[1]["overall"]["minADE"])
        out.append({t: blk.get(t, {}) for t in r["type_names"]} | {"overall": blk["overall"]})
    return out


def run(runs="runs", runs_k1="runs_k1", runs_ext="runs_ext", datasets=("sind", "cosmos", "sdd"),
        arms=("sag", "edgetyped", "nodetyped", "typefeat", "shared", "pairwise", "fixed", "none"),
        out=None):
    out_dir = Path(out or Path(runs, "_report"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = []
    for ds in datasets:
        models = {a: _rows_internal(runs, ds, a, a) for a in arms}
        if runs_k1:
            models["sag_k1"] = _rows_internal(runs_k1, ds, "sag", "sag_k1")
        for m in ("heat", "trajectron"):
            models[m] = _rows_external(runs_ext, ds, m)
        models = {k: v for k, v in models.items() if v}
        types = [t for t in next(iter(models.values()))[0] if t != "overall"]
        for metric in ("ADE1", "minADE"):
            print(f"\n{'=' * 96}\nPER-TYPE {metric} -- {ds.upper()}  (mean +/- sd over seeds; n = scored agents)\n{'=' * 96}")
            n = {t: next(iter(models.values()))[0][t].get("n", 0) for t in types}
            print(f"{'model':<22}" + "".join(f"{t + ' (n=' + str(n[t]) + ')':>24}" for t in types) + f"{'overall':>18}")
            for m, rs in models.items():
                cells = []
                for t in types + ["overall"]:
                    vals = [r[t][metric] for r in rs if r[t].get(metric) is not None and r[t].get("n", 1) > 0]
                    single = m in ("sag_k1", "heat")
                    if metric == "minADE" and single:
                        cells.append(f"{'--':>18}" if t == "overall" else f"{'--':>24}")
                        continue
                    mu, sd = mean_sd(vals)
                    txt = f"{mu:.3f}+/-{sd:.3f}"
                    cells.append(f"{txt:>18}" if t == "overall" else f"{txt:>24}")
                    rows_csv.append([ds, metric, m, t, len(vals), mu, sd, n.get(t, "")])
                print(f"{LABEL.get(m, m):<22}" + "".join(cells))
    with open(out_dir / "per_type.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "metric", "model", "type", "seeds", "mean", "sd", "n_agents"])
        w.writerows(rows_csv)
    print(f"\nWritten to {out_dir / 'per_type.csv'}")
