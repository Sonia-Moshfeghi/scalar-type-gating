"""
Comparison with published methods, run under the identical protocol.

Rows per dataset: constant velocity, the internal arms SaG and edge-typed (HEAT-style),
and the official HEAT and Trajectron++ runs. Metrics in raw units:
  ADE1 / FDE1     -- single trajectory (every method has one; HEAT has only this)
  minADE6/minFDE6 -- best of 6 (internal arms and Trajectron++; not HEAT, K = 1)

Tests: SaG vs each external method, Welch t-test over seeds (models are trained
independently, so seeds are not paired), Holm-corrected over this family.
"""
import csv
import json
import math
from pathlib import Path

from ..stats import mean_sd, welch, holm

INTERNAL = ("sag", "edgetyped")
EXTERNAL = ("heat", "trajectron")
LABEL = {"sag": "SaG (ours)", "sag_k1": "SaG single-output (ours)",
         "edgetyped": "edge-typed, shared backbone",
         "heat": "HEAT (official, HEAT-IR w/o map)", "trajectron": "Trajectron++ (official)"}


def _internal(runs, ds, arm):
    out = []
    for p in sorted(Path(runs, ds, arm).glob("seed*/record.json")):
        r = json.loads(p.read_text())
        o = r["test_with"]["overall"]
        out.append({"ADE1": o["ADE1"], "FDE1": o["FDE1"], "minADE": o["minADE"],
                    "minFDE": o["minFDE"], "n": o["n"], "cv": r["cv"]["overall"]})
    return out


def _external(runs_ext, ds, m):  # noqa: C901
    out = []
    for p in sorted(Path(runs_ext, ds, m).glob("seed*/record.json")):
        r = json.loads(p.read_text())
        o = r["test"]["overall"]
        row = {"ADE1": o["ADE1"], "FDE1": o["FDE1"],
               "minADE": o["minADE"] if r.get("K", 1) > 1 else None,
               "minFDE": o["minFDE"] if r.get("K", 1) > 1 else None, "n": o["n"],
               "setting": "sample_full" if r.get("K", 1) > 1 else None}
        # Trajectron++: use the best-of-6 sampling setting more favourable to the baseline.
        # Only the corrected re-evaluation (version 2) is valid for best-of-6.
        if m == "trajectron" and r.get("best_of_6_version") != 2:
            print(f"WARNING [{ds}] {p.parent.name}: no corrected best-of-6 -- run scripts_tpp_reeval.py; "
                  f"its minADE6/minFDE6 are left out")
            row.update(minADE=None, minFDE=None, setting=None)
        if r.get("best_of_6") and r.get("best_of_6_version") == 2:
            k, b = min(r["best_of_6"].items(), key=lambda kv: kv[1]["overall"]["minADE"])
            row.update(minADE=b["overall"]["minADE"], minFDE=b["overall"]["minFDE"], setting=k)
        out.append(row)
    return out


# Like-for-like pairing: deterministic HEAT vs single-output SaG (runs_k1);
# multimodal Trajectron++ vs multimodal SaG (runs).
PAIRING = {"heat": ("sag_k1", ("ADE1", "FDE1")),
           "trajectron": ("sag", ("ADE1", "FDE1", "minADE"))}


def run(runs="runs", runs_ext="runs_ext", datasets=("sind", "cosmos", "sdd"), out=None, runs_k1=None):
    table, tests = {}, []
    for ds in datasets:
        rows = {a: _internal(runs, ds, a) for a in INTERNAL}
        if runs_k1:
            k1 = _internal(runs_k1, ds, "sag")
            for r in k1:
                r["minADE"] = r["minFDE"] = None          # single output: best-of-6 undefined
            rows["sag_k1"] = k1
        rows.update({m: _external(runs_ext, ds, m) for m in EXTERNAL})
        rows = {k: v for k, v in rows.items() if v}
        if "sag" not in rows:
            continue
        ns = {k: v[0]["n"] for k, v in rows.items()}
        if len(set(ns.values())) > 1:
            print(f"WARNING [{ds}]: methods were scored on different agent counts {ns}")
        table[ds] = {"cv": rows["sag"][0]["cv"], "rows": rows}
        for m in EXTERNAL:
            if m not in rows:
                continue
            ref, metrics = PAIRING[m] if runs_k1 else ("sag", ("ADE1", "FDE1", "minADE"))
            if ref not in rows:
                continue
            for metric in metrics:
                a = [r[metric] for r in rows[ref] if r[metric] is not None]
                b = [r[metric] for r in rows[m] if r[metric] is not None]
                if len(a) >= 2 and len(b) >= 2:
                    w = welch(a, b)
                    tests.append({"dataset": ds, "vs": m, "ref": ref, "metric": metric,
                                  "diff": w["diff"], "rel_pct": 100 * w["diff"] / (sum(b) / len(b)),
                                  "ci95": w["ci"], "p": w["p"], "n_sag": len(a), "n_other": len(b)})
    for t, padj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = padj

    _print(table, tests)
    out = Path(out or Path(runs_ext, "_report"))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "external.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "seeds", "ADE1", "ADE1_sd", "FDE1", "FDE1_sd",
                    "minADE6", "minADE6_sd", "minFDE6", "minFDE6_sd", "n_agents"])
        for ds, t in table.items():
            w.writerow([ds, "constant_velocity", "", t["cv"]["ADE1"], "", t["cv"]["FDE1"], "",
                        "", "", "", "", ""])
            for m, rs in t["rows"].items():
                cells = []
                for k in ("ADE1", "FDE1", "minADE", "minFDE"):
                    vals = [r[k] for r in rs if r[k] is not None]
                    cells += list(mean_sd(vals)) if vals else ["", ""]
                w.writerow([ds, m, len(rs), *cells, rs[0]["n"]])
    (out / "external_tests.json").write_text(json.dumps(tests, indent=2))
    print(f"\nWritten to {out / 'external.csv'}")


def _fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return f"{'--':>15}"
    m, sd = mean_sd(vals)
    return f"{m:>8.3f}+/-{sd:<5.3f}"


def _print(table, tests):
    for ds, t in table.items():
        print(f"\n{'=' * 92}\nPUBLISHED METHODS, SAME PROTOCOL -- {ds.upper()}  (mean +/- sd over seeds)\n{'=' * 92}")
        print(f"{'method':<34}{'seeds':>6}{'ADE1':>16}{'FDE1':>16}{'minADE6':>16}{'minFDE6':>16}")
        print(f"{'constant velocity':<34}{'':>6}{t['cv']['ADE1']:>16.3f}{t['cv']['FDE1']:>16.3f}")
        for m, rs in t["rows"].items():
            print(f"{LABEL[m]:<34}{len(rs):>6}" + "".join(_fmt([r[k] for r in rs])
                                                     for k in ("ADE1", "FDE1", "minADE", "minFDE")))
            sets = sorted({r.get("setting") for r in rs if r.get("setting")})
            if m == "trajectron" and sets:
                print(f"{'':<40}best-of-6 sampling setting used per run: {', '.join(sets)}")
    if tests:
        print(f"\n  SaG minus published method (Welch over seeds, Holm over {len(tests)} tests); negative = SaG better")
        print("  (pairing: HEAT vs single-output SaG; Trajectron++ vs multimodal SaG)" if
              any(c.get("ref") == "sag_k1" for c in tests) else "")
        for c in tests:
            tag = ("SaG better" if c["diff"] < 0 else "SaG worse") if c["p_holm"] < .05 else "no difference"
            print(f"    {c['dataset']:<8}{c['vs']:<12}{c['metric']:<8}{c['diff']:>+9.3f} ({c['rel_pct']:+.1f}%)  "
                  f"[{c['ci95'][0]:+.3f},{c['ci95'][1]:+.3f}]  p_holm={c['p_holm']:.4f}  {tag}")
