"""
Three read-only checks for the manuscript. Run from the project root:

    python scripts_check.py

1. Training protocol actually used by the main runs (runs/<dataset>/<arm>/seed<k>/).
2. Per-seed results of the SinD no-interaction arm (and SaG for reference).
3. What each SinD city folder contains (one recording or several).
Nothing is written or changed.
"""
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

RUNS, RAW_SIND = Path("runs"), Path("data/raw/SinD")
KEYS = ["epochs", "patience", "min_epochs", "lr", "weight_decay", "batch_size", "dropout", "grad_clip",
        "gate_lr_mult", "warmup_interaction_epochs", "d_model", "n_heads", "n_temporal_layers",
        "n_interaction_layers", "topk_neighbors", "n_modes", "t_obs", "t_pred", "target_hz",
        "window_stride", "max_agents", "split_mode", "miss_threshold"]


def metric(d, name):
    """Find a metric in a results dict whatever the nesting (overall block first)."""
    if not isinstance(d, dict):
        return None
    if isinstance(d.get(name), (int, float)):
        return d[name]
    for k in ("overall", "all", "total"):
        if isinstance(d.get(k), dict) and isinstance(d[k].get(name), (int, float)):
            return d[k][name]
    for v in d.values():
        if isinstance(v, dict) and isinstance(v.get(name), (int, float)):
            return v[name]
    return None


print("=" * 78, "\n1. TRAINING PROTOCOL OF THE MAIN RUNS\n" + "=" * 78)
values, stops = defaultdict(Counter), defaultdict(list)
n_runs = 0
for cfg_path in sorted(RUNS.glob("*/*/seed*/config.json")):
    ds, arm = cfg_path.parts[-4], cfg_path.parts[-3]
    if ds.startswith("_"):
        continue
    cfg = json.loads(cfg_path.read_text())
    n_runs += 1
    for k in KEYS:
        values[k][json.dumps(cfg.get(k))] += 1
    rec_path = cfg_path.with_name("record.json")
    if rec_path.exists():
        rec = json.loads(rec_path.read_text())
        stops[ds].append((rec.get("stopped_epoch"), rec.get("best_epoch"), bool(rec.get("hit_max_epochs")),
                          rec.get("train_minutes")))
print(f"{n_runs} runs found under {RUNS}/\n")
for k in KEYS:
    c = values[k]
    flag = "" if len(c) == 1 else "   <-- NOT identical across runs"
    print(f"  {k:<28} " + ", ".join(f"{v} (x{n})" for v, n in c.most_common()) + flag)
print("\n  epochs actually run (stopped) and epoch of the best validation checkpoint:")
for ds, rows in stops.items():
    s = [r[0] for r in rows if r[0] is not None]
    b = [r[1] for r in rows if r[1] is not None]
    m = [r[3] for r in rows if r[3] is not None]
    if not s:
        continue
    print(f"  {ds:<8} runs {len(rows):>3} | stopped: min {min(s)}  median {st.median(s):.0f}  max {max(s)} | "
          f"best: min {min(b)}  median {st.median(b):.0f}  max {max(b)} | "
          f"reached the maximum: {sum(r[2] for r in rows)} | "
          f"stopped early: {sum(1 for x in s if x < max(int(v) for v in map(json.loads, values['epochs'])))} | "
          f"median minutes {st.median(m):.1f}" if m else "")

print("\n" + "=" * 78, "\n2. SinD, PER-SEED RESULTS (no interaction vs SaG)\n" + "=" * 78)
for arm in ("none", "sag"):
    print(f"\n  arm = {arm}")
    rows = []
    for rec_path in sorted(RUNS.glob(f"sind/{arm}/seed*/record.json"),
                           key=lambda p: int(p.parent.name.replace("seed", ""))):
        rec = json.loads(rec_path.read_text())
        key = "test_without" if arm == "none" and metric(rec.get("test_with"), "minADE") is None else "test_with"
        a, b = metric(rec.get(key), "minADE"), metric(rec.get(key), "ADE1")
        rows.append((a, b))
        print(f"    seed {rec.get('seed')}:  minADE {a:.3f}   ADE1 {b:.3f}   best epoch {rec.get('best_epoch')}   "
              f"stopped {rec.get('stopped_epoch')}")
    if len(rows) > 2:
        for i, name in enumerate(("minADE", "ADE1")):
            v = [r[i] for r in rows]
            med = st.median(v)
            out = [f"{x:.3f}" for x in v if x > 1.25 * med]
            print(f"    {name}: mean {st.mean(v):.3f}  sd {st.stdev(v):.3f}  median {med:.3f}  "
                  f"min {min(v):.3f}  max {max(v):.3f}" + (f"   seeds >25% above the median: {out}" if out else ""))

print("\n" + "=" * 78, "\n3. SinD RAW FOLDERS\n" + "=" * 78)
if not RAW_SIND.exists():
    print(f"  {RAW_SIND} not found")
else:
    try:
        import pandas as pd
    except ImportError:
        pd = None
    for city in sorted(p for p in RAW_SIND.iterdir() if p.is_dir()):
        files = sorted(f for f in city.rglob("*.csv") if "track" in f.name.lower() and "meta" not in f.name.lower())
        folders = sorted({f.parent.relative_to(RAW_SIND).as_posix() for f in files})
        print(f"\n  {city.name}: {len(files)} track file(s) in {len(folders)} folder(s)")
        for f in files:
            line = f"    {f.relative_to(RAW_SIND).as_posix()}"
            if pd is not None:
                try:
                    df = pd.read_csv(f)
                    low = {c.lower(): c for c in df.columns}
                    ts = low.get("timestamp_ms") or low.get("timestamp")
                    tid = low.get("track_id") or low.get("trackid") or low.get("id")
                    if ts:
                        line += f"   duration {(df[ts].max() - df[ts].min()) / 60000:.1f} min"
                    if tid:
                        line += f"   {df[tid].nunique()} tracks"
                except Exception as e:                      # noqa: BLE001
                    line += f"   (could not read: {e})"
            print(line)
        if len(folders) > 1:
            print("    -> several recording folders in this city")
        elif len(files) > 2:
            print("    -> more than two track files in ONE folder: check whether they are separate recordings")
