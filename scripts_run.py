"""
Step 2 -- train every (arm, seed). Resumable: finished runs are skipped.

    python scripts_run.py --data data/processed/sdd --dataset sdd \
        --arms sag shared fixed pairwise edgetyped nodetyped typefeat none --seeds 0 1 2 3 4
"""
import argparse
from pathlib import Path
from tsi.config import Config
from tsi.train import run

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="processed dir (contains data_config.json)")
ap.add_argument("--dataset", required=True, help="name used for the runs/ folder")
ap.add_argument("--arms", nargs="+",
                default=["sag", "shared", "fixed", "pairwise", "edgetyped", "nodetyped", "typefeat", "none"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--max-epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--min-epochs", type=int, default=15)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--out", default="runs")
ap.add_argument("--topk", type=int, default=None,
                help="nearest neighbours attended per agent (default: from data_config, 8)")
ap.add_argument("--n-modes", type=int, default=None,
                help="number of predicted modes (default: from data_config, 6); 1 = deterministic")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()

base = Config.from_json(Path(a.data) / "data_config.json")
for arm in a.arms:
    for seed in a.seeds:
        rec = Path(a.out) / a.dataset / arm / f"seed{seed}" / "record.json"
        if rec.exists():
            print(f"skip (done): {rec}")
            continue
        cfg = Config(**{**base.__dict__, "dataset": a.dataset, "processed_path": a.data,
                        "arm": arm, "seed": seed, "epochs": a.max_epochs,
                        "patience": a.patience, "min_epochs": a.min_epochs,
                        "batch_size": a.batch_size, "out_dir": a.out, "device": a.device,
                        **({"n_modes": a.n_modes} if a.n_modes else {}),
                        **({"topk_neighbors": a.topk} if a.topk else {})})
        r = run(cfg)
        o = r["test_with"]["overall"]
        print(f"==> {a.dataset}/{arm}/seed{seed}: minADE={o['minADE']:.3f} "
              f"ADE1={o['ADE1']:.3f} alpha={r['alpha']}")
