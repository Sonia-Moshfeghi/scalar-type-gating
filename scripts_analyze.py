"""
Step 3 -- aggregate across seeds (+ optional edge-typed proxy analysis).

    python scripts_analyze.py --runs runs --dataset sdd
    python scripts_analyze.py --runs runs --dataset sdd --proxies
"""
import argparse, json
from pathlib import Path
import torch
from tsi.config import Config
from tsi.analysis import aggregate, edgetyped_proxies
from tsi.data.dataset import make_loader, load_coord_scale
from tsi.model.tsi import TSI

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--dataset", required=True)
ap.add_argument("--proxies", action="store_true")
a = ap.parse_args()

aggregate(a.runs, a.dataset)

if a.proxies:
    print("\nEdge-typed post-hoc proxies (per seed):")
    for d in sorted(Path(a.runs, a.dataset, "edgetyped").glob("seed*")):
        cfg = Config.from_json(d / "config.json")
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
        m = TSI(cfg, load_coord_scale(cfg.processed_path)).to(cfg.device)
        m.load_state_dict(torch.load(d / "best.pt", map_location=cfg.device))
        res = edgetyped_proxies(m, make_loader(cfg, "test", shuffle=False), cfg)
        (d / "proxies.json").write_text(json.dumps(res, indent=2))
        print(f"  {d.name}: {res['n_distinct_orderings']} distinct orderings "
              f"across {res['n_proxies']} proxies")
        for k, o in res["orderings"].items():
            print(f"      {k:<14} {' > '.join(o)}")
