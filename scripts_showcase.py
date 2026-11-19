"""
Showcase figures on scene imagery: examples where SaG has the lowest error among all
compared models (internal arms + official HEAT / Trajectron++ when their models are saved).
The selection rule and the base rate are written into the caption automatically.

    python scripts_showcase.py --datasets cosmos sdd --bg-cosmos backgrounds/cosmos.png \
        --sdd-root data/raw/StanfordDroneDataset-master

SinD needs an image and a world->pixel affine "a b c d e f" (x_px = a*x + b*y + c,
y_px = d*x + e*y + f):  --bg-sind <img> --sind-affine a b c d e f
"""
import argparse
from tsi.showcase import build

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--datasets", nargs="+", default=["cosmos", "sdd"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--arms", nargs="+", default=["sag", "edgetyped", "nodetyped", "none"])
ap.add_argument("--no-external", action="store_true", help="leave official HEAT / Trajectron++ out")
ap.add_argument("--panels", type=int, default=4)
ap.add_argument("--bg-cosmos", default=None)
ap.add_argument("--sdd-root", default="data/raw/StanfordDroneDataset-master")
ap.add_argument("--bg-sind", default=None)
ap.add_argument("--sind-affine", nargs=6, type=float, default=None)
ap.add_argument("--sind-map", default=None, help="json written by scripts_sind_calib.py")
ap.add_argument("--context", type=float, default=None, help="minimum half-width of a panel, pixels")
ap.add_argument("--strict", action="store_true",
                help="also require the SaG path to be the closest in shape; mark end positions")
ap.add_argument("--device", default=None)
a = ap.parse_args()
for ds in a.datasets:
    build(a.runs, a.runs_ext, ds, seed=a.seed, arms=tuple(a.arms),
          external=() if a.no_external else ("heat", "trajectron"), n_panels=a.panels,
          device=a.device, bg_cosmos=a.bg_cosmos, sdd_root=a.sdd_root, bg_sind=a.bg_sind,
          sind_affine=a.sind_affine, context_px=a.context,
          sind_map=a.sind_map if ds == "sind" else None, strict=a.strict)
