"""
Diagnostic: SaG's most-probable-mode vs mixture-mean single-trajectory error, next to HEAT.
Runs on the CPU by default (does not disturb training on the GPU).

    python scripts_mixture.py --datasets sind cosmos sdd
"""
import argparse
from tsi.mixture_eval import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--arms", nargs="+", default=["sag", "edgetyped"])
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
run(a.runs, a.runs_ext, tuple(a.datasets), tuple(a.arms), a.device)
