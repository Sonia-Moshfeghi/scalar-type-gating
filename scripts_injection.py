"""
Option B readout: effective interaction injection per type vs each model's own reliance.
Loads every trained sag / pairwise / edgetyped / nodetyped model and runs its test split once.

    python scripts_injection.py --runs runs --datasets sind cosmos sdd
"""
import argparse
from tsi.injection import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
a = ap.parse_args()
run(a.runs, tuple(a.datasets))
