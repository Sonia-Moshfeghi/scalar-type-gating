"""
Performance by traffic density, for every trained model (no retraining).

    python scripts_density.py --runs runs --datasets sind cosmos sdd
"""
import argparse
from tsi.density import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
a = ap.parse_args()
run(a.runs, tuple(a.datasets))
