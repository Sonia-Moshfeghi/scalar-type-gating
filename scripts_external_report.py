"""
Compare SaG (and the internal edge-typed arm) with the official HEAT and Trajectron++ runs.

    python scripts_external_report.py --runs runs --runs-ext runs_ext --datasets sind cosmos sdd
"""
import argparse
from tsi.external.report_ext import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--runs-k1", default=None,
                help="single-output SaG runs; if given, HEAT is compared against them (like-for-like)")
a = ap.parse_args()
run(a.runs, a.runs_ext, tuple(a.datasets), runs_k1=a.runs_k1)
