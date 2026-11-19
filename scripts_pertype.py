"""
Per-agent-type accuracy tables for all models.

    python scripts_pertype.py --runs runs --runs-k1 runs_k1 --runs-ext runs_ext --datasets sind cosmos sdd
"""
import argparse
from tsi.pertype import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--runs-k1", default="runs_k1")
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
a = ap.parse_args()
run(a.runs, a.runs_k1, a.runs_ext, tuple(a.datasets))
