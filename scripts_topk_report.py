"""
Neighbour-count sensitivity of SaG (k = 4 / 8 / 16).

    python scripts_topk_report.py --datasets sind cosmos
"""
import argparse
from tsi.topk_report import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
a = ap.parse_args()
run(a.runs, datasets=tuple(a.datasets), seeds=tuple(a.seeds))
