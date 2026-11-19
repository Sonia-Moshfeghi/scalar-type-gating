"""
Final cross-dataset report (reads only record.json files; safe while training runs).

    python scripts_report.py --runs runs --datasets sind cosmos sdd

Prints sections A-D and writes CSV tables + report.json to runs/_report/.
"""
import argparse
from tsi.report import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--out", default=None)
a = ap.parse_args()
run(a.runs, tuple(a.datasets), a.out)
