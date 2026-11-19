"""
Re-evaluate saved Trajectron++ models under two best-of-6 sampling settings (CPU by default,
so it can run while other training uses the GPU). Adds a "best_of_6" block to each record.

    python scripts_tpp_reeval.py --datasets sind
"""
import argparse
from tsi.external.tpp_reeval import run

ap = argparse.ArgumentParser()
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--processed", default="data/processed")
ap.add_argument("--device", default="cpu")
ap.add_argument("--force", action="store_true", help="re-evaluate runs already re-evaluated")
a = ap.parse_args()
run(a.runs_ext, tuple(a.datasets), a.processed, a.device, a.force)
