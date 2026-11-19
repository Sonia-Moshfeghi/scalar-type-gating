"""
Controlled runtime benchmark for all models (fresh weights; no checkpoints needed).
Run with NOTHING else on the GPU and the computer awake.

    python scripts_benchmark.py --datasets sind cosmos sdd
"""
import argparse
from tsi.benchmark import run, ARMS

ap = argparse.ArgumentParser()
ap.add_argument("--processed", default="data/processed")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--windows", type=int, default=200, help="test windows timed per model")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--train-steps", type=int, default=30)
ap.add_argument("--arms", nargs="+", default=list(ARMS))
ap.add_argument("--skip", nargs="*", default=[], help="any of: sag_k1 heat trajectron")
ap.add_argument("--device", default=None)
ap.add_argument("--out", default="runs/_report/benchmark.json")
a = ap.parse_args()
run(a.processed, tuple(a.datasets), a.windows, a.warmup, a.train_steps, tuple(a.arms), a.device,
    a.out, tuple(a.skip))
