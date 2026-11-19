"""
External baselines on our data and protocol (official code, see tsi/external/PATCHES.md).
Resumable: finished (method, dataset, seed) runs are skipped.

    python scripts_external.py --method heat       --datasets sind cosmos sdd --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts_external.py --method trajectron --datasets sind cosmos sdd --seeds 0 1 2

Results: runs_ext/<dataset>/<method>/seed<k>/record.json
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--method", required=True, choices=["heat", "trajectron"])
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--processed", default="data/processed")
ap.add_argument("--out", default="runs_ext")
ap.add_argument("--epochs", type=int, default=None, help="default: 12 (HEAT), 20 (Trajectron++)")
ap.add_argument("--aug-angles", type=int, default=8, help="Trajectron++ rotation augmentation")
ap.add_argument("--eval-every", type=int, default=2, help="Trajectron++ validation interval")
ap.add_argument("--max-nodes", type=int, default=300,
                help="HEAT: node budget per batch (dense N x N attention); lower it if GPU memory runs out")
ap.add_argument("--refit", action="store_true",
                help="re-train finished runs that have no saved model (needed for figures)")
ap.add_argument("--device", default=None)
a = ap.parse_args()

if a.method == "heat":
    from tsi.external.heat_adapter import run
else:
    from tsi.external.trajectron_adapter import run

for ds in a.datasets:
    for seed in a.seeds:
        rec = Path(a.out, ds, a.method, f"seed{seed}", "record.json")
        if rec.exists() and not (a.refit and not rec.with_name("best.pt").exists()):
            print(f"skip (done): {rec}")
            continue
        kw = dict(out_root=a.out, device=a.device)
        if a.epochs:
            kw["epochs"] = a.epochs
        if a.method == "heat":
            kw["max_nodes"] = a.max_nodes
        if a.method == "trajectron":
            kw.update(aug_angles=a.aug_angles, eval_every=a.eval_every)
        run(f"{a.processed}/{ds}", ds, seed, **kw)
