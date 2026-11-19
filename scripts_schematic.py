"""
Schematic qualitative figures (no scene imagery). Separate from scripts_showcase.py:
nothing existing is changed, and everything is written to runs/_report/figures_schematic/.

  python scripts_schematic.py --datasets sdd sind          # example panels
  python scripts_schematic.py --sites                      # trajectory-footprint maps of the sites

Example panels: SDD reproduces the panels of the existing image-based figure; SinD is selected
afresh with the same strict rule, so that all three intersections can take part.
Use --reselect to apply the rule afresh for every dataset.
"""
import argparse
from tsi.schematic import examples, sites

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--runs-ext", default="runs_ext")
ap.add_argument("--processed", default="data/processed")
ap.add_argument("--datasets", nargs="*", default=[])
ap.add_argument("--sites", action="store_true")
ap.add_argument("--sdd-scenes", nargs="+", default=["deathCircle/video3"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--panels", type=int, default=4)
ap.add_argument("--reselect", action="store_true")
ap.add_argument("--arms", nargs="+", default=["sag", "edgetyped", "nodetyped", "none"],
                help="models of the shared backbone to compare (sag is always the reference)")
ap.add_argument("--no-external", action="store_true", help="leave HEAT and Trajectron++ out")
ap.add_argument("--turning", type=float, default=None,
                help="only agents whose heading changes by at least this many degrees")
ap.add_argument("--tag", default="", help="suffix for the output files, so earlier figures are kept")
ap.add_argument("--out", default=None, help="default: <runs>/_report/figures_schematic")
ap.add_argument("--device", default=None)
a = ap.parse_args()
out = a.out or f"{a.runs}/_report/figures_schematic"
for ds in a.datasets:
    examples(a.runs, a.runs_ext, ds, seed=a.seed, n_panels=a.panels, device=a.device, out_dir=out,
             reselect=a.reselect or ds == "sind", arms=tuple(a.arms),
             external=() if a.no_external else ("heat", "trajectron"), turning=a.turning, tag=a.tag)
if a.sites:
    sites(a.processed, out, sdd_scenes=a.sdd_scenes)
if not a.datasets and not a.sites:
    ap.print_help()
