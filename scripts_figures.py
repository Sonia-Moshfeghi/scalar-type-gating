"""
Qualitative trajectory figures: SaG vs edge-typed vs no interaction, on randomly drawn
dense test scenes (selection rule printed and saved next to each figure).

    python scripts_figures.py --runs runs --datasets sind cosmos sdd
"""
import argparse
from tsi.qualitative import make_figure

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--datasets", nargs="+", default=["sind", "cosmos", "sdd"])
ap.add_argument("--seed", type=int, default=0, help="training seed of the models shown")
ap.add_argument("--scenes", type=int, default=4)
ap.add_argument("--pick-seed", type=int, default=7, help="random seed for scene selection")
ap.add_argument("--all-predictions", action="store_true", help="also draw neighbours' predictions")
ap.add_argument("--fit-neighbours", type=int, default=0,
                help="0 (default): view centred on the focal agent at ~2x its extent; "
                     "k > 0: crop fitted to the focal agent and its k nearest neighbours")
a = ap.parse_args()
for ds in a.datasets:
    make_figure(a.runs, ds, seed=a.seed, n_scenes=a.scenes, pick_seed=a.pick_seed,
                fit_neighbours=a.fit_neighbours, all_predictions=a.all_predictions)
