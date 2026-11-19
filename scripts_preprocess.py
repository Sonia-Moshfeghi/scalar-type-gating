"""
Step 1 -- raw data -> windowed samples.

COSMOS (native .npy, provider split kept; downloads from Hugging Face if asked):
    python scripts_preprocess.py --dataset cosmos --download --out data/processed/cosmos
    python scripts_preprocess.py --dataset cosmos --raw <.../split/cosmos_l20_f2p5> --out data/processed/cosmos

SinD (one folder per recording with vehicle/pedestrian *track*.csv files, metres, 10 Hz):
    python scripts_preprocess.py --dataset sind --raw data/raw/SinD --out data/processed/sind

SDD:
    python scripts_preprocess.py --dataset sdd --raw data/raw/sdd --out data/processed/sdd

Any other tracker output (CSV: scene_id, frame, track_id, x, y, type):
    python scripts_preprocess.py --dataset generic --raw data/raw/my_csv --out data/processed/mine \
        --types vehicle pedestrian --source-fps 30 --type-map '{"car":"vehicle","person":"pedestrian"}'
"""
import argparse
import json
import os
from tsi.config import Config
from tsi.data.preprocess import preprocess

COSMOS_REPO = "harrypotter1501/cosmos-trajectory"
COSMOS_SUB = os.path.join("split", "cosmos_l20_f2p5")


def download_cosmos() -> str:
    """All three splits. Requires `huggingface-cli login` (or notebook_login) first."""
    from huggingface_hub import snapshot_download
    base = snapshot_download(repo_id=COSMOS_REPO, repo_type="dataset",
                             allow_patterns=["split/cosmos_l20_f2p5/*/*.npy"])
    return os.path.join(base, COSMOS_SUB)


ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["cosmos", "sdd", "sind", "generic"])
ap.add_argument("--raw", default=None, help="raw data path (not needed with --download)")
ap.add_argument("--download", action="store_true", help="COSMOS only: fetch from Hugging Face")
ap.add_argument("--out", required=True)
ap.add_argument("--types", nargs="+", default=None)
ap.add_argument("--source-fps", type=float, default=None, help="default: 30 (SDD), 10 (SinD)")
ap.add_argument("--target-hz", type=float, default=2.5)
ap.add_argument("--t-obs", type=int, default=8)
ap.add_argument("--t-pred", type=int, default=12)
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--max-agents", type=int, default=64)
ap.add_argument("--unit-scale", type=float, default=1.0)
ap.add_argument("--stationary-thresh", type=float, default=None)
ap.add_argument("--miss-threshold", type=float, default=None)
ap.add_argument("--type-map", type=str, default=None, help="JSON dict raw_type -> type")
ap.add_argument("--split-mode", default="auto", choices=["auto", "scene", "time"])
a = ap.parse_args()

defaults = {  # per-dataset defaults; any explicit flag overrides
    "cosmos": {"types": ["vehicle", "pedestrian"], "stationary": 5.0, "miss": 20.0},
    "sdd": {"types": ["vehicle", "cyclist", "pedestrian"], "stationary": 5.0, "miss": 20.0},
    "sind": {"types": ["vehicle", "cyclist", "pedestrian"], "stationary": 0.5, "miss": 2.0},
    "generic": {"types": ["vehicle", "cyclist", "pedestrian"], "stationary": 0.5, "miss": 2.0},
}[a.dataset]

raw = a.raw
if a.download:
    if a.dataset != "cosmos":
        ap.error("--download is only for COSMOS")
    raw = download_cosmos()
    print(f"[download] COSMOS at {raw}")
if raw is None:
    ap.error("give --raw, or --download for COSMOS")
if a.dataset == "cosmos" and (a.t_obs + a.t_pred) > 20:
    ap.error("COSMOS windows are 20 frames: t_obs + t_pred must be <= 20")

cfg = Config(dataset=a.dataset, raw_path=raw, processed_path=a.out,
             type_names=tuple(a.types or defaults["types"]),
             source_fps=a.source_fps or {"sind": 10.0}.get(a.dataset, 30.0),
             target_hz=a.target_hz, split_mode=a.split_mode,
             t_obs=a.t_obs, t_pred=a.t_pred, window_stride=a.stride,
             max_agents=a.max_agents, unit_scale=a.unit_scale,
             stationary_thresh=a.stationary_thresh if a.stationary_thresh is not None else defaults["stationary"],
             miss_threshold=a.miss_threshold if a.miss_threshold is not None else defaults["miss"])
preprocess(cfg, type_map=json.loads(a.type_map) if a.type_map else None)
cfg.to_json(f"{a.out}/data_config.json")
print(f"[done] config -> {a.out}/data_config.json")
