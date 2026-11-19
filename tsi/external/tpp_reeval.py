"""
Re-evaluate saved Trajectron++ models on the test split under two best-of-6 settings:

  sample_full      z ~ p(z|x) AND a sample from the output Gaussian at every step
                   (the authors' best-of-N evaluation; what the first records used)
  sample_z_mode    z ~ p(z|x), then the most likely trajectory for that z
                   (no per-step output noise)

and the most-likely trajectory (z mode, Gaussian mode) as a cross-check against the
stored ADE1. NOTE: the best-of-6 numbers written during training (record["test"]) and by
the first version of this script kept only ONE of the six samples (an indexing bug in our
adapter); version 2 (record["best_of_6_version"] == 2) uses all six and supersedes them. Results are added to each record.json under "best_of_6"; the original
"test" block is left untouched. The comparison report uses, for Trajectron++, the
better (lower minADE6) of the two settings per run -- the setting more favourable to
the baseline.
"""
import json
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import load_coord_scale
from .common import Scorer, load_cfg, load_split, seed_everything
from . import trajectron_adapter as T

SETTINGS = {
    "sample_full":   dict(num_samples=6, z_mode=False, gmm_mode=False, full_dist=False),
    "sample_z_mode": dict(num_samples=6, z_mode=False, gmm_mode=True, full_dist=False),
}


def _predict(model, scene, cfg, kw):
    cur = cfg.t_obs - 1
    out = model.predict(scene, np.array([cur]), cfg.t_pred, min_future_timesteps=cfg.t_pred, **kw)
    # the authors' predict returns (1, samples, T, 2) per node; keep ALL samples -> [S, T, 2]
    return {int(node.id): p[0] for node, p in out.get(cur, {}).items()}


def reeval_run(run_dir, processed_root="data/processed", device="cpu"):
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "record.json").read_text())
    cfg = load_cfg(Path(processed_root, rec["dataset"]))
    seed_everything(rec["seed"])
    scale = load_coord_scale(cfg.processed_path)
    env, meta = T.build_env(load_split(cfg.processed_path, "test"), cfg, scale,
                            rec["attention_radius"], False, 0, rec.get("standardization"))
    hp = T.hyperparams_for([t.upper() for t in cfg.type_names])
    reg = T.ModelRegistrar(None, device)
    model = T.Trajectron(reg, hp, None, device)
    model.set_environment(env)
    model.set_annealing_params()
    reg.model_dict.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))

    scorers = {k: Scorer(cfg) for k in SETTINGS}
    with torch.no_grad():
        for scene, m in zip(env.scenes, meta):
            top = _predict(model, scene, cfg, dict(num_samples=1, z_mode=True, gmm_mode=True, full_dist=False))
            samp = {k: _predict(model, scene, cfg, kw) for k, kw in SETTINGS.items()}
            for n in np.where(m["scored"])[0]:
                if n not in top:
                    continue
                gt = m["pos"][n, cfg.t_obs:]
                for k in SETTINGS:
                    if n in samp[k]:
                        scorers[k].add(m["types"][n], top[n][0] * scale, samp[k][n] * scale, gt)
    res = {k: s.summary() for k, s in scorers.items()}
    rec["best_of_6"] = res
    rec["best_of_6_version"] = 2          # v2: all six samples used (v1 kept only the first)
    (run_dir / "record.json").write_text(json.dumps(rec, indent=2, default=float))
    stored = rec["test"]["overall"]["ADE1"]
    again = res["sample_z_mode"]["overall"]["ADE1"]
    print(f"  {run_dir}: ADE1 stored {stored:.4f} / re-evaluated {again:.4f}   "
          + "   ".join(f"minADE6[{k}] {v['overall']['minADE']:.3f}" for k, v in res.items()), flush=True)
    return res


def run(runs_ext="runs_ext", datasets=("sind", "cosmos", "sdd"), processed_root="data/processed",
        device="cpu", force=False):
    for ds in datasets:
        for d in sorted(Path(runs_ext, ds, "trajectron").glob("seed*")):
            if not (d / "best.pt").exists() or not (d / "record.json").exists():
                continue
            if not force and json.loads((d / "record.json").read_text()).get("best_of_6_version") == 2:
                print(f"  skip (done): {d}")
                continue
            reeval_run(d, processed_root, device)
