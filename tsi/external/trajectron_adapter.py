"""
Trajectron++ (Salzmann et al., ECCV 2020) on our data, using the authors' code
(tsi/external/trajectron_pp, compatibility patches only) and their published
pedestrian configuration ("eth_vel": single-integrator dynamics, velocity
prediction state, 7 history steps, 12-step horizon, K = 25 latent modes) with the
training procedure of their train.py (Adam lr 1e-3, exponential decay 0.9999 per
iteration, grad-value clip 1.0, batch 256, offline scene graphs, edge encoding on,
rotation augmentation).

Data adaptation (stated in the paper):
  * each processed window becomes one Trajectron++ Scene (20 steps, dt = 0.4 s);
    each agent becomes a Node over its observed span, interior gaps interpolated;
  * node types are the dataset's own (VEHICLE / CYCLIST / PEDESTRIAN); every type
    uses the published pedestrian configuration (no heading or map is available
    consistently across our datasets);
  * coordinates in normalised units (raw / coord_scale); standardisation scales are
    estimated per agent type on TRAIN (std of relative position, velocity and
    acceleration), following the authors' mixed-traffic (nuScenes) practice of
    separate scales for vehicles and pedestrians;
  * attention radius: one value for every type pair, the 90th percentile of the
    distance to the 8th nearest neighbour on TRAIN, so Trajectron++ sees roughly
    the same neighbour set as the top-8 internal arms;
  * rotation augmentation with `aug_angles` evenly spaced angles (24 in the paper's
    pedestrian preprocessing; fewer by default here to bound memory);
  * evaluation at the current step (t = 7) for our scored agents only:
    most likely trajectory (z_mode, gmm_mode) -> ADE1/FDE1,
    K = 6 samples -> minADE/minFDE, matching the internal arms' K = 6;
  * model selection: lowest validation ADE1 (most-likely trajectory), checked every
    `eval_every` epochs;
  * training length: 20 epochs, the authors' setting for their large-scale nuScenes
    experiments (their ETH/UCY runs used 100 epochs on far smaller datasets).
"""
import copy
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.dataset import load_coord_scale
from .common import (DT, Scorer, fill_track, knn_radius, load_cfg, load_split, scored_mask,
                     seed_everything, write_record)

# the authors' GMM2D does not declare arg_constraints; PyTorch warns on every call
warnings.filterwarnings("ignore", message=".*does not define `arg_constraints`.*")

TPP_DIR = str(Path(__file__).parent / "trajectron_pp")
if TPP_DIR not in sys.path:
    sys.path.insert(0, TPP_DIR)

from environment import Environment, Scene, Node, derivative_of           # noqa: E402
from model.trajectron import Trajectron                                     # noqa: E402
from model.model_registrar import ModelRegistrar                            # noqa: E402
from model.dataset import EnvironmentDataset, collate                       # noqa: E402

COLS = pd.MultiIndex.from_product([["position", "velocity", "acceleration"], ["x", "y"]])
STD = {"position": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}},
       "velocity": {"x": {"mean": 0, "std": 2}, "y": {"mean": 0, "std": 2}},
       "acceleration": {"x": {"mean": 0, "std": 1}, "y": {"mean": 0, "std": 1}}}

# published "eth_vel" configuration (experiments/pedestrians/models/eth_vel/config.json)
ETH_VEL = {
    "batch_size": 256, "grad_clip": 1.0, "learning_rate_style": "exp", "learning_rate": 0.001,
    "min_learning_rate": 1e-05, "learning_decay_rate": 0.9999,
    "prediction_horizon": 12, "minimum_history_length": 1, "maximum_history_length": 7,
    "map_encoder": {}, "k": 1, "k_eval": 25,
    "kl_min": 0.07, "kl_weight": 100.0, "kl_weight_start": 0, "kl_decay_rate": 0.99995,
    "kl_crossover": 400, "kl_sigmoid_divisor": 4,
    "rnn_kwargs": {"dropout_keep_prob": 0.75}, "MLP_dropout_keep_prob": 0.9,
    "enc_rnn_dim_edge": 32, "enc_rnn_dim_edge_influence": 32, "enc_rnn_dim_history": 32,
    "enc_rnn_dim_future": 32, "dec_rnn_dim": 128,
    "q_z_xy_MLP_dims": None, "p_z_x_MLP_dims": 32, "GMM_components": 1,
    "log_p_yt_xz_max": 6, "N": 1, "K": 25,
    "tau_init": 2.0, "tau_final": 0.05, "tau_decay_rate": 0.997,
    "use_z_logit_clipping": True, "z_logit_clip_start": 0.05, "z_logit_clip_final": 5.0,
    "z_logit_clip_crossover": 300, "z_logit_clip_divisor": 5,
    "log_histograms": False,
    # command-line defaults of train.py, plus --augment as in the published commands
    "dynamic_edges": "yes", "edge_state_combine_method": "sum",
    "edge_influence_combine_method": "attention",
    "edge_addition_filter": [0.25, 0.5, 0.75, 1.0], "edge_removal_filter": [1.0, 0.0],
    "offline_scene_graph": "yes", "incl_robot_node": False,
    "node_freq_mult_train": False, "node_freq_mult_eval": False,
    "scene_freq_mult_train": False, "scene_freq_mult_eval": False, "scene_freq_mult_viz": False,
    "edge_encoding": True, "use_map_encoding": False, "augment": True,
    "override_attention_radius": [],
}


def hyperparams_for(type_names):
    hp = copy.deepcopy(ETH_VEL)
    hp["dynamic"] = {t: {"name": "SingleIntegrator", "distribution": False, "limits": {}} for t in type_names}
    hp["state"] = {t: {"position": ["x", "y"], "velocity": ["x", "y"], "acceleration": ["x", "y"]}
                   for t in type_names}
    hp["pred_state"] = {t: {"velocity": ["x", "y"]} for t in type_names}
    return hp


def _rotate_scene(scene, angle_deg):
    """Their augment_scene (experiments/pedestrians/process_data.py)."""
    a = angle_deg * np.pi / 180
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    out = Scene(timesteps=scene.timesteps, dt=scene.dt, name=scene.name)
    for node in scene.nodes:
        x, y = M @ np.array([node.data.position.x.copy(), node.data.position.y.copy()])
        vx, vy = derivative_of(x, scene.dt), derivative_of(y, scene.dt)
        ax, ay = derivative_of(vx, scene.dt), derivative_of(vy, scene.dt)
        df = pd.DataFrame({("position", "x"): x, ("position", "y"): y,
                           ("velocity", "x"): vx, ("velocity", "y"): vy,
                           ("acceleration", "x"): ax, ("acceleration", "y"): ay}, columns=COLS)
        out.nodes.append(Node(node_type=node.type, node_id=node.id, data=df,
                              first_timestep=node.first_timestep))
    return out


def _augment(scene):
    aug = np.random.choice(scene.augmented)
    aug.temporal_scene_graph = scene.temporal_scene_graph
    return aug


def type_standardization(samples, cfg, scale):
    """
    Per-type standardisation estimated on TRAIN, as the authors did for mixed traffic
    (their nuScenes setup uses separate scales for vehicles and pedestrians): std of
    position relative to the current position over the history, of velocity and of
    acceleration, pooled over x and y, in normalised units.
    """
    names = [t.upper() for t in cfg.type_names]
    acc = {t: {"position": [], "velocity": [], "acceleration": []} for t in range(len(names))}
    cur = cfg.t_obs - 1
    for s in samples:
        pos, val, typ = s["pos"].numpy().astype(np.float64), s["valid"].numpy(), s["type"].numpy()
        for n in range(len(typ)):
            f, first, last = fill_track(pos[n] / scale, val[n])
            if first is None or last - first < 2 or not (first <= cur <= last):
                continue
            seg = f[first:last + 1]
            v = np.gradient(seg, DT, axis=0)
            a = np.gradient(v, DT, axis=0)
            hist = f[first:cur + 1] - f[cur]
            acc[typ[n]]["position"].append(hist.ravel())
            acc[typ[n]]["velocity"].append(v.ravel())
            acc[typ[n]]["acceleration"].append(a.ravel())
    out = {}
    for t, nm in enumerate(names):
        d = {}
        for q in ("position", "velocity", "acceleration"):
            vals = np.concatenate(acc[t][q]) if acc[t][q] else np.array([1.0])
            sd = float(max(np.std(vals), 1e-3))
            d[q] = {"x": {"mean": 0, "std": sd}, "y": {"mean": 0, "std": sd}}
        out[nm] = d
    return out


def build_env(samples, cfg, scale, radius, train, aug_angles, standardization=None):
    names = [t.upper() for t in cfg.type_names]
    env = Environment(node_type_list=names,
                      standardization=standardization or {t: STD for t in names})
    env.attention_radius = {(a, b): radius for a in env.NodeType for b in env.NodeType}
    T = cfg.t_obs + cfg.t_pred
    scenes, meta = [], []
    for i, s in enumerate(samples):
        pos, val, typ = s["pos"].numpy().astype(np.float64), s["valid"].numpy(), s["type"].numpy()
        scene = Scene(timesteps=T, dt=DT, name=f"w{i}", aug_func=_augment if train and aug_angles else None)
        for n in range(len(typ)):
            f, first, last = fill_track(pos[n] / scale, val[n])
            if first is None or last - first < 1:
                continue
            x, y = f[first:last + 1, 0], f[first:last + 1, 1]
            vx, vy = derivative_of(x, DT), derivative_of(y, DT)
            ax, ay = derivative_of(vx, DT), derivative_of(vy, DT)
            df = pd.DataFrame({("position", "x"): x, ("position", "y"): y,
                               ("velocity", "x"): vx, ("velocity", "y"): vy,
                               ("acceleration", "x"): ax, ("acceleration", "y"): ay}, columns=COLS)
            scene.nodes.append(Node(node_type=getattr(env.NodeType, names[typ[n]]), node_id=str(n),
                                    data=df, first_timestep=first))
        if train and aug_angles:
            scene.augmented = [_rotate_scene(scene, a) for a in np.linspace(0, 360, aug_angles, endpoint=False)]
        scenes.append(scene)
        meta.append({"scored": scored_mask(s, cfg), "types": typ, "pos": pos})
    env.scenes = scenes
    hp_filters = (ETH_VEL["edge_addition_filter"], ETH_VEL["edge_removal_filter"])
    for sc in scenes:
        sc.calculate_scene_graph(env.attention_radius, *hp_filters)
    return env, meta


def _predict_scene(model, scene, cfg, samples, most_likely):
    cur = cfg.t_obs - 1
    kw = dict(num_samples=1, z_mode=True, gmm_mode=True, full_dist=False) if most_likely else \
         dict(num_samples=6, z_mode=False, gmm_mode=False, full_dist=False)
    out = model.predict(scene, np.array([cur]), cfg.t_pred, min_future_timesteps=cfg.t_pred, **kw)
    # the authors' predict returns (1, samples, T, 2) per node; keep ALL samples -> [S, T, 2]
    return {int(node.id): p[0] for node, p in out.get(cur, {}).items()}


def _ade_most_likely(model, env, meta, cfg, scale):
    errs = []
    for scene, m in zip(env.scenes, meta):
        preds = _predict_scene(model, scene, cfg, None, True)
        for n in np.where(m["scored"])[0]:
            if n in preds:
                gt = m["pos"][n, cfg.t_obs:]
                errs.append(np.linalg.norm(preds[n][0] * scale - gt, axis=-1).mean())
    return float(np.mean(errs)) if errs else float("inf")


def run(processed_path, dataset, seed, out_root="runs_ext", device=None, epochs=20,
        eval_every=2, aug_angles=8, workers=0, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_cfg(processed_path)
    seed_everything(seed)
    scale = load_coord_scale(cfg.processed_path)
    S = {sp: load_split(cfg.processed_path, sp) for sp in ("train", "val", "test")}
    radius = knn_radius(S["train"], cfg)
    t_build = time.time()
    std = type_standardization(S["train"], cfg, scale)
    train_env, _ = build_env(S["train"], cfg, scale, radius, True, aug_angles, std)
    val_env, val_meta = build_env(S["val"], cfg, scale, radius, False, 0, std)
    test_env, test_meta = build_env(S["test"], cfg, scale, radius, False, 0, std)
    if verbose:
        print(f"[tpp/{dataset}] scenes built in {(time.time() - t_build) / 60:.1f} min; "
              f"attention radius {radius:.2f} (normalised units)", flush=True)

    hp = hyperparams_for([t.upper() for t in cfg.type_names])
    hp["augment"] = bool(aug_angles)
    registrar = ModelRegistrar(None, device)
    tpp = Trajectron(registrar, hp, None, device)
    tpp.set_environment(train_env)
    tpp.set_annealing_params()
    evaluator = Trajectron(registrar, hp, None, device)
    evaluator.set_environment(val_env)
    evaluator.set_annealing_params()

    ds = EnvironmentDataset(train_env, hp["state"], hp["pred_state"], scene_freq_mult=False,
                            node_freq_mult=False, hyperparams=hp,
                            min_history_timesteps=hp["minimum_history_length"],
                            min_future_timesteps=hp["prediction_horizon"], return_robot=True)
    loaders = {nds.node_type: torch.utils.data.DataLoader(
        nds, collate_fn=collate, batch_size=hp["batch_size"], shuffle=True, num_workers=workers)
        for nds in ds if len(nds) > 0}
    opt, sch = {}, {}
    for nt in loaders:
        opt[nt] = torch.optim.Adam(registrar.get_all_but_name_match("map_encoder").parameters(),
                                   lr=hp["learning_rate"])
        sch[nt] = torch.optim.lr_scheduler.ExponentialLR(opt[nt], gamma=hp["learning_decay_rate"])

    best, best_ep, best_state, it, t0, hist = float("inf"), 0, None, {nt: 0 for nt in loaders}, time.time(), []
    for ep in range(1, epochs + 1):
        registrar.to(device)
        ds.augment = hp["augment"]
        for nt, loader in loaders.items():
            for batch in loader:
                tpp.set_curr_iter(it[nt])
                tpp.step_annealers(nt)
                opt[nt].zero_grad()
                loss = tpp.train_loss(batch, nt)
                loss.backward()
                torch.nn.utils.clip_grad_value_(registrar.parameters(), hp["grad_clip"])
                opt[nt].step()
                sch[nt].step()
                it[nt] += 1
        if ep % eval_every == 0 or ep == epochs:
            # the original code never switches train/eval mode; we do the same
            with torch.no_grad():
                v = _ade_most_likely(evaluator, val_env, val_meta, cfg, scale)
            hist.append({"epoch": ep, "val_ADE1": v})
            if v < best:
                best, best_ep = v, ep
                best_state = copy.deepcopy(registrar.model_dict.state_dict())
            if verbose:
                print(f"[tpp/{dataset}/s{seed}] ep{ep:>3} val ADE1 {v:.3f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    registrar.model_dict.load_state_dict(best_state)

    tester = Trajectron(registrar, hp, None, device)
    tester.set_environment(test_env)
    tester.set_annealing_params()
    scorer = Scorer(cfg)
    with torch.no_grad():
        for scene, m in zip(test_env.scenes, test_meta):
            top = _predict_scene(tester, scene, cfg, None, True)
            samp = _predict_scene(tester, scene, cfg, None, False)
            for n in np.where(m["scored"])[0]:
                if n in top and n in samp:
                    scorer.add(m["types"][n], top[n][0] * scale, samp[n] * scale, m["pos"][n, cfg.t_obs:])
    test = scorer.summary()
    ckpt = Path(out_root, dataset, "trajectron", f"seed{seed}")
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(registrar.model_dict.state_dict(), ckpt / "best.pt")   # for qualitative figures
    rec = write_record(out_root, dataset, "trajectron", seed, cfg, test, {
        "K": 6, "best_epoch": best_ep, "history": hist, "attention_radius": radius,
        "aug_angles": aug_angles, "standardization": std,
        "n_params": sum(p.numel() for p in registrar.model_dict.parameters()),
        "train_minutes": (time.time() - t0) / 60})
    if verbose:
        o = test["overall"]
        print(f"==> trajectron/{dataset}/seed{seed}: ADE1={o['ADE1']:.3f} minADE6={o['minADE']:.3f} (n={o['n']})")
    return rec
