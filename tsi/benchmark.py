"""
Controlled runtime benchmark (timing does not depend on trained weights, so models are
freshly initialised; no checkpoints needed). Run with nothing else on the GPU and the
computer awake.

Per dataset and model:
  inference, one scene window at a time (what "ms per scenario" means in the literature):
    e2e     processed window -> predictions, including the method's own input preparation
    model   the model call alone, on inputs prepared in advance (Trajectron++: its predict
            call, which batches internally, so its preparation cannot be fully separated)
    median and inter-quartile range over `n_windows` fixed test windows, after `warmup`
    passes; the GPU is synchronised around every measurement
  training cost:
    step    median time of one optimisation step at the method's own batch size
            (data loading included), after warm-up
    epoch   step x number of steps in one epoch over the full training split
    total   epoch x the epochs of the method's protocol (validation passes excluded for all)
  parameters, and peak GPU memory during inference.

Multimodal models produce 6 trajectories (SaG: 6 modes in one pass; Trajectron++: 6
samples); single-output models produce 1.
"""
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data.dataset import make_loader, load_coord_scale
from .model.tsi import TSI
from .losses import wta_loss
from .train import param_groups

ARMS = ("sag", "shared", "fixed", "pairwise", "edgetyped", "nodetyped", "typefeat", "none")
PROTOCOL_EPOCHS = {"internal": 100, "heat": 12, "trajectron": 20}


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def _timeit(fn, items, warmup, dev):
    for i in range(min(warmup, len(items))):
        fn(items[i])
    out = []
    for it in items:
        _sync(dev)
        t = time.perf_counter()
        fn(it)
        _sync(dev)
        out.append(1000 * (time.perf_counter() - t))
    q = np.percentile(out, [25, 50, 75])
    return {"median_ms": float(q[1]), "q1_ms": float(q[0]), "q3_ms": float(q[2])}


def _peak_reset(dev):
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak(dev):
    return float(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None


def _to(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


# ------------------------------------------------------------------ internal models
def bench_internal(cfg_base, samples, arm, n_modes, dev, warmup, train_steps):
    cfg = Config.from_json(Path(cfg_base.processed_path) / "data_config.json")
    cfg.processed_path, cfg.arm, cfg.n_modes, cfg.device = cfg_base.processed_path, arm, n_modes, dev
    model = TSI(cfg, load_coord_scale(cfg.processed_path)).to(dev).eval()
    model.inter_scale = 1.0
    collate = make_loader(cfg, "test", shuffle=False).collate_fn
    res = {"params": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    with torch.no_grad():
        _peak_reset(dev)
        res["e2e"] = _timeit(lambda s: model(_to(collate([s]), dev)), samples, warmup, dev)
        res["peak_mem_mb"] = _peak(dev)
        pre = [_to(collate([s]), dev) for s in samples]
        res["model"] = _timeit(lambda b: model(b), pre, warmup, dev)

    # training step at the training batch size, data loading included
    model.train()
    opt = torch.optim.AdamW(param_groups(model, cfg), lr=cfg.lr)
    loader = make_loader(cfg, "train", shuffle=True, seed=0)
    it = iter(loader)

    def step(_):
        nonlocal it
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader)
            b = next(it)
        bb = _to(b, dev)
        loss, _ = wta_loss(model(bb), bb, model.coord_scale, cfg.cls_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

    st = _timeit(step, list(range(train_steps)), 5, dev)
    res["train_step"] = st
    res["steps_per_epoch"] = len(loader)
    res["epoch_min"] = st["median_ms"] * len(loader) / 60000
    res["total_min"] = res["epoch_min"] * PROTOCOL_EPOCHS["internal"]
    return res


# ------------------------------------------------------------------ HEAT
def bench_heat(cfg, samples, train_samples, dev, warmup, train_steps, max_nodes=150):
    from .external.heat_adapter import HeatIRNoMap, HEAT_ARGS, build_graph, collate, batches
    from .external.heat.TDE_Loss import Interaction_TDE_Loss
    scale = load_coord_scale(cfg.processed_path)
    vid = list(cfg.type_names).index("vehicle")
    model = HeatIRNoMap(dict(HEAT_ARGS, in_length=cfg.t_obs, out_length=cfg.t_pred)).to(dev).eval()
    res = {"params": sum(p.numel() for p in model.parameters())}
    items = [s for s in samples if build_graph(s, cfg, scale, vid) is not None]
    with torch.no_grad():
        _peak_reset(dev)
        res["e2e"] = _timeit(lambda s: model(collate([build_graph(s, cfg, scale, vid)], dev)),
                             items, warmup, dev)
        res["peak_mem_mb"] = _peak(dev)
        pre = [collate([build_graph(s, cfg, scale, vid)], dev) for s in items]
        res["model"] = _timeit(lambda d: model(d), pre, warmup, dev)

    graphs = [g for s in train_samples if (g := build_graph(s, cfg, scale, vid)) is not None]
    rng = np.random.default_rng(0)
    batch_list = list(batches(graphs, 20, max_nodes, True, rng))
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    def step(gs):
        d = collate(gs, dev)
        loss = Interaction_TDE_Loss(model(d)[d.tar_mask], d.y[d.tar_mask], err_type="ADE")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        opt.step()

    st = _timeit(step, batch_list[:train_steps], 5, dev)
    res["train_step"] = st
    res["steps_per_epoch"] = len(batch_list)
    res["epoch_min"] = st["median_ms"] * len(batch_list) / 60000
    res["total_min"] = res["epoch_min"] * PROTOCOL_EPOCHS["heat"]
    return res


# ------------------------------------------------------------------ Trajectron++
def _tpp_sample_count(train_samples, cfg, hp):
    """(node, timestep) training samples per type, as Trajectron++'s dataset enumerates them."""
    from .external.common import fill_track
    names = [t.upper() for t in cfg.type_names]
    cnt = {n: 0 for n in names}
    h, f = hp["minimum_history_length"], hp["prediction_horizon"]
    for s in train_samples:
        val, typ = s["valid"].numpy(), s["type"].numpy()
        for n in range(len(typ)):
            idx = np.where(val[n])[0]
            if len(idx) < 2:
                continue
            first, last = int(idx[0]), int(idx[-1])
            cnt[names[typ[n]]] += max(0, (last - f) - (first + h) + 1)
    return cnt


def bench_trajectron(cfg, samples, train_samples, dev, warmup, train_steps, aug_angles=8,
                     subset=300):
    from .external import trajectron_adapter as T
    from .external.common import knn_radius
    scale = load_coord_scale(cfg.processed_path)
    radius = knn_radius(train_samples, cfg)
    std = T.type_standardization(train_samples, cfg, scale)
    hp = T.hyperparams_for([t.upper() for t in cfg.type_names])
    reg = T.ModelRegistrar(None, dev)
    model = T.Trajectron(reg, hp, None, dev)
    env0, _ = T.build_env(samples[:1], cfg, scale, radius, False, 0, std)
    model.set_environment(env0)
    model.set_annealing_params()
    res = {"params": sum(p.numel() for p in reg.model_dict.parameters())}
    cur = cfg.t_obs - 1
    kw = dict(num_samples=6, min_future_timesteps=0, z_mode=False, gmm_mode=False, full_dist=False)

    def e2e(s):
        env, _ = T.build_env([s], cfg, scale, radius, False, 0, std)
        model.predict(env.scenes[0], np.array([cur]), cfg.t_pred, **kw)

    with torch.no_grad():
        _peak_reset(dev)
        res["e2e"] = _timeit(e2e, samples, warmup, dev)
        res["peak_mem_mb"] = _peak(dev)
        envs = [T.build_env([s], cfg, scale, radius, False, 0, std)[0].scenes[0] for s in samples]
        res["model"] = _timeit(lambda sc: model.predict(sc, np.array([cur]), cfg.t_pred, **kw),
                               envs, warmup, dev)

    # training steps on a subset environment (with augmentation), scaled to the full split
    sub = list(np.random.default_rng(0).choice(len(train_samples), min(subset, len(train_samples)),
                                               replace=False))
    tenv, _ = T.build_env([train_samples[i] for i in sub], cfg, scale, radius, True, aug_angles, std)
    reg2 = T.ModelRegistrar(None, dev)
    tr = T.Trajectron(reg2, hp, None, dev)
    tr.set_environment(tenv)
    tr.set_annealing_params()
    ds = T.EnvironmentDataset(tenv, hp["state"], hp["pred_state"], scene_freq_mult=False,
                              node_freq_mult=False, hyperparams=hp,
                              min_history_timesteps=hp["minimum_history_length"],
                              min_future_timesteps=hp["prediction_horizon"], return_robot=True)
    ds.augment = bool(aug_angles)
    full = _tpp_sample_count(train_samples, cfg, hp)
    step_ms, steps_total = {}, 0
    for nds in ds:
        if len(nds) == 0:
            continue
        nt = nds.node_type
        loader = torch.utils.data.DataLoader(nds, collate_fn=T.collate, batch_size=hp["batch_size"],
                                             shuffle=True, num_workers=0)
        opt = torch.optim.Adam(reg2.get_all_but_name_match("map_encoder").parameters(), lr=hp["learning_rate"])
        batches_nt = []
        while len(batches_nt) < train_steps + 5:
            batches_nt.extend(list(loader))
        k = {"i": 0}

        def step(b):
            tr.set_curr_iter(k["i"]); tr.step_annealers(nt)
            opt.zero_grad()
            loss = tr.train_loss(b, nt)
            loss.backward()
            torch.nn.utils.clip_grad_value_(reg2.parameters(), hp["grad_clip"])
            opt.step()
            k["i"] += 1

        st = _timeit(step, batches_nt[:train_steps], 5, dev)
        n_steps = math.ceil(full.get(str(nt), 0) / hp["batch_size"])
        step_ms[str(nt)] = {**st, "steps_per_epoch": n_steps}
        steps_total += n_steps
    epoch_ms = sum(v["median_ms"] * v["steps_per_epoch"] for v in step_ms.values())
    res["train_step"] = {"per_type": step_ms,
                         "median_ms": epoch_ms / max(steps_total, 1)}
    res["steps_per_epoch"] = steps_total
    res["epoch_min"] = epoch_ms / 60000
    res["total_min"] = res["epoch_min"] * PROTOCOL_EPOCHS["trajectron"]
    return res


# ------------------------------------------------------------------ driver
def run(processed_root="data/processed", datasets=("sind", "cosmos", "sdd"), n_windows=200,
        warmup=20, train_steps=30, arms=ARMS, device=None, out="runs/_report/benchmark.json",
        skip=()):
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"device: {gpu}", flush=True)
    results = {"device": gpu, "n_windows": n_windows, "warmup": warmup, "datasets": {}}
    for ds in datasets:
        cfg = Config.from_json(Path(processed_root, ds, "data_config.json"))
        cfg.processed_path, cfg.device = str(Path(processed_root, ds)), dev
        test = make_loader(cfg, "test", shuffle=False).dataset.samples
        train = make_loader(cfg, "train", shuffle=False).dataset.samples
        pick = np.random.default_rng(0).choice(len(test), min(n_windows, len(test)), replace=False)
        samples = [test[i] for i in sorted(pick)]
        r = {}
        for arm in arms:
            r[arm] = bench_internal(cfg, samples, arm, 6, dev, warmup, train_steps)
            print(f"  {ds}/{arm}: {r[arm]['e2e']['median_ms']:.2f} ms/scene", flush=True)
        if "sag_k1" not in skip:
            r["sag_k1"] = bench_internal(cfg, samples, "sag", 1, dev, warmup, train_steps)
            print(f"  {ds}/sag_k1: {r['sag_k1']['e2e']['median_ms']:.2f} ms/scene", flush=True)
        if "heat" not in skip:
            r["heat"] = bench_heat(cfg, samples, train, dev, warmup, train_steps)
            print(f"  {ds}/heat: {r['heat']['e2e']['median_ms']:.2f} ms/scene", flush=True)
        if "trajectron" not in skip:
            r["trajectron"] = bench_trajectron(cfg, samples, train, dev, warmup, train_steps)
            print(f"  {ds}/trajectron: {r['trajectron']['e2e']['median_ms']:.2f} ms/scene", flush=True)
        results["datasets"][ds] = r
        _print(ds, r)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results, indent=2))
    print(f"\nWritten to {out}")
    return results


LABEL = {"sag": "SaG (ours, K=6)", "sag_k1": "SaG single-output (ours)", "heat": "HEAT",
         "trajectron": "Trajectron++ (6 samples)"}


def _print(ds, r):
    print(f"\n{'=' * 104}\nRUNTIME -- {ds.upper()}  (inference: one scene window per call; median [IQR])\n{'=' * 104}")
    print(f"{'model':<27}{'params':>10}{'e2e ms/scene':>22}{'model ms':>12}{'peak MB':>9}"
          f"{'train step ms':>15}{'epoch min':>11}{'protocol min':>14}")
    for m, x in r.items():
        e = x["e2e"]
        print(f"{LABEL.get(m, m):<27}{x['params']:>10,}"
              f"{e['median_ms']:>9.2f} [{e['q1_ms']:.2f}-{e['q3_ms']:.2f}]"
              f"{x['model']['median_ms']:>12.2f}"
              f"{(x['peak_mem_mb'] or 0):>9.0f}"
              f"{x['train_step']['median_ms']:>15.1f}{x['epoch_min']:>11.2f}{x['total_min']:>14.1f}")
