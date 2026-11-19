"""
HEAT (Mo et al., IEEE T-ITS 2022) on our data, using the authors' model code
(tsi/external/heat) and their training recipe (it_all_train.py). The architecture is
the paper's HEAT-IR without its map branch (class HeatIRNoMap below), because our
datasets have no HD maps.

Faithful to the official preprocessing (it_all_data_pre.py):
  * node feature: 8-step history of [x, y, vx, vy], translated to the agent's current
    position and rotated by its current velocity heading (their `Srotate`), missing
    early steps edge-padded;
  * target: 12-step future in the same agent frame; scored only if fully observed;
  * edge attribute: neighbour state minus agent state, [dx, dy, dvx, dvy, dpsi],
    in the scene frame; self-loops with zero attribute;
  * edge type: [one-hot(neighbour type), one-hot(agent type)];
  * node types: HEAT's two -- vehicle vs. non-vehicle ("pedestrian/bicycle" in the
    original code); cyclists and pedestrians therefore share the non-vehicle branch.
  * training: Adam lr 1e-3, MultiStepLR milestones [1,2,4,6] gamma 0.5, 12 epochs,
    loss = mean displacement error (their TDE 'ADE'), grad-norm clip 10, batch of 20
    scenes, checkpoint with the lowest validation ADE.

Adaptations (stated in the paper):
  * neighbours: the same 8 nearest agents as every internal arm (HEAT used a 30 m
    radius on INTERACTION, which has no equivalent in pixel datasets), symmetrised so
    the official edge-direction convention is immaterial;
  * inputs in normalised units (raw / coord_scale), as for every internal arm;
  * batches hold up to 20 scenes (as in the original) but are capped at `max_nodes` nodes
    (default 300), because HEAT's attention is dense (N x N) and memory grows with N^2;
  * HEAT is deterministic, so minADE = ADE1 (K = 1).
"""
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..data.dataset import load_coord_scale
from .common import DT, Scorer, fill_track, load_cfg, load_split, scored_mask, seed_everything, write_record
from .heat.it_heat_g_model import IT_Heat_Net
from .heat.TDE_Loss import Interaction_TDE_Loss


class HeatIRNoMap(IT_Heat_Net):
    """
    The authors' HEAT-IR (it_heat_gir_model.IT_HeatIR_Net) without its map branch.

    HEAT-IR decodes the concatenation [own-history encoding, HEAT interaction
    encoding, selected map vector]. Our datasets have no HD map, so the map vector
    is dropped and the decoder takes [history, interaction]. (The repository's
    map-free IT_Heat_Net cannot be used as released: its decoder expects
    `encoder_size` inputs but receives `heat_out_channels` with the published
    hyperparameters.)
    """

    def __init__(self, args):
        super().__init__(args)
        d_in = args["heat_out_channels"] + args["encoder_size"]
        self.veh_dec_rnn = torch.nn.LSTM(d_in, args["decoder_size"], 2, batch_first=True)
        self.ped_dec_rnn = torch.nn.LSTM(d_in, args["decoder_size"], 2, batch_first=True)

    def forward(self, data):
        hist = self.RNN_Encoder(data.x, data.veh_mask, data.ped_mask)
        inter = self.HEAT_Interaction(hist_enc=hist, edge_idx=data.edge_index, edge_attr=data.edge_attr,
                                      edge_type=data.edge_type.float(),
                                      veh_node_mask=data.veh_mask, ped_node_mask=data.ped_mask)
        return self.decode(torch.cat((hist, inter), 1), data.veh_mask, data.ped_mask)

HEAT_ARGS = {  # it_all_train.py, -m Heat, input size 4
    "encoder_size": 64, "decoder_size": 256, "dyn_embedding_size": 64,
    "heat_in_channels_node": 64, "heat_in_channels_edge_attr": 5,
    "heat_in_channels_edge_type": 4,          # 2 node types x 2 ends (6 in the original: 3 types incl. map)
    "heat_edge_attr_emb_size": 64, "heat_edge_type_emb_size": 64, "heat_node_emb_size": 64,
    "heat_out_channels": 128, "heat_heads": 3, "heat_concat": True,
    "input_size": 4, "input_embedding_size": 32,
}


def srotate(angle, x, y):
    """Their Srotate about the origin: rotation by -angle."""
    c, s = math.cos(angle), math.sin(angle)
    return x * c + y * s, y * c - x * s


def unrotate(angle, x, y):
    c, s = math.cos(angle), math.sin(angle)
    return x * c - y * s, x * s + y * c


def build_graph(sample, cfg, scale, vehicle_id, k=8):
    """One scene window -> HEAT graph (numpy). Returns None if nothing to predict."""
    pos = sample["pos"].numpy().astype(np.float64)
    val = sample["valid"].numpy()
    types = sample["type"].numpy()
    N, cur = len(types), cfg.t_obs - 1
    H, F = cfg.t_obs, cfg.t_pred

    filled, states, psis = [], np.zeros((N, 5)), np.zeros(N)
    for n in range(N):
        f, first, _ = fill_track(pos[n] / scale, val[n])
        h = f[:H].copy()
        if first is not None and first > 0:
            h[:first] = h[first]                                # edge padding of early history
        vel = np.zeros_like(h)
        vel[1:] = (h[1:] - h[:-1]) / DT
        vel[0] = vel[1]
        psi = math.atan2(vel[-1, 1], vel[-1, 0])                # their vel_psi_rad
        filled.append((h, vel, f))
        states[n] = [h[-1, 0], h[-1, 1], vel[-1, 0], vel[-1, 1], psi]
        psis[n] = psi

    x = np.zeros((N, H, 4), np.float32)
    y = np.zeros((N, F, 2), np.float32)
    for n in range(N):
        h, vel, f = filled[n]
        px, py = srotate(psis[n], h[:, 0] - h[-1, 0], h[:, 1] - h[-1, 1])
        vx, vy = srotate(psis[n], vel[:, 0], vel[:, 1])
        x[n] = np.stack([px, py, vx, vy], 1)
        fut = np.nan_to_num(f[H:H + F] - h[-1])
        fx, fy = srotate(psis[n], fut[:, 0], fut[:, 1])
        y[n] = np.stack([fx, fy], 1)

    tar = val[:, H:].all(1)
    if not tar.any():
        return None

    # symmetric 8-nearest-neighbour graph + self loops
    P = states[:, :2]
    D = np.linalg.norm(P[:, None] - P[None], axis=-1)
    np.fill_diagonal(D, np.inf)
    adj = np.zeros((N, N), bool)
    kk = min(k, N - 1)
    if kk > 0:
        nn_idx = np.argsort(D, axis=1)[:, :kk]
        adj[np.repeat(np.arange(N), kk), nn_idx.ravel()] = True
        adj |= adj.T
    np.fill_diagonal(adj, True)
    src, dst = np.where(adj)                                     # edge (nbr=src -> agent=dst)

    is_veh = types == vehicle_id
    onehot = np.stack([is_veh, ~is_veh], 1).astype(np.float32)
    edge_attr = (states[src] - states[dst]).astype(np.float32)
    edge_attr[src == dst] = 0.0
    edge_type = np.concatenate([onehot[src], onehot[dst]], 1)

    return {"x": x, "y": y, "edge_index": np.stack([src, dst]), "edge_attr": edge_attr,
            "edge_type": edge_type, "veh": is_veh, "tar": tar,
            "scored": scored_mask(sample, cfg), "psi": psis, "cur": states[:, :2],
            "types": types}


def batches(graphs, batch_size, max_nodes, shuffle, rng):
    order = rng.permutation(len(graphs)) if shuffle else np.arange(len(graphs))
    cur, n = [], 0
    for i in order:
        g = graphs[i]
        m = len(g["x"])
        if cur and (len(cur) >= batch_size or n + m > max_nodes):
            yield cur
            cur, n = [], 0
        cur.append(g); n += m
    if cur:
        yield cur


def collate(gs, device):
    offs = np.cumsum([0] + [len(g["x"]) for g in gs[:-1]])
    cat = lambda k: np.concatenate([g[k] for g in gs])
    data = SimpleNamespace(
        x=torch.from_numpy(cat("x")).to(device),
        y=torch.from_numpy(cat("y")).to(device),
        edge_index=torch.from_numpy(np.concatenate([g["edge_index"] + o for g, o in zip(gs, offs)], 1)).long().to(device),
        edge_attr=torch.from_numpy(cat("edge_attr")).to(device),
        edge_type=torch.from_numpy(cat("edge_type")).to(device),
        veh_mask=torch.from_numpy(cat("veh")).bool().to(device),
        tar_mask=torch.from_numpy(cat("tar")).bool().to(device),
    )
    data.ped_mask = ~data.veh_mask
    return data


def evaluate_ade(model, graphs, device, max_nodes):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for gs in batches(graphs, 20, max_nodes, False, None):
            d = collate(gs, device)
            if not d.tar_mask.any():
                continue
            p = model(d)[d.tar_mask]
            tot += torch.norm(p - d.y[d.tar_mask], dim=-1).mean(1).sum().item()
            n += int(d.tar_mask.sum())
    return tot / max(n, 1)


def run(processed_path, dataset, seed, out_root="runs_ext", device=None, epochs=12,
        max_nodes=300, verbose=True):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_cfg(processed_path)
    seed_everything(seed)
    scale = load_coord_scale(cfg.processed_path)
    vehicle_id = list(cfg.type_names).index("vehicle")
    G = {sp: [g for s in load_split(cfg.processed_path, sp)
              if (g := build_graph(s, cfg, scale, vehicle_id)) is not None]
         for sp in ("train", "val", "test")}

    args = dict(HEAT_ARGS, in_length=cfg.t_obs, out_length=cfg.t_pred)
    model = HeatIRNoMap(args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1, 2, 4, 6], gamma=0.5)
    rng = np.random.default_rng(seed)

    best, best_state, t0, hist = float("inf"), None, time.time(), []
    for ep in range(1, epochs + 1):
        model.train()
        for gs in batches(G["train"], 20, max_nodes, True, rng):
            d = collate(gs, device)
            if not d.tar_mask.any():
                continue
            opt.zero_grad()
            loss = Interaction_TDE_Loss(model(d)[d.tar_mask], d.y[d.tar_mask], err_type="ADE")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            opt.step()
        sched.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                      # HEAT's dense N x N tensors fragment memory
        v = evaluate_ade(model, G["val"], device, max_nodes)
        hist.append({"epoch": ep, "val_ADE_norm": v})
        if v < best:
            best, best_ep = v, ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        if verbose:
            print(f"[heat/{dataset}/s{seed}] ep{ep:>3} val ADE (norm units) {v:.4f}", flush=True)
    model.load_state_dict(best_state)

    scorer = Scorer(cfg)
    model.eval()
    with torch.no_grad():
        for g in G["test"]:
            d = collate([g], device)
            pred = model(d).cpu().numpy()
            for n in np.where(g["scored"] & g["tar"])[0]:
                px, py = unrotate(g["psi"][n], pred[n, :, 0], pred[n, :, 1])
                p = (np.stack([px, py], 1) + g["cur"][n]) * scale
                gx, gy = unrotate(g["psi"][n], g["y"][n, :, 0], g["y"][n, :, 1])
                gt = (np.stack([gx, gy], 1) + g["cur"][n]) * scale
                scorer.add(g["types"][n], p, p[None], gt)
    test = scorer.summary()
    ckpt = Path(out_root, dataset, "heat", f"seed{seed}")
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt / "best.pt")             # for qualitative figures
    rec = write_record(out_root, dataset, "heat", seed, cfg, test, {
        "K": 1, "best_epoch": best_ep, "history": hist, "max_nodes": max_nodes,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_minutes": (time.time() - t0) / 60})
    if verbose:
        o = test["overall"]
        print(f"==> heat/{dataset}/seed{seed}: ADE1={o['ADE1']:.3f} FDE1={o['FDE1']:.3f} (n={o['n']})")
    return rec
