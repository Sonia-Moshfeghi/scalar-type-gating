"""
Agent-agent interaction with five interchangeable type-awareness arms.

All arms share: neighbour selection, relative-geometry edge features
(incl. TTC and closest approach), multi-head attention, FFN.
They differ ONLY in how type enters the interaction:

  sag        receiver gate    h_i += alpha_{a_i} * s * m_i        A scalars
  shared     receiver gate    h_i += alpha       * s * m_i        1 scalar
  fixed      no gate          h_i +=               s * m_i        0 scalars
  pairwise   per-pair gate    m_i  = sum_j a_ij beta_ij v_ij,  beta_ij = alpha_{a_i} alpha_{a_j}
  edgetyped  edge-typed       separate key/value projection per (receiver, sender) type pair
                              -> A^2 parameter blocks (HEAT-style, same backbone)
  nodetyped  node-typed       HGT-style: own Q projection per receiver type, own K/V per sender
                              type (A blocks each) + learnable prior mu[a_i, a_j] on attention
  typefeat   type as feature  one-hot (receiver, sender) types appended to the edge features,
                              no gate (the "just concatenate the type" alternative)
  none       no interaction   trained with every message zeroed (s = 0 always); same layers,
                              so it is the train-time counterpart of the test-time ablation

alpha is ONE set of scalars shared by all interaction layers, so it remains a
single readable number per type.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import rotate

EDGE_DIM = 9   # rel pos(2) log-dist(1) rel vel(2) heading diff(2) ttc(1) closest(1)
ARMS = ("sag", "shared", "fixed", "pairwise", "edgetyped", "nodetyped", "typefeat", "none")


class TypeGate(nn.Module):
    def __init__(self, arm, n_types, alpha_max=1.0):
        super().__init__()
        self.arm, self.n_types, self.alpha_max = arm, n_types, alpha_max
        if arm in ("sag", "pairwise"):
            self.logits = nn.Parameter(torch.zeros(n_types))      # sigmoid(0)=0.5 neutral init
        elif arm == "shared":
            self.logits = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("logits", None)

    def alpha(self) -> torch.Tensor:
        """Length-n_types vector for every arm (ones where there is no gate)."""
        if self.logits is None:
            return torch.ones(self.n_types)
        a = torch.sigmoid(self.logits) * self.alpha_max
        return a.expand(self.n_types) if self.arm == "shared" else a

    @property
    def readable(self) -> bool:
        return self.arm in ("sag", "shared", "pairwise")


def neighbor_mask(origin, agent_mask, k, radius):
    """[B, N, N] True where j is one of i's k nearest valid neighbours (j != i)."""
    B, N, _ = origin.shape
    d = torch.cdist(origin, origin)                                 # [B, N, N]
    ok = agent_mask[:, :, None] & agent_mask[:, None, :]
    ok &= ~torch.eye(N, dtype=torch.bool, device=origin.device)[None]
    ok &= d <= radius
    if N - 1 > k:
        d_masked = d.masked_fill(~ok, float("inf"))
        idx = d_masked.topk(k, dim=-1, largest=False).indices
        top = torch.zeros_like(ok).scatter_(-1, idx, True)
        ok &= top
    return ok


def edge_features(origin, vel, theta, scale):
    """
    Geometry of j relative to i, expressed in i's frame. [B, N, N, EDGE_DIM]
    All lengths divided by the dataset coord_scale; TTC in time steps.
    """
    dp = origin[:, None, :, :] - origin[:, :, None, :]             # p_j - p_i
    dv = vel[:, None, :, :] - vel[:, :, None, :]                   # v_j - v_i
    th_i = theta[:, :, None].expand_as(dp[..., 0])

    rel_p = rotate(dp, th_i) / scale
    rel_v = rotate(dv, th_i) / scale
    dist = dp.norm(dim=-1, keepdim=True) / scale
    dth = theta[:, None, :] - theta[:, :, None]

    dv2 = (dv ** 2).sum(-1, keepdim=True).clamp_min(1e-6)
    ttc_raw = -(dp * dv).sum(-1, keepdim=True) / dv2
    ttc = ttc_raw.clamp(-10.0, 10.0)
    closest = (dp + ttc_raw.clamp(0.0, 10.0) * dv).norm(dim=-1, keepdim=True) / scale

    return torch.cat([
        rel_p, torch.log1p(dist), rel_v,
        torch.cos(dth)[..., None], torch.sin(dth)[..., None],
        ttc / 10.0, torch.log1p(closest),
    ], dim=-1)


class InteractionLayer(nn.Module):
    def __init__(self, arm, n_types, d_model=128, n_heads=8, dropout=0.1):
        super().__init__()
        assert arm in ARMS
        self.arm, self.n_types = arm, n_types
        self.h, self.dh = n_heads, d_model // n_heads
        if arm != "nodetyped":
            self.q = nn.Linear(d_model, d_model)
        if arm == "nodetyped":
            A = n_types
            self.q = nn.Parameter(torch.empty(A, d_model, d_model))
            self.k = nn.Parameter(torch.empty(A, d_model, d_model))
            self.v = nn.Parameter(torch.empty(A, d_model, d_model))
            for w in (self.q, self.k, self.v):
                for i in range(A):
                    nn.init.xavier_uniform_(w[i])
            self.mu = nn.Parameter(torch.ones(A, A))          # HGT prior per (receiver, sender) type
        elif arm == "edgetyped":
            A2 = n_types * n_types
            self.k = nn.Parameter(torch.empty(A2, d_model, d_model))
            self.v = nn.Parameter(torch.empty(A2, d_model, d_model))
            for w in (self.k, self.v):
                for i in range(A2):
                    nn.init.xavier_uniform_(w[i])
        else:
            self.k = nn.Linear(d_model, d_model)
            self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(4 * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def _kv(self, h, types):
        """Keys/values of sender j as seen by receiver i: [B, N(i), N(j), d]."""
        B, N, d = h.shape
        if self.arm == "nodetyped":
            bi = torch.arange(B, device=h.device)[:, None]
            ni = torch.arange(N, device=h.device)[None, :]
            K_all = torch.einsum("bnd,ade->bane", h, self.k)             # [B, A, N, d]
            V_all = torch.einsum("bnd,ade->bane", h, self.v)
            k = K_all[bi, types, ni][:, None].expand(B, N, N, d)          # sender type
            v = V_all[bi, types, ni][:, None].expand(B, N, N, d)
            return k, v
        if self.arm != "edgetyped":
            k = self.k(h)[:, None].expand(B, N, N, d)
            v = self.v(h)[:, None].expand(B, N, N, d)
            return k, v
        pair = types[:, :, None] * self.n_types + types[:, None, :]   # [B, N, N]
        K_all = torch.einsum("bnd,pde->bpne", h, self.k)                # [B, A2, N, d]
        V_all = torch.einsum("bnd,pde->bpne", h, self.v)
        bi = torch.arange(B, device=h.device)[:, None, None]
        jj = torch.arange(N, device=h.device)[None, None, :]
        k = K_all[bi, pair, jj]                                         # [B, N, N, d]
        v = V_all[bi, pair, jj]
        return k, v

    def forward(self, h, e, nbr, types, gate_i, beta, s):
        """
        h [B,N,d]  e [B,N,N,d] edge embeddings  nbr [B,N,N] mask
        gate_i [B,N,1] receiver multiplier (ones for non-receiver arms)
        beta   [B,N,N] per-pair multiplier or None
        s      scalar interaction strength (warm-up)
        Returns updated h and attention weights [B,N,N] (head-averaged).
        """
        B, N, d = h.shape
        k, v = self._kv(h, types)
        k, v = k + e, v + e
        if self.arm == "nodetyped":
            bi = torch.arange(B, device=h.device)[:, None]
            ni = torch.arange(N, device=h.device)[None, :]
            q = torch.einsum("bnd,ade->bane", h, self.q)[bi, types, ni]  # receiver type
            q = q.view(B, N, 1, self.h, self.dh)
        else:
            q = self.q(h).view(B, N, 1, self.h, self.dh)
        k = k.view(B, N, N, self.h, self.dh)
        v = v.view(B, N, N, self.h, self.dh)

        score = (q * k).sum(-1) / self.dh ** 0.5                       # [B, N, N, H]
        if self.arm == "nodetyped":
            score = score * self.mu[types[:, :, None], types[:, None, :]][..., None]
        score = score.masked_fill(~nbr[..., None], float("-inf"))
        has = nbr.any(-1)                                              # [B, N]
        attn = torch.softmax(score, dim=2)
        attn = torch.nan_to_num(attn, nan=0.0) * has[:, :, None, None]

        if beta is not None:                                           # pairwise arm
            attn = attn * beta[..., None]

        msg = (attn[..., None] * v).sum(2).reshape(B, N, d)
        msg = self.o(self.drop(msg))

        h = self.norm1(h + s * gate_i * msg)
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h, attn.mean(-1)


class Interaction(nn.Module):
    def __init__(self, arm, n_types, d_model, n_heads, n_layers, dropout,
                 topk, radius, alpha_max):
        super().__init__()
        self.arm, self.topk, self.radius = arm, topk, radius
        self.n_types = n_types
        self.gate = TypeGate(arm, n_types, alpha_max)
        self.layers = nn.ModuleList(
            InteractionLayer(arm, n_types, d_model, n_heads, dropout)
            for _ in range(n_layers))
        e_in = EDGE_DIM + (2 * n_types if arm == "typefeat" else 0)
        self.edge_proj = nn.ModuleList(
            nn.Sequential(nn.Linear(e_in, d_model), nn.LayerNorm(d_model),
                          nn.ReLU(), nn.Linear(d_model, d_model))
            for _ in range(n_layers))

    def forward(self, h, origin, vel, theta, types, agent_mask, scale, s):
        nbr = neighbor_mask(origin, agent_mask, self.topk, self.radius)
        feats = edge_features(origin, vel, theta, scale)
        if self.arm == "typefeat":
            oh = F.one_hot(types, self.n_types).float()                # [B, N, A]
            B, N, A = oh.shape
            feats = torch.cat([feats, oh[:, :, None].expand(B, N, N, A),
                               oh[:, None, :].expand(B, N, N, A)], dim=-1)
        if self.arm == "none":
            s = 0.0                                                    # messages never used

        alpha = self.gate.alpha().to(h.device)
        if self.arm in ("sag", "shared"):
            gate_i, beta = alpha[types][..., None], None
        elif self.arm == "pairwise":
            a = alpha[types]
            gate_i, beta = torch.ones_like(a)[..., None], a[:, :, None] * a[:, None, :]
        else:                                              # fixed, edgetyped, nodetyped, typefeat, none
            gate_i, beta = torch.ones(*types.shape, 1, device=h.device), None

        attns = []
        for layer, ep in zip(self.layers, self.edge_proj):
            h, a = layer(h, ep(feats), nbr, types, gate_i, beta, s)
            attns.append(a)
        return h, {"nbr": nbr, "attn": attns}
