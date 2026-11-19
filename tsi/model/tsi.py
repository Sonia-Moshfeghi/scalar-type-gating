"""
Full model:  temporal encoder -> gated interaction -> multimodal decoder.

Outputs (all in each agent's local frame, normalised by coord_scale):
    loc    [B, N, K, T, 2]  Laplace location per mode
    scale  [B, N, K, T, 2]  Laplace scale per mode
    logits [B, N, K]        mode scores
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal import TemporalEncoder
from .interaction import Interaction


class MultiModalDecoder(nn.Module):
    """
    K learnable mode queries are fused with the agent state, then a short
    self-attention across modes lets them specialise (reduces mode collapse).
    Trajectories are predicted as per-step displacements and integrated, which
    keeps them smooth and anchored at the agent's current position (origin).
    """

    def __init__(self, d_model, t_pred, n_modes, n_heads=8, dropout=0.1):
        super().__init__()
        self.K, self.T = n_modes, t_pred
        self.mode_emb = nn.Parameter(torch.randn(n_modes, d_model) * 0.02)
        self.fuse = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.mode_attn = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.loc = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                 nn.Linear(d_model, t_pred * 2))
        self.scale = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                   nn.Linear(d_model, t_pred * 2))
        self.score = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(),
                                   nn.Linear(d_model, 1))

    def forward(self, h):
        B, N, d = h.shape
        z = torch.cat([h[:, :, None].expand(B, N, self.K, d),
                       self.mode_emb[None, None].expand(B, N, self.K, d)], -1)
        z = self.fuse(z).reshape(B * N, self.K, d)
        z = self.mode_attn(z).reshape(B, N, self.K, d)

        steps = self.loc(z).view(B, N, self.K, self.T, 2)
        loc = torch.cumsum(steps, dim=3)
        scale = F.softplus(self.scale(z).view(B, N, self.K, self.T, 2)) + 1e-3
        logits = self.score(z).squeeze(-1)
        return loc, scale, logits


class TSI(nn.Module):
    def __init__(self, cfg, coord_scale: float = 1.0):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("coord_scale", torch.tensor(float(coord_scale)))
        self.inter_scale = 1.0          # interaction warm-up factor s, set by the trainer
        self.temporal = TemporalEncoder(cfg.t_obs, cfg.n_types, cfg.d_model,
                                        cfg.n_heads, cfg.n_temporal_layers, cfg.dropout)
        self.interaction = Interaction(cfg.arm, cfg.n_types, cfg.d_model, cfg.n_heads,
                                       cfg.n_interaction_layers, cfg.dropout,
                                       cfg.topk_neighbors, cfg.neighbor_radius,
                                       cfg.alpha_max)
        self.decoder = MultiModalDecoder(cfg.d_model, cfg.t_pred, cfg.n_modes,
                                         cfg.n_heads, cfg.dropout)

    def alpha(self):
        """The readable per-type coefficient (None for arms that have none)."""
        g = self.interaction.gate
        return g.alpha().detach().cpu() if g.readable else None

    def forward(self, batch, interactions: bool = True):
        sc = self.coord_scale
        h = self.temporal(batch["hist"] / sc, batch["hist_valid"], batch["type"])
        # interactions=False zeroes every message (s = 0) but keeps the same
        # layers/norms, so it isolates the neighbour signal, as in the paper.
        s = self.inter_scale if interactions else 0.0
        h, aux = self.interaction(h, batch["origin"], batch["vel"], batch["theta"],
                                  batch["type"], batch["agent_mask"], sc, s)
        loc, scale, logits = self.decoder(h)
        return {"loc": loc, "scale": scale, "logits": logits, **aux}
