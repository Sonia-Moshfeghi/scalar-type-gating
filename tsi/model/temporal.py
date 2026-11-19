"""Per-agent temporal encoder (transformer over the observed steps)."""
import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """
    hist [B, N, T, 2] local-frame positions (normalised), hist_valid [B, N, T]
    -> h [B, N, d]  (the CLS token after self-attention over valid steps)

    Per-step input: position + displacement from the previous valid step.
    The agent-type embedding is added to every token, so type information
    reaches the interaction layers through h identically in every arm --
    the arms differ ONLY in how the interaction message is gated.
    """

    def __init__(self, t_obs, n_types, d_model=128, n_heads=8, n_layers=2, dropout=0.1):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(4, d_model), nn.LayerNorm(d_model), nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.type_emb = nn.Embedding(n_types, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, t_obs + 1, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, hist, hist_valid, types):
        B, N, T, _ = hist.shape
        disp = torch.zeros_like(hist)
        disp[:, :, 1:] = (hist[:, :, 1:] - hist[:, :, :-1]) * (
            hist_valid[:, :, 1:] & hist_valid[:, :, :-1])[..., None]
        x = self.inp(torch.cat([hist, disp], dim=-1))              # [B, N, T, d]
        x = x + self.type_emb(types)[:, :, None]
        x = x.reshape(B * N, T, -1)

        cls = self.cls.expand(B * N, -1, -1)
        x = torch.cat([x, cls], dim=1) + self.pos_emb              # CLS at the end
        pad = torch.cat([~hist_valid.reshape(B * N, T),
                         torch.zeros(B * N, 1, dtype=torch.bool, device=hist.device)], 1)
        x = self.encoder(x, src_key_padding_mask=pad)
        return self.out_norm(x[:, -1]).reshape(B, N, -1)
