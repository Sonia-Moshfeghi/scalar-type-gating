import math, torch
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsi.config import Config
from tsi.data.dataset import rotate, unrotate, make_loader, load_coord_scale
from tsi.model.tsi import TSI
from tsi.losses import wta_loss, agent_metrics
from tsi.evaluate import constant_velocity

# 1. rotation round trip
x = torch.randn(5, 7, 2); th = torch.rand(5, 7) * 6.28
assert torch.allclose(unrotate(rotate(x, th), th), x, atol=1e-5), "rotation round-trip"
# heading convention: a point straight ahead maps to +x
v = torch.tensor([[math.cos(1.0), math.sin(1.0)]]); assert torch.allclose(rotate(v, torch.tensor([1.0])), torch.tensor([[1.0, 0.0]]), atol=1e-6)
print("rotation ok")

cfg = Config(processed_path="data/processed/synth", d_model=32, n_heads=4, device="cpu", batch_size=8)
sc = load_coord_scale(cfg.processed_path)
batch = next(iter(make_loader(cfg, "train", shuffle=False)))
print("batch hist", tuple(batch["hist"].shape), "targets", int(batch["target"].sum()))
# current position must be the local origin, heading along +x
cur = batch["hist"][:, :, -1][batch["agent_mask"]]
assert cur.abs().max() < 1e-4, "current position not at origin"
print("local frame ok")

for arm in ["sag", "shared", "fixed", "pairwise", "edgetyped", "nodetyped", "typefeat", "none"]:
    cfg.arm = arm
    torch.manual_seed(0)
    m = TSI(cfg, sc)
    out = m(batch)
    loss, _ = wta_loss(out, batch, m.coord_scale)
    loss.backward()
    assert torch.isfinite(loss), arm
    nograd = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    gate = [n for n in nograd if "gate" in n]
    assert not gate, f"{arm}: gate got no gradient {gate}"
    met = agent_metrics(out, batch, m.coord_scale)
    npar = sum(p.numel() for p in m.parameters())
    print(f"{arm:<10} loss={float(loss):7.3f} params={npar:>8,} alpha={m.alpha()} "
          f"minADE={met['minADE'].mean():.2f} unused={len(nograd)}")

# 2. interactions=False must equal a zero message (s=0), and differ from s=1
cfg.arm = "sag"; m = TSI(cfg, sc).eval()
with torch.no_grad():
    a = m(batch, interactions=False)["loc"]; m.inter_scale = 0.0; b = m(batch)["loc"]
    m.inter_scale = 1.0; c = m(batch)["loc"]
assert torch.allclose(a, b), "interactions=False != s=0"
assert not torch.allclose(a, c), "interaction has no effect"
print("ablation semantics ok")

# 3. CV on near-linear synthetic motion should be decent
print("CV anchor:", constant_velocity(make_loader(cfg, "test", shuffle=False), cfg)["overall"])
