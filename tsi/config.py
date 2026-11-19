"""Central configuration. Every experiment is fully described by one Config."""
from dataclasses import dataclass, field, asdict
import json


@dataclass
class Config:
    # ---------------- data ----------------
    dataset: str = "sdd"                  # "cosmos" | "sdd" | "sind" | "generic"
    raw_path: str = "data/raw"
    processed_path: str = "data/processed"
    type_names: tuple = ("vehicle", "cyclist", "pedestrian")
    source_fps: float = 30.0              # SDD video is 30 fps
    target_hz: float = 2.5                # standard 0.4 s step
    t_obs: int = 8                        # 3.2 s observed
    t_pred: int = 12                      # 4.8 s predicted
    window_stride: int = 4                # in resampled steps
    max_agents: int = 64                  # per scene window (nearest to window centre kept)
    min_obs_points: int = 2               # need >=2 observed points for heading/velocity
    stationary_thresh: float = 0.5        # total future displacement (units) -> "stationary"
    unit_scale: float = 1.0               # multiply raw coords (e.g. px->m); 1.0 keeps raw units
    split: tuple = (0.7, 0.1, 0.2)        # fractions for train/val/test
    split_mode: str = "auto"              # "scene" | "time" | "auto" (time if < 3 scenes)
    split_seed: int = 1234                # fixed: the data split must NOT change across model seeds

    # ---------------- model ----------------
    arm: str = "sag"                      # sag | shared | fixed | pairwise | edgetyped | typefeat | none
    d_model: int = 128
    n_heads: int = 8
    n_temporal_layers: int = 2
    n_interaction_layers: int = 2
    dropout: float = 0.1
    topk_neighbors: int = 8
    neighbor_radius: float = 1e9          # optional hard radius (units)
    n_modes: int = 6
    alpha_max: float = 1.0

    # ---------------- training ----------------
    seed: int = 0
    epochs: int = 100                     # MAXIMUM; early stopping usually ends sooner
    patience: int = 10                    # stop after this many epochs without val improvement
    min_epochs: int = 15                  # never stop before this (covers interaction warm-up)
    batch_size: int = 32                  # scene windows per batch
    lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    gate_lr_mult: float = 10.0            # alpha logits: own lr, NO weight decay (decay would bias alpha toward 0.5)
    warmup_interaction_epochs: int = 5    # ramp s from 0 -> 1
    cls_weight: float = 1.0
    num_workers: int = 0
    device: str = "cuda"
    out_dir: str = "runs"

    # ---------------- evaluation ----------------
    miss_threshold: float = 2.0           # MR threshold, same units as coordinates
    exclude_stationary_eval: bool = True

    @property
    def n_types(self) -> int:
        return len(self.type_names)

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        d["type_names"] = tuple(d["type_names"])
        d["split"] = tuple(d["split"])
        return cls(**d)
