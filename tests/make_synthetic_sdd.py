"""Synthetic SDD-format annotations, ONLY for testing the pipeline end to end."""
import numpy as np
from pathlib import Path
rng = np.random.default_rng(0)
labels = {"Pedestrian": 1.2, "Biker": 4.0, "Car": 7.0, "Skater": 3.0}
for s in range(6):
    for v in range(2):
        d = Path(f"data/raw/sdd_synth/annotations/scene{s}/video{v}"); d.mkdir(parents=True, exist_ok=True)
        lines, tid = [], 0
        for _ in range(40):
            lab = rng.choice(list(labels), p=[0.55, 0.2, 0.15, 0.1])
            spd = labels[lab]
            start = int(rng.integers(0, 2400)); length = int(rng.integers(300, 900))
            p = rng.uniform(100, 900, 2); ang = rng.uniform(0, 2*np.pi); turn = rng.normal(0, 0.002)
            for f in range(start, start + length):
                ang += turn
                p = p + spd / 30 * np.array([np.cos(ang), np.sin(ang)]) + rng.normal(0, 0.05, 2)
                w = 10 if lab == "Car" else 4
                lines.append(f"{tid} {p[0]-w:.1f} {p[1]-w:.1f} {p[0]+w:.1f} {p[1]+w:.1f} {f} 0 0 0 \"{lab}\"")
            tid += 1
        (d / "annotations.txt").write_text("\n".join(lines))
print("synthetic SDD written")
