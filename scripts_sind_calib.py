"""
Calibrate SinD background images (world metres -> image pixels). Run from the project root:

  python scripts_sind_calib.py --image Chongqing=data/raw/SinD/Chongqing/Chongqing_NR.png ^
                               --image Changchun=data/raw/SinD/Changchun/Changchun_Pudong.png

Writes data/sind_backgrounds.json and one overlay per city in runs/_report/figures/
(sind_calib_<city>.png): cyan dots are vehicle positions and must lie on the carriageway;
the red cross is the world origin and must coincide with the 'origin' mark on the image.
If the dots are too spread out or too compressed, rerun with  --scale City=<pixels per metre>.
"""
import argparse
from tsi.sind_calib import calibrate

ap = argparse.ArgumentParser()
ap.add_argument("--processed", default="data/processed/sind")
ap.add_argument("--image", action="append", required=True, metavar="CITY=PATH")
ap.add_argument("--out", default="data/sind_backgrounds.json")
ap.add_argument("--fig-dir", default="runs/_report/figures")
ap.add_argument("--scale", action="append", default=[], metavar="CITY=PX_PER_M",
                help="override the estimated scale of a city")
ap.add_argument("--origin", action="append", default=[], metavar="CITY=FX,FY",
                help="override the origin position (fractions of image width and height)")
a = ap.parse_args()
calibrate(a.processed, dict(kv.split("=", 1) for kv in a.image), a.out, a.fig_dir,
          scale={k: float(v) for k, v in (kv.split("=", 1) for kv in a.scale)},
          origin_frac={k: tuple(float(x) for x in v.split(",")) for k, v in (kv.split("=", 1) for kv in a.origin)})
