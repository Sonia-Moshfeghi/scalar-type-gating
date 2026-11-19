"""
Compare the code in this repository with another copy (for example the working folder in which
the experiments were run), ignoring line endings and trailing spaces.

    python tools/compare_with_local.py C:\\path\\to\\working\\tsi

Lists files that differ and files that exist on one side only. Nothing is changed.
"""
import sys
from pathlib import Path

here = Path(__file__).resolve().parents[1]
other = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if other is None or not other.exists():
    raise SystemExit("usage: python tools/compare_with_local.py <path to the other copy>")


def norm(p):
    return [ln.rstrip() for ln in p.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").split("\n")]


def files(root):
    return {p.relative_to(root).as_posix() for p in list(root.glob("scripts_*.py")) + list((root / "tsi").rglob("*.py"))
            if "__pycache__" not in p.parts}


a, b = files(here), files(other)
same = diff = 0
for f in sorted(a & b):
    if norm(here / f) == norm(other / f):
        same += 1
    else:
        diff += 1
        x, y = norm(here / f), norm(other / f)
        changed = sum(1 for i in range(max(len(x), len(y))) if (x[i] if i < len(x) else None) != (y[i] if i < len(y) else None))
        print(f"DIFFERENT  {f}   (about {changed} lines)")
for f in sorted(a - b):
    print(f"only in this repository  {f}")
for f in sorted(b - a):
    print(f"only in the other copy   {f}")
print(f"\n{same} files identical, {diff} different, {len(a - b)} only here, {len(b - a)} only there")
