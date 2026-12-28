"""Builds the places outside and keeps them as files, so the simulator only has to read them:  python -I bake.py city space ...  (no name = all; close_city = only the things around the board there)"""
import site
import sys
import time
from importlib import import_module
from pathlib import Path

site.addsitedir(site.getusersitepackages())
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import close3d
from worlds import WORLDS, built

(HERE / "places").mkdir(exist_ok=True)


def place(name, night):
    t, p = time.time(), import_module("place_" + name).build(night)
    file = HERE / "places" / (name + ("_night" if night else "") + ".npz")
    pools = np.array([(x, y, r, *c) for x, y, r, c in p["pools"]], np.float32).reshape(-1, 6)
    one = {k + s: v for k in ("near", "far") for s, v in (("_v", p[k][0].view(np.uint8).reshape(-1, 28)), ("_i", p[k][1]), ("_size", np.float64(p[k][2])))}
    np.savez_compressed(file, light=np.asarray(p["light"], np.float32), pools=pools, **one)
    print("%-14s %7d + %6d corners, %7d + %6d triangles, %.1f MB, %.0f s" % (file.stem, len(p["near"][0]), len(p["far"][0]), len(p["near"][1]) // 3, len(p["far"][1]) // 3, file.stat().st_size / 1e6, time.time() - t))

for name, night in sorted({(w["place"], w.get("night", False)) for w in WORLDS if w.get("place")}):
    if len(sys.argv) > 1 and name not in [a.replace("close_", "") for a in sys.argv[1:]]:
        continue
    if "close_" + name not in sys.argv[1:]:
        place(name, night)
    if (HERE / ("close_" + name + ".py")).exists():                                                # what stands between the paper and the place
        m = import_module("close_" + name)
        close3d.keep(name, night, built(name, night)["near"], m.pieces(night), getattr(m, "free", None), getattr(m, "VIEWS", ()))
