"""The glass wheels of the camera view: they turn the right way by the right degrees, touch nothing else, take odd input and are quick"""
import math
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

import wheels as W  # noqa: E402

bad = []


def check(name, ok, more=""):
    print("good" if ok else "BAD ", name, more)
    if not ok:
        bad.append(name)


base = np.random.default_rng(1).integers(60, 200, (720, 1280, 3), np.uint8)
flat = np.full((720, 1280, 3), 120, np.uint8)
new = lambda **q: W.draw(base.copy(), **q)
on = lambda k: W.draw(flat.copy(), k=k).astype(int)

l, r = W.angles(k=0.08)
check("left bend: both left, the inner one more", l > r > 5, "%.1f %.1f" % (l, r))
l, r = W.angles(k=-0.08)
check("right bend: both right, the inner one more", r < l < -5, "%.1f %.1f" % (l, r))
check("steering only", W.angles(steer=-1) == (26.0, 26.0) and W.angles(steer=1) == (-26.0, -26.0))
check("one bend by the book", abs(W.angles(k=1 / 20)[0] - math.degrees(math.atan(4.46 / (20 - 1.36)))) < 1e-9)
check("a right bend is a left bend in the mirror", np.abs(on(0.09) - on(-0.09)[:, ::-1]).max() <= 1)
lean = lambda k: np.abs(on(k) - on(0.0)).sum()
check("more bend, more difference", 0 < lean(0.02) < lean(0.10))
top = lambda k: np.abs(on(k)[545:600, 640:] - 120).sum((0, 2))
mid = [float((t * np.arange(640)).sum() / t.sum()) for t in (top(0.10), top(-0.10))]
check("the far edge of the wheel points into the bend", mid[0] < mid[1], "%.1f %.1f" % tuple(mid))
right, left, row, col = W.pictures()
other = np.ones((720, 1280), bool)
other[row:row + right.shape[1], col:col + right.shape[2]] = False
other[row:row + right.shape[1], 1280 - col - right.shape[2]:1280 - col] = False
check("nothing else is touched", all((new(k=k)[other] == base[other]).all() for k in (-0.2, 0, 0.13)))
steps = [np.abs(on(k + 0.0004) - on(k)).max() for k in np.arange(-0.1, 0.1, 0.004)]
check("a small turn is a small change", max(steps) < 60, "at most %d" % max(steps))
for q in (dict(), dict(k=math.inf, steer=0.2), dict(k=9), dict(k=-9), dict(k="x"), dict(steer=math.nan), dict(steer=50), dict(k=None, steer=None)):
    new(**q)
check("odd input: straight", (new(k=math.nan) == new(k=0.0)).all())
T = []
for i in range(300):
    t = time.perf_counter()
    W.draw(flat, k=0.0007 * (i % 100))
    T.append(time.perf_counter() - t)
check("speed", 1000 * np.quantile(T, 0.05) < 1.5, "%.2f ms, middle %.2f" % (1000 * np.quantile(T, 0.05), 1000 * np.median(T)))
print("BAD:", bad)
sys.exit(bool(bad))
