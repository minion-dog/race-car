"""What stands around the paper: python -I tests/show_close.py "NAME" <out.png>   three boards (small, middle, large), each from behind at two places; then one from above; prints ms a picture"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np
import boards, world3d
from worlds import WORLDS
w = next(q for q in WORLDS if q["name"] == sys.argv[1]); out, slow = [], []
all_ = sorted((m.board() for m in boards.all_maps() if m.group == "practice"), key=lambda b: np.ptp(b.mid, axis=0).max())
for b in (all_[0], all_[len(all_) // 2], all_[-1]):
    s = world3d.Scene(b); s.world = w; n = len(b.mid)
    for i, view in ((0, "behind"), (n * 2 // 5, "behind")) + (((n * 7 // 10, "behind"), (0, "above")) if b is all_[-1] else ()):
        for k in range(14):
            t = time.perf_counter(); p = b.mid[i]
            img = s.draw(dict(x=float(p[0]), y=float(p[1]), th=float(b.th[i]), steer=0.2, v=30.0, back=False), view, None, None, b.start); slow.append(time.perf_counter() - t)
        out.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    q = s.around_in(w)[1]; print("paper %3.0f x %3.0f cm: %d pieces, %d triangles" % (*(s.hi - s.lo), len(q["lie"]) if q else 0, len(q["i"]) // 3 if q else 0))
print("%.1f ms a picture; broken: %s" % (1000 * np.median(slow), world3d._state.get("broken")))
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(out[i:i + 2]) for i in range(0, 8, 2)]))