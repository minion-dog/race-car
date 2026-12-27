"""Pictures of one world: python -I tests\show_place.py "NAME" <out.png>   from behind at two places, the car's camera, from above; prints ms a picture and what is broken"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2, numpy as np
import boards, world3d
from worlds import WORLDS
m = next(q for q in boards.all_maps() if "made04" in q.key); b = m.board(); s = world3d.Scene(b); s.world = next(w for w in WORLDS if w["name"] == sys.argv[1]); out = []
def look(i, view, turn=0.0):
    p, th = b.mid[i % len(b.mid)], float(b.th[i % len(b.mid)]) + turn
    for _ in range(4): img = s.draw(dict(x=float(p[0]), y=float(p[1]), th=th, steer=0.2, v=30.0, back=False), view, None, None, b.start)
    return img
n = len(b.mid)
for img in (look(0, "behind"), look(n // 4, "behind"), look(n // 2, "behind"), look(3 * n // 4, "behind"), look(n // 8, "above")): out.append(img)
p = b.mid[n // 3]
for _ in range(4): sky = s.sky(float(p[0]), float(p[1]), float(b.th[n // 3]), 720)
out.append(sky); t = time.perf_counter()
for _ in range(60): look(0, "behind")
print("%.1f ms a picture; broken: %s" % ((time.perf_counter() - t) / 240 * 1000, world3d._state.get("broken")))
out = [cv2.resize(q, (960, 540), interpolation=cv2.INTER_AREA) for q in out]
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(out[i:i + 2]) for i in (0, 2, 4)]))