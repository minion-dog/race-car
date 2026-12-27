"""t_bar.py <out.png>: the overlay with the bar at the top in five moments, over a plain light room and a dark one"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, numpy as np
from hud import Hud
h, out = Hud(), []
base = cv2.imread(str(Path(__file__).parent / "out" / "p4.png")); base = base if base is not None else np.full((720, 1280, 3), 200, np.uint8)
t = np.linspace(0, 2 * np.pi, 160, endpoint=False); mid = np.stack([50 + 40 * np.cos(t), 40 + 28 * np.sin(t)], 1)
for laps, goal, sec, note in ((0.0, 8.3, 0.0, "start"), (0.7, 8.3, 6.0, "first lap"), (4.3, 8.3, 38.7, "a bit ahead or behind"), (8.3, 8.3, 60.0, "the end"), (9.0, 13.9, 41.0, "many laps")):
    for _ in range(12):
        h.t = None
        img = h.draw(base if laps < 5 else base // 3, dict(word="RACE", source="SIMULATION", v=55, throttle=0.6, steer=0.2, gear="5", laps=laps, goal=goal, share=sec / 60, left=60 - sec, last=7.2, best=6.9, car=(90, 40, 1.57), mid=mid, edges=[mid * 1.1 - 5, mid * 0.9 + 5], closed=True, start=(50, 12, 0.0)))
    out.append(img[:200])
print("mistake:", h.mistake)
a = time.perf_counter()
for _ in range(100): h.draw(base, dict(laps=4.3, goal=8.3, share=0.6))
print("%.2f ms for a picture with only the bar" % ((time.perf_counter() - a) * 10))
cv2.imwrite(sys.argv[1], np.vstack(out)); cv2.imwrite(sys.argv[1].replace(".png", "_big.png"), cv2.resize(np.vstack([out[2][:60, :640], out[2][:60, 640:]]), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))