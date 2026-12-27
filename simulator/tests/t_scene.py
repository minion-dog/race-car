r"""t_scene.py <board, ...> <view> <out.png> [places 0..1, ...] : pictures of a car that drives along the middle of the road (made-up drive)"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
HERE = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0, HERE)
import math, cv2, numpy as np
from pathlib import Path
import car3d


import ctypes


def full_speed():
    """Windows slows a program without a window down to save power. Not this test (taken from sim.py)"""
    class Power(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; q = Power(1, 1, 0)
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(q), ctypes.sizeof(q))


full_speed()


class Board:
    def __init__(self, name):
        f = next(Path(HERE, "maps").glob("*/%s.npz" % name)); z = np.load(f)
        self.mid, self.left, self.right, self.dash, self.size = (z[k].astype(float) for k in ("mid", "left", "right", "dash", "size"))
        n = np.roll(self.mid, -1, 0)
        if np.sum(self.mid[:, 0] * n[:, 1] - n[:, 0] * self.mid[:, 1]) > 0:              # clockwise is the usual direction
            self.mid, self.left, self.right = self.mid[::-1], self.right[::-1], self.left[::-1]
        self.paper = (205, 190, 250) if "pink" in name or name == "easy14" else (238, 236, 236)


def drive(b, step=1.6, wobble=0.6):
    """Places (x, y, th, v) along the middle of the road"""
    m = np.vstack([b.mid, b.mid[:1]]); s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(m, axis=0).T))])
    q = np.arange(0, s[-1], step); p = np.column_stack([np.interp(q, s, m[:, k]) for k in (0, 1)])
    k = np.ones(5) / 5; p = np.column_stack([np.convolve(np.r_[p[-2:, i], p[:, i], p[:2, i]], k, "valid") for i in (0, 1)])
    t = np.roll(p, -2, 0) - np.roll(p, 2, 0); th = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    p += wobble * np.sin(q / 9)[:, None] * np.column_stack([-np.sin(th), np.cos(th)])
    return p, th


if __name__ == "__main__":
    names, view, out = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
    places = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.02, 0.35, 0.6, 0.9]
    rows = []
    for name in names:
        b = Board(name); t = time.perf_counter(); s = car3d.Scene(b); print(name, "scene %.0f ms" % (1000 * (time.perf_counter() - t)), "size", b.size)
        p, th = drive(b); n = len(p); trail, shots, times = [], [], []
        want = {int(q * n) for q in places}
        for i in range(n):
            bend = (th[(i + 3) % n] - th[i - 3] + math.pi) % (2 * math.pi) - math.pi
            trail.append(p[i])
            car = dict(x=p[i, 0], y=p[i, 1], th=th[i], steer=float(np.clip(-bend * 1.6, -1, 1)), v=55.0, back=False)
            plan = p[(np.arange(i, i + 30)) % n]
            if i in want or i % 9 == 0:
                t = time.perf_counter(); img = s.draw(car, view, np.array(trail), plan); times.append(1000 * (time.perf_counter() - t))
                if i in want: shots.append(img)
            else:
                s.follow(car["x"], car["y"], car["th"], 55.0, False)
        times = np.sort(times); print("  ms a picture: best %.1f  middle %.1f  worst %.1f" % (times[0], times[len(times) // 2], times[-1]))
        rows.append(shots)
    if len(rows) == 1 and len(rows[0]) == 1:
        cv2.imwrite(out, rows[0][0])
    else:
        flat = [cv2.resize(i, (960, 540), interpolation=cv2.INTER_AREA) for r in rows for i in r]
        while len(flat) % 2: flat.append(np.zeros_like(flat[0]))
        cv2.imwrite(out, np.vstack([np.hstack(flat[k:k + 2]) for k in range(0, len(flat), 2)]))
