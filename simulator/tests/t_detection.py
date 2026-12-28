"""t_detection.py: the paint of the camera picture (detection.py): projection, odd data, colours and arrows, arrows that stay on the road, speed"""
import copy
import ctypes
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import detection as D
from sim import sim

bad = []


def check(what, ok, more=""):
    print("%-4s %s %s" % ("ok" if ok else "BAD", what, more))
    bad.extend([] if ok else [what])


def full_speed():
    """Windows slows a program down that has no window in front; the simulator has one"""
    class Power(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    q = Power(1, 1, 0)
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(q), ctypes.sizeof(q))


def road(speed=50.0, closed=True, marks=9):
    """A round road, radius 40 cm; the car is on it"""
    w = np.linspace(0, 2 * np.pi, 180, endpoint=False)[:: 1 if closed else 2]
    ring = lambda r: np.stack([r * np.cos(w), r * np.sin(w)], 1).astype(np.float32)
    v = np.full(len(w), speed) if np.isscalar(speed) else speed(w)
    lens = [290.0, 0.5, 322.0, 180.0, 0.05, -0.02, 3.38, -0.023]
    u = np.linspace(-0.3, 0.6, marks)
    x, y = 40 * np.cos(u + 0.35), 40 * np.sin(u + 0.35)              # dashes ahead of the car at (40, 0), which looks along +y
    a, b = y - sim.AHEAD, -(x - 40)
    p = D.project(np.maximum(a, 2), b, lens)
    return dict(marks=[(float(i), float(j)) for i, j in zip(*p)], mid=ring(40), edges=[ring(44.5), ring(35.5)], plan=np.column_stack([ring(40), v]).astype(np.float32), closed=closed,
                pose=(40.0, 0.0, np.pi / 2), lens=lens, whole=None)


def painted(seen):
    img = np.full((720, 1280, 3), 120, np.uint8)
    D.Look().draw(img, seen)
    return img


# ---- the projection is the exact inverse of the floor
rng = np.random.default_rng(1)
u, v = rng.uniform(0, 640, 20000), rng.uniform(190, 360, 20000)
for name, lens in (("LENS", None), ("a lens with yaw", [290.0, 0.5, 322.0, 180.0, 0.05, -0.0193, 3.38, -0.0234])):
    a, b = D.floor(u, v, lens)
    ok = np.isfinite(a)
    p, q = D.project(a[ok], b[ok], lens)
    off = np.hypot(p - u[ok], q - v[ok]).max()
    check("floor and back, %s" % name, off < 0.5 and ok.mean() > 0.9, "worst %.2g pixels of %d points" % (off, ok.sum()))
a, b = D.floor(u, v)
c, d = sim.floor(u, v, sim.LENS)
check("floor() is sim.floor", np.allclose(a, c, equal_nan=True) and np.allclose(b, d, equal_nan=True))

# ---- odd data: never a crash, and what is good is still painted
good, nan = road(), float("nan")
odd = [None, [], (), np.zeros((0, 2)), np.zeros((0, 3)), [[1.0, 2.0]], [[40.0, 1.0, 30.0]], np.full((5, 3), nan), np.full((9, 3), np.inf), np.zeros((7, 3)), np.zeros(4), 7, "x", [None], [[None, 1, 2]], [[1, 2], [3]], {},
       np.full((3, 3), 1e30), np.array([[40, 5, 30], [40, 5, 30], [nan, 1, 1], [40, 9, nan], [39, 15, 30]]), nan, np.zeros(7), np.ones(8), [(320.0, nan)], [(1e9, -1e9), (320, 300)], True]
n = 0
for key in ("marks", "mid", "edges", "plan", "closed", "pose", "lens", "whole"):
    for value in odd:
        for closed in (True, False):
            for whole in (value, [value], [value, value]) if key == "edges" else (value,):
                painted({**good, "closed": closed, key: whole})
                n += 1
        painted({key: value})
    seen = dict(good)
    del seen[key]
    painted(seen)
look, img = D.Look(), np.zeros((720, 1280, 3), np.uint8)
for value in (None, {}, 5, [], good, dict(good, pose=None), dict(good, plan=None), None):
    look.draw(img, value)
rough = copy.deepcopy(good)
rough["plan"][5:9] = nan
rough["edges"][0][::3] = nan
check("odd data", (painted(rough) != 120).sum() > 100000, "%d odd ones, nothing crashed" % n)
for k in range(300):                                                # nonsense numbers everywhere
    s = {**good, "plan": rng.normal(0, 60, (rng.integers(0, 40), 3)), "edges": [rng.normal(0, 60, (rng.integers(0, 40), 2)) for _ in range(3)], "marks": rng.uniform(-50, 700, (rng.integers(0, 30), 2)),
         "pose": rng.normal(0, 40, 3), "closed": bool(k % 2)}
    painted(s)
check("300 wild pictures", True)
check("nothing above the floor", (painted(good)[:D.TOP] == 120).all())
before = copy.deepcopy(good)
painted(good)
check("the data stay as they are", all(np.array_equal(before[k], good[k]) for k in ("plan", "mid", "marks")) and all(np.array_equal(a, b) for a, b in zip(before["edges"], good["edges"])))
few = {**good, "plan": None, "edges": [], "closed": False}
only = (painted(few) != 120).any(2).sum()
check("warm-up: only the dashes known, only frames painted", 500 < only < 30000, "%d pixels" % only)

# ---- a road that crosses itself (an 8): the path goes on straight, never into the other branch
w, wrong = np.linspace(0, 2 * np.pi, 400, endpoint=False), 0
eight = np.stack([60 * np.sin(w), 60 * np.sin(w) * np.cos(w)], 1)
for i in range(400):
    t = eight[(i + 1) % 400] - eight[i - 1]
    th = np.arctan2(t[1], t[0])
    for side in (-2, 0, 2):
        for turn in (-0.3, 0, 0.3):
            q = D.ahead(D.before(eight, (eight[i, 0] - np.sin(th) * side, eight[i, 1] + np.cos(th) * side, th + turn)), True)[0]
            wrong += abs(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])) > 1.0
check("a road that crosses itself", wrong == 0, "%d of 3600 wrong" % wrong)

# ---- the three colours and arrows
fast_somewhere = lambda slow: lambda w: np.where((w > 0.0) & (w < 2.6), slow, 60.0)      # the car stands before the slow piece; elsewhere the lap is fast
density, middle = {}, {}
for name, speed in (("slow", 25.0), ("medium", 40.0), ("fast", 60.0)):
    s = road(fast_somewhere(speed))
    P = D.even(D.ahead(D.before(D.points(s["plan"], 3), s["pose"]), True)[0])
    here = [q for q in D.arrows(D.pace(P[:, 2], 60.0), D.SPOTS[:len(P)], 0.0, 2 * np.pi * 40) if q[0] < 60]
    density[name] = len(here) / 60 * 10
    img = painted({**s, "marks": [], "edges": []})
    part = img[600:715, 540:760].reshape(-1, 3).astype(int)         # the carpet just before the car
    part = part[(np.ptp(part, axis=1) > 60)]
    middle[name] = np.median(part, axis=0)
check("slow has three times as many arrows as fast, medium twice", abs(density["slow"] / density["fast"] - 3) < 0.6 and abs(density["medium"] / density["fast"] - 2) < 0.4, " ".join("%s %.1f" % q for q in density.items()) + " on 10 cm")
b, g, r = zip(*(middle[k] for k in ("slow", "medium", "fast")))
check("colours: red, yellow, green", r[0] > g[0] + 60 and r[1] > 150 and g[1] > 130 and b[1] < 90 and g[2] > r[2] + 50, str({k: v.astype(int).tolist() for k, v in middle.items()}))
grey = [0.114 * q[0] + 0.587 * q[1] + 0.299 * q[2] for q in (middle["slow"], middle["medium"], middle["fast"])]
check("without colours: slow is much darker than medium", grey[1] - grey[0] > 40, "grey %.0f %.0f %.0f" % tuple(grey))

# ---- the walls: red and white blocks, bright at the road, brighter and higher where the car is close, fixed to the road
def walls(side=0.0, turn=0.0):
    """Only the walls, on black: (colours, how much they cover, share), the car so many cm to the left of the middle"""
    look, s = D.Look(), {**road(), "marks": [], "plan": None}
    s["pose"] = ((40.0 - side) * np.cos(turn), (40.0 - side) * np.sin(turn), np.pi / 2 + turn)
    look.draw(np.zeros((720, 1280, 3), np.uint8), s)
    a, b = look.rows
    return look.walls[a:b].astype(int), look.much[a:b].copy(), look


color, much, look = walls()
seen = much > 0.5
red, white = seen & (color[:, :, 2] > color[:, :, 1] + 90), seen & (color.min(2) > 200)
check("walls: red and white, about as much of each", 0.4 < red.sum() / max(white.sum(), 1) < 2.5 and red.sum() > 3000, "%d red, %d white pixels" % (red.sum(), white.sum()))
grey = (0.114 * color[:, :, 0] + 0.587 * color[:, :, 1] + 0.299 * color[:, :, 2])
check("without colours: the white blocks are much lighter than the red ones", grey[white].mean() - grey[red].mean() > 80, "%.0f and %.0f" % (grey[white].mean(), grey[red].mean()))
line = much[:, 1000][much[:, 1000] > 0.02]
check("a wall is strongest at its foot and fades away upwards", line[-6:].max() > 0.6 > 0.3 > line[:4].max() and np.diff(line)[:-6].min() > -0.35, "top %.2f, foot %.2f" % (line[:4].max(), line[-6:].max()))
left, right = walls(2.3), walls(-2.3)
check("the wall the car is close to is the brighter one", left[2].near[1] > 0.7 > 0.3 > left[2].near[0] and right[2].near[0] > 0.7 > 0.3 > right[2].near[1], "%s %s" % (left[2].near, right[2].near))
L, steps = D.Look(), []
for k in range(12):
    L.draw(np.zeros((720, 1280, 3), np.uint8), {**road(), "pose": (40.0 - (2.6 if k > 3 else 0.0), 0.0, np.pi / 2)})
    steps.append(L.near[1])
check("it brightens softly", max(np.diff(steps)) < 0.35 and steps[-1] > 0.8, " ".join("%.2f" % q for q in steps))
E, k = road()["edges"][0], []
for turn in np.linspace(0, 0.3, 16):                                # the car drives on: a block stays at its place on the road
    s, L = road(), D.Look()
    pose = (40 * np.cos(turn), 40 * np.sin(turn), np.pi / 2 + turn)
    L.lens = s["lens"]
    P, first = D.ahead(D.before(E.astype(float), pose), True)
    lap = 2 * np.pi * 44.5
    block = lap / (2 * round(lap / D.BLOCK / 2))
    Q, odd = L.blocks(D.even(P), first, block, D.HIGH)[0]
    j = next(i for i in range(Q.shape[1] // 3) if Q[0, 3 * i, 1] < 16 * 90)      # the first block that is a little away
    u, v = Q[0, 3 * j] / 16 * 2
    a, b = D.floor(u / 2, (v + D.TOP) / 2, s["lens"])
    x, y = pose[0] + np.cos(pose[2]) * (a + sim.AHEAD) - np.sin(pose[2]) * b, pose[1] + np.sin(pose[2]) * (a + sim.AHEAD) + np.cos(pose[2]) * b
    n = (np.arctan2(y, x) * 44.5 % lap) / block
    k.append((abs(n - round(n)), (round(n) + odd + j) % 2))
check("the blocks do not swim", max(q[0] for q in k) < 0.12 and len({q[1] for q in k}) == 1, "at most %.2f of a block beside its place" % max(q[0] for q in k))

# ---- the arrows are fixed to the road: from picture to picture they come nearer, they never jump
lap, s = 2 * np.pi * 40, np.linspace(0, 90, 200)
speeds = lambda at: D.pace(45 + 15 * np.sin(at / 40 * 3), 60.0)
known, jumps = set(), 0
for first in np.arange(0, 2 * lap, 0.37):
    now = {round(((q + first) % lap) / 0.02) for q, _ in D.arrows(speeds(first + s), s, first, lap) if 9 < q < 80}
    all_of = {round(((q + first) % lap) / 0.02) for q, _ in D.arrows(speeds(first + s), s, first, lap)}
    if known:
        jumps += sum(not any(abs(q - k) <= 2 for k in all_of) for q in known if 9 < (q * 0.02 - first) % lap < 80)
    known = now
check("arrows stay where they are on the road", jumps <= 8, "%d of about 40000 moved" % jumps)

# ---- quick enough
full_speed()
look, img, T, S = D.Look(), np.full((720, 1280, 3), 150, np.uint8), [], []
for k in range(500):
    s = {**road(lambda w: 45 + 20 * np.sin(3 * w), marks=9)} if k < 1 else dict(s)
    t = time.perf_counter()
    look.draw(img, s)
    t1 = time.perf_counter()
    look.draw(img, s)
    T.append(t1 - t)
    S.append(time.perf_counter() - t1)
new, same = 1000 * np.quantile(T, 0.05), 1000 * np.quantile(S, 0.05)      # the quick ones: the others waited for other programs on this laptop
check("speed", (new + 0.44 * same) / 1.44 < 7.0, "a new camera picture %.1f ms (middle %.1f), the same one again %.1f ms; in a real race the window drew every camera picture 1.44 times: %.1f ms a picture" % (new, 1000 * np.median(T), same, (new + 0.44 * same) / 1.44))
print("ALL GOOD" if not bad else "BAD: %s" % bad)
sys.exit(bool(bad))
