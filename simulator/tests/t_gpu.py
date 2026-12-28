"""t_gpu.py [folder of the simulator]: how long the graphics card works on every step of one picture (its own clock), and how long the processor needs to give the orders"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
import ctypes, collections
from pathlib import Path
HERE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE)]
import cv2, numpy as np
sys.path.append(str(Path(__file__).resolve().parent))
from t_fps import full_speed
import boards, world3d
full_speed()
world3d.begin()
while not world3d.prepare(): time.sleep(0.005)
b = next(m for m in boards.all_maps() if "made04" in str(m.key).lower()).board()
m, s, card = np.asarray(b.mid, float), world3d.Scene(b), world3d._state["card"]
gl = card.gl


def one(k, view="behind"):
    i = (3 * k) % (len(m) - 60); q = m[i + 2] - m[i]
    return s.draw(dict(x=m[i, 0], y=m[i, 1], th=float(np.arctan2(q[1], q[0])), steer=0.2, v=45.0, back=False), view, m[max(i - 60, 0):i + 1], m[i:i + 50], (m[0, 0], m[0, 1], 0.0))


# as it is: whole pictures one after the other, and the processor's part alone (the card is asked for nothing: every order returns at once)
for view in ("behind", "above"):
    q = []
    for k in range(160):
        t = time.perf_counter(); one(k, view); q.append(1000 * (time.perf_counter() - t))
    q = np.sort(q[20:]); print("%-7s one picture after the other: middle %.1f ms, 95 of 100 under %.1f" % (view, q[len(q) // 2], q[int(.95 * len(q))]), card.gl.card if view == "behind" else "")
stage, notes, took = ["?"], [], collections.defaultdict(list)


def timed(name):
    old = getattr(gl, name)

    def new(*a):
        if stage[0] is None: return old(*a)
        n = gl.one(gl.GenQueries); gl.BeginQuery(0x88BF, n); r = old(*a); gl.EndQuery(0x88BF); notes.append((stage[0], n)); return r
    setattr(gl, name, new)


for name in ("DrawArrays", "DrawElements", "Clear", "BlitFramebuffer", "GenerateMipmap", "ReadPixels"): timed(name)


def named(where, what, label):
    old = getattr(where, what)

    def new(*a, **k):
        before, stage[0] = stage[0], label(a, k) if callable(label) else label
        try: return old(*a, **k)
        finally: stage[0] = before
    setattr(where, what, new)


named(world3d.Card, "draw_room", lambda a, k: "mirror: room" if len(a) > 4 and a[4] < 0 else "room")
named(world3d.Scene, "solids", lambda a, k: "mirror: car, things" if a[10] < 0 else "car, things, flag")
named(world3d.Card, "draw_floor", "floor"); named(world3d.Card, "finish", "lens, glow, finish"); named(world3d.Card, "picture", "fetch")
for view in ("behind", "above"):
    took.clear()
    for k in range(60):
        stage[0] = "paper and the rest"; one(k, view); stage[0] = None
        for name, n in notes:
            v = ctypes.c_uint64(); gl.GetQueryObjectui64v(n, 0x8866, ctypes.byref(v)); took[name].append((k, v.value / 1e6))
        notes.clear()
    whole = 0
    for name, q in took.items():
        each = np.bincount([a for a, _ in q], [v for _, v in q], 60)[10:]; whole += np.median(each); print("   %-22s %5.2f ms" % (name, np.median(each)))
    print("   %-22s %5.2f ms on the card for one picture '%s'" % ("together", whole, view))
import cProfile, pstats
stage[0] = None; pr = cProfile.Profile(); pr.enable()
for k in range(100): one(k)
pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(22)