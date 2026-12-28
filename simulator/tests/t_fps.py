"""t_fps.py <page> <seconds> [board]: how many pictures a second the real window shows (studio.py unchanged, only clocks round it). Pages: start, drive (the program drives), hand"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
import ctypes
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]


def full_speed():
    """Windows slows a program down whose window nobody sees. The real window is in front and gets full speed, so this test must have it too"""
    class Power(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; q = Power(1, 1, 0)
    k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(q), ctypes.sizeof(q))


def main():
    full_speed()
    sys.path.insert(0, str(HERE))
    import cv2, numpy as np, studio, boards, world3d
    page, secs, name = sys.argv[1], float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "made04"
    parts = {}

    def clock(where, what, label):
        old = getattr(where, what)

        def new(*a, **k):
            t = time.perf_counter(); r = old(*a, **k); parts.setdefault(label, []).append((t, time.perf_counter() - t)); return r
        setattr(where, what, new)
    clock(world3d.Scene, "draw", "world"); clock(world3d.Card, "picture", "  of it: fetch"); clock(cv2, "imshow", "imshow")
    old, state = studio.App.show, dict(step="")
    clock(studio.App, "show", "whole picture")
    inner = studio.App.show

    def show(self):
        t = time.perf_counter(); state.setdefault("t0", t)
        if page != "start":
            if "asked" not in state:
                state["asked"] = True
                b = next(m for m in boards.all_maps() if name in str(m.key).lower() or name in m.name.lower()); self.go("drive", board=b.key)
            elif self.page.step == "choose" and "off" not in state and t - state["t0"] > 1.0:
                state["off"] = True; self.page.choose("you" if page == "hand" else "program"); self.page.begin()
            if self.page.step == "drive" and "from" not in state: state["from"] = t
        inner(self)
        if t - state["t0"] > secs: self.running = False
    studio.App.show = show
    studio.App().run()
    a = max(state.get("from", state["t0"]) + 2.0, state["t0"] + min(5.0, secs / 3))
    n = np.array([t for t, _ in parts["whole picture"] if t > a])
    print("%s: %d pictures in %.1f s = %.0f a second" % (page, len(n), n[-1] - n[0], (len(n) - 1) / (n[-1] - n[0])))
    for k in parts:
        q = 1000 * np.array([d for t, d in parts[k] if t > a])
        if len(q): print("   %-16s middle %5.1f ms, 95 of 100 under %5.1f, longest %5.1f   (%d times)" % (k, np.median(q), np.quantile(q, .95), q.max(), len(q)))


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support(); main()