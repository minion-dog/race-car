"""t_memory.py [how many boards]: every new drive shows a new board. Does the memory of the program stay the same? Each scene is shown from behind and from above, now and then an old one again"""
import ctypes, site, sys, time; site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import boards, world3d


class Used(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(k, ctypes.c_size_t) for k in ("peak", "work", "a", "b", "c", "d", "page", "peakpage", "private")]


def memory():
    q, k = Used(), ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(q), ctypes.sizeof(q))
    return q.private / 2 ** 20


n, maps, old = int(sys.argv[1]) if len(sys.argv) > 1 else 30, boards.all_maps(), []
print("boards", len(maps), "memory at the start %.0f MB" % memory())
rows, wrong = [], 0
for i in range(n):
    b = maps[i % len(maps)].board()
    s = world3d.Scene(b)
    m = np.asarray(b.mid, float)
    first = {}
    for view in ("behind", "above", "behind"):
        for k in (0, 1, 2):
            img = s.draw(dict(x=m[k, 0], y=m[k, 1], th=float(np.arctan2(*(m[k + 2] - m[k])[::-1])), steer=0.0, v=30.0, back=False), view, m[:20], m[20:60], (m[0, 0], m[0, 1], 0.0))
    if i % 5 == 4 and old:                                      # an old board once more: it must look like that board, not like the newest one
        q, p = old[0]
        a = q.draw(dict(x=p[5, 0], y=p[5, 1], th=0.0, steer=0.0, v=0.0, back=False), "above", None, None, (p[0, 0], p[0, 1], 0.0))
        a = q.draw(dict(x=p[5, 0], y=p[5, 1], th=0.0, steer=0.0, v=0.0, back=False), "above", None, None, (p[0, 0], p[0, 1], 0.0))
        t = world3d.Scene(q_board := old_board)
        c = t.draw(dict(x=p[5, 0], y=p[5, 1], th=0.0, steer=0.0, v=0.0, back=False), "above", None, None, (p[0, 0], p[0, 1], 0.0))
        c = t.draw(dict(x=p[5, 0], y=p[5, 1], th=0.0, steer=0.0, v=0.0, back=False), "above", None, None, (p[0, 0], p[0, 1], 0.0))
        d = float(np.abs(a.astype(int) - c.astype(int)).mean())
        if i < 6: import cv2; cv2.imwrite(str(HERE / "tests" / "out" / "mem_old_new.png"), np.vstack([np.hstack([a, c]), np.hstack([np.clip(np.abs(a.astype(int) - c) * 8, 0, 255).astype(np.uint8), np.zeros_like(a)])])[::2, ::2])
        wrong += d > 1.0
        print("   board 1 again: differs from a fresh one by %.3f grey steps" % d)
    if i == 0:
        old.append((s, m)); old_board = b
    rows.append(memory())
    if i % 5 == 0 or i == n - 1: print("%3d boards shown  %.0f MB   %s" % (i + 1, rows[-1], world3d._state.get("broken", "the 3D world works")))
late = min(len(rows) // 2, 15)
grows = (rows[-1] - rows[-1 - late]) / late
print("grows by %.1f MB with every board in the last part; old boards wrong %d" % (grows, wrong))
print("RESULT:", "GOOD" if grows < 2 and not wrong and "broken" not in world3d._state else "BAD")