"""t_fallback.py <case>: what a visitor gets when the 3D world does not work on a computer. Cases: file (world.npz is missing), rubbish (it is broken), card (no OpenGL 3.3), later (the card fails in the middle of a drive), good"""
import site, sys, time; site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
from pathlib import Path
HERE, case = Path(__file__).resolve().parents[1], sys.argv[1]
sys.path.insert(0, str(HERE))
import cv2, numpy as np
import boards, car3d, world3d, gl
if case == "file": world3d.DATA = HERE / "no_such_file.npz"
if case == "rubbish":
    p = HERE / "tests" / "out" / "rubbish.npz"; p.write_bytes(b"PK\x03\x04 this is not a world"); world3d.DATA = p
if case == "card":
    def no(*a): raise OSError("no OpenGL 3.3")
    world3d.GL = no
world3d.begin(); t = time.perf_counter()
while not world3d.prepare() and time.perf_counter() - t < 20: time.sleep(0.01)
b = next(m for m in boards.all_maps() if "made04" in m.key).board()
m, times, ok = np.asarray(b.mid, float), [], True
if case == "simple": s = car3d.Scene(b)
else: s = world3d.Scene(b)
for k in range(0, 150):
    if case == "later" and k == 60:
        def broken_picture(*a): raise RuntimeError("the picture cannot be read")
        world3d._state["card"].picture = broken_picture
    i = (3 * k) % (len(m) - 60); d = m[i + 2] - m[i]
    t = time.perf_counter()
    img = s.draw(dict(x=m[i, 0], y=m[i, 1], th=float(np.arctan2(d[1], d[0])), steer=0.2, v=45.0, back=False), "above" if k % 50 == 49 else "behind", m[max(i - 60, 0):i + 1], m[i:i + 50], (m[0, 0], m[0, 1], 0.0))
    if k > 20: times.append(1000 * (time.perf_counter() - t))
    ok = ok and img.shape == (720, 1280, 3) and img.dtype == np.uint8 and img.std() > 5
cv2.imwrite(str(HERE / "tests" / "out" / ("fall_%s.png" % case)), cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
q = np.sort(times)
print("%-8s every picture good: %s   %.1f ms a picture (95 of 100 under %.1f)   world: %s" % (case, ok, q[len(q) // 2], q[int(.95 * len(q))], world3d._state.get("broken", "works")))