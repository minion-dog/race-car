r"""t_break.py : everything that could be wrong with what the pages hand over. Every case must give a picture 1280 x 720 without an error and without a warning"""
import sys, traceback, types, warnings
exec(open(__file__.replace("t_break3d", "t_scene"), encoding="utf-8").read().split('if __name__')[0])
import world3d; car3d.Scene = world3d.Scene; world3d.the_card()
warnings.simplefilter("error")
np.seterr(divide="raise", over="raise", invalid="raise")
bad = done = 0


def check(name, f):
    global bad, done
    done += 1
    try:
        for img in f():
            assert isinstance(img, np.ndarray) and img.shape == (720, 1280, 3) and img.dtype == np.uint8 and img.flags["C_CONTIGUOUS"], (type(img), getattr(img, "shape", None))
    except Exception:
        bad += 1; print("BAD", name); print("   ", "\n    ".join(traceback.format_exc().strip().split("\n")[-7:]))


b = Board("made04"); s = car3d.Scene(b); p, th = drive(b); n = len(p); nan, inf = float("nan"), float("inf")
good = dict(x=p[5, 0], y=p[5, 1], th=th[5], steer=0.2, v=40.0, back=False)
cars = {"empty": {}, "none": dict(x=None, y=None, th=None, steer=None, v=None, back=None), "nan": dict(x=nan, y=nan, th=nan, steer=nan, v=nan, back=False), "inf": dict(good, v=inf, steer=-inf), "far away": dict(good, x=1e5, y=-1e5), "very far": dict(good, x=1e12), "turned often": dict(good, th=1e5), "numpy": {k: np.float32(v) for k, v in good.items() if k != "back"}, "backwards": dict(good, v=-30.0), "fast": dict(good, v=900.0), "corner": dict(good, x=0.0, y=0.0), "under the camera": dict(good, x=p[5, 0] + 20)}
for view in ("behind", "above"):
    for name, c in cars.items():
        check(view + " car " + name, lambda: [s.draw(c, view, p[:9], p[5:30]) for _ in range(3)])
    ways = {"none": None, "empty list": [], "empty": np.zeros((0, 2)), "one": p[:1], "two": p[:2], "same place": np.repeat(p[:1], 50, 0), "nan inside": np.where(np.arange(100)[:, None] % 7 == 0, nan, p[:100]), "all nan": np.full((9, 2), nan), "list": [tuple(q) for q in p[:40]], "three columns": np.column_stack([p, th]), "one row": np.arange(9.0), "very long": np.vstack([p] * 300), "jumps": p[np.random.default_rng(1).permutation(n)], "huge": p * 1e9, "words": "abc", "None inside": [(1, 2), (None, 3), (4, 5)], "int": np.round(p).astype(int), "infinite": np.where(np.arange(n)[:, None] == 9, inf, p)}
    for name, w in ways.items():
        check(view + " trail " + name, lambda: [s.draw(good, view, w, None)]); check(view + " plan " + name, lambda: [s.draw(good, view, None, w)])
    for name, q in {"given": (p[50, 0], p[50, 1], th[50]), "nan": (nan, 0, 0), "far": (1e6, 1e6, 0), "array": np.array([p[9, 0], p[9, 1], 1.0]), "short": (1, 2), "none inside": (None, None, None)}.items():
        check(view + " start " + name, lambda: [s.draw(good, view, None, None, q)])
    check(view + " every direction and place", lambda: [s.draw(dict(good, x=x, y=y, th=a), view, p, None) for a in np.arange(0, 6.3, 0.21) for x, y in ((0, 0), (35, 50), (70, 100), (90, -20), (-200, 300))])


def board(**k):
    q = dict(mid=b.mid, left=b.left, right=b.right, dash=b.dash, paper=b.paper); q.update(k)
    return types.SimpleNamespace(**{a: v for a, v in q.items() if v is not None})


boards = {"no paper": board(paper=None), "no dashes": board(dash=np.zeros((0, 4))), "empty list of dashes": board(dash=[]), "no dash": board(dash=None), "5 columns": board(dash=np.column_stack([b.dash, b.dash[:, 0]])), "lists": board(mid=b.mid.tolist(), left=b.left.tolist(), right=b.right.tolist(), dash=b.dash.tolist()),
          "few points": board(mid=b.mid[::60], left=b.left[::60], right=b.right[::60]), "other lengths": board(left=b.left[::2], right=b.right[::3]), "small": board(mid=b.mid / 5, left=b.left / 5, right=b.right / 5), "large": board(mid=b.mid * 5, left=b.left * 5, right=b.right * 5), "far from 0": board(mid=b.mid + 900, left=b.left + 900, right=b.right + 900), "closed": board(mid=np.vstack([b.mid, b.mid[:1]]), left=np.vstack([b.left, b.left[:1]]), right=np.vstack([b.right, b.right[:1]])), "numpy paper": board(paper=np.array([200, 190, 250], np.uint8)), "size given": board(size=(70, 100)), "strange size": board(size=(nan, 3)), "same points twice": board(left=np.repeat(b.left, 2, 0), right=np.repeat(b.right, 2, 0), mid=np.repeat(b.mid, 2, 0))}
for name, q in boards.items():
    def f():
        t = car3d.Scene(q)
        for view in ("behind", "above"):
            m = np.asarray(q.mid, float)
            for i in (0, len(m) // 3, len(m) // 2):
                yield t.draw(dict(x=m[i, 0], y=m[i, 1], th=1.0, steer=0, v=30), view, m, m[:20])
    check("board " + name, f)
for f in sorted(Path(HERE, "maps").glob("*/*.npz")):
    for rev in (False, True):
        def g():
            q = Board(f.stem)
            if rev: q.mid, q.left, q.right = q.mid[::-1], q.right[::-1], q.left[::-1]
            t = car3d.Scene(q); r, a = drive(q); m = len(r)
            for k in range(0, m, 11):
                yield t.draw(dict(x=r[k, 0], y=r[k, 1], th=a[k], steer=0.1, v=50), "behind" if k % 2 else "above", r[:k + 1], r[k:k + 30])
        check("map %s %s" % (f.stem, "reverse" if rev else ""), g)
print("%d cases, %d bad; the 3D world: %s" % (done, bad, world3d._state.get("broken", "works")))
