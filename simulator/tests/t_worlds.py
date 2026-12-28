"""The worlds: every one is drawn, they look different, a change is quick, and the road and the race stay the same. t_worlds.py"""
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import boards
import close3d
import drive_page
import ui
import world3d
import worlds
from worlds import WORLDS

bad = []


def check(what, good):
    print("%-75s %s" % (what, "good" if good else "BAD"))
    if not good:
        bad.append(what)


class App:
    at = -1, -1
    where = None

    def go(self, page, **_):
        self.where = page


def main():
    maps = [m for m in boards.all_maps() if m.group == "practice"]
    check("maps that are neighbours in the list stand in different worlds", all(a.world != b.world for a, b in zip(maps, maps[1:])))
    check("every world is used", {m.world for m in maps} == set(range(len(WORLDS))))
    b = maps[0].board()
    scene, (x, y, th) = world3d.Scene(b), b.start
    shots, slow = [], []
    for w in WORLDS:
        scene.world = w
        for view in ("behind", "above"):
            t = time.perf_counter()
            for _ in range(5):
                img = scene.draw(dict(x=x, y=y, th=th, steer=0.0, v=20.0, back=False), view, None, None, b.start)
            slow.append(time.perf_counter() - t)
            check("%s from %s: a picture with light and dark" % (w["name"], view), img.shape == (720, 1280, 3) and img.std() > 15 and 25 < img.mean() < 215)
            shots.append(img.astype(int))
        check("%s: sky() for the camera view" % w["name"], scene.sky(x, y, th, 462).shape == (462, 1280, 3))
    check("the card has drawn it, not the simple drawing", "broken" not in world3d._state)
    check("the first visit of a world takes less than 3 s with 5 pictures (longest: %.2f s)" % max(slow[1:]), max(slow[1:]) < 3.0)
    slow = []
    for w in WORLDS:
        t, scene.world = time.perf_counter(), w
        scene.draw(dict(x=x, y=y, th=th, steer=0.0, v=20.0, back=False), "behind", None, None, b.start)
        slow.append(time.perf_counter() - t)
    check("the second visit takes less than a second (longest: %.2f s)" % max(slow), max(slow) < 1.0)
    files = [p for p in (Path(worlds.__file__).parent / "places").glob("*.npz") if not p.name.startswith("close_")]
    check("every place has its file, none above 3 MB", all(p.stat().st_size < 3e6 for p in files) and len(files) == len({(w["place"], w.get("night", False)) for w in WORLDS if w.get("place")}))
    half = (scene.hi - scene.lo) / 2
    for w in WORLDS:
        if not w.get("place"):
            check("%s: the small things of the lab lie around" % w["name"], scene.around_in(w)[1] is None and scene.around_in(w)[0])
            continue
        c = scene.around_in(w)[1]
        rows = close3d.pieces(w["place"], w.get("night", False))["ring"]
        check("%s: own things in three rows (%s)" % (w["name"], np.bincount(rows).tolist()), c is not None and (np.bincount(rows, minlength=3) >= (9, 11, 9)).all())
        for half_ in (half, (36, 50), (31, 82), (65, 156)):
            now, again = (close3d.crowd(np.array(half_), w["place"], w.get("night", False), 5) for _ in range(2))
            p = now["v"]["pos"][:, :2] / 32767.0 * now["unit"]
            check("   paper %d x %d: %d things, none on it, the same every time" % (2 * half_[0], 2 * half_[1], len(now["lie"])), len(now["lie"]) >= 40 and not (np.abs(p) < half_).all(1).any() and np.array_equal(now["v"], again["v"]) and len(now["i"]) // 3 < 170000)
    for why, w in (("missing", dict(WORLDS[-1], name="NOWHERE", place="no_such_place")), ("damaged", dict(WORLDS[-1], name="BROKEN", place="t_damaged"))):
        junk = Path(worlds.__file__).parent / "places" / "t_damaged.npz"
        junk.write_bytes(b"this is not a place")
        try:
            scene.world = w
            for _ in range(5):
                img = scene.draw(dict(x=x, y=y, th=th, steer=0.0, v=20.0, back=False), "above", None, None, b.start)
        finally:
            junk.unlink()
        check("the file of a place is %s: the lab is shown, nothing stops" % why, "broken" not in world3d._state and np.abs(img.astype(int) - shots[1]).mean() < 2.5)
    check("all look different", all(np.abs(shots[i] - shots[j]).mean() > 4 for i in range(0, len(shots), 2) for j in range(0, i, 2)))
    scene.world = WORLDS[0]
    for _ in range(5):
        again = scene.draw(dict(x=x, y=y, th=th, steer=0.0, v=20.0, back=False), "above", None, None, b.start)
    check("back in the first world it looks as before", np.abs(again.astype(int) - shots[1]).mean() < 2.5)

    page = drive_page.Page(App(), maps[0].key)
    page.draw()
    page.draw()
    try:
        engine, world, road = page.engine, page.map.world, page.board.mid.copy()
        page.key(ord("4"))
        page.draw()
        check("key 4: the next world, the same simulator and the same road", page.map.world == (world + 1) % len(WORLDS) and page.engine is engine and np.array_equal(page.board.mid, road))
        page.mouse(1, page.b_world.x + 30, page.b_world.y + 20, 1)
        check("the button: one further", page.map.world == (world + 2) % len(WORLDS))
        page.key(ord("3"))
        page.draw()
        check("the choice stays when the direction changes", page.scene.world is WORLDS[(world + 2) % len(WORLDS)])
        page.mouse(1, page.b_back.x + 30, page.b_back.y + 20, 1)
        check("OTHER MAP beside it still works", page.app.where == "maps")
        page.key(ui.ESC)
    finally:
        page.close()
    print("BAD:", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()