"""The worlds: every one is drawn, they look different, a change is quick, and the road and the race stay the same. t_worlds.py"""
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

import boards
import drive_page
import ui
import world3d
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
    check("a change takes less than a second (longest after the first: %.2f s)" % max(slow[1:]), max(slow[1:]) < 1.0)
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