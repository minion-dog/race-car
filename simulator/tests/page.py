"""Draws a page without a window and saves the picture, for looking at the design: page.py <out.png> <page> [seconds] [dict(...) for the page; at=(x, y) is the mouse, keys=[...] are pressed]"""
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    import cv2

    import studio
    import ui

    a, name, wait = studio.App(), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    what = eval(sys.argv[4]) if len(sys.argv) > 4 else {}
    a.at, keys = what.pop("at", (0, 0)), what.pop("keys", [])
    a.go(name, **what)
    t, times = time.time(), []
    while time.time() - t < wait:
        q = time.perf_counter()
        img = a.page.draw()
        times.append(1000 * (time.perf_counter() - q))
        if keys and time.time() - t > 1.0:
            a.page.key(keys.pop(0))
        time.sleep(0.005)
    cv2.imwrite(sys.argv[1], img)
    late = sorted(times[len(times) // 2:])
    print(a.name, "pictures", len(times), "second half: best %.1f middle %.1f worst %.1f ms, first %.0f ms" % (late[0], late[len(late) // 2], late[-1], times[0]))
    a.page.close()
