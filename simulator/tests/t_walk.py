"""A visitor goes through the whole program on the hidden desktop: every page there and back, every button, every key. t_walk.py"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from win import *

v, t0, checks = Visitor("start", out=HERE / "tests" / "out" / "walk"), time.time(), []
results, mine = HERE / "results.json", HERE / "maps" / "mine"


def wheel(turn):
    u.PostMessageW(v.inner, WHEEL, (turn & 0xFFFF) << 16, (400 << 16) | 700)
    time.sleep(0.1)


def same(a, b):
    return a is not None and b is not None and a.shape == b.shape and float(np.abs(a.astype(int) - b).mean())


def check(name, good):
    checks.append((name, bool(good)))
    print("%5.1f s  %-52s %s" % (time.time() - t0, name, "good" if good else "BAD"), flush=True)


def look(name, small=None):
    img = v.photo(name)
    check("picture " + name, v.alive() and img is not None and img.std() > 5)
    return img


print("window after %.2f s" % v.came)
time.sleep(1.2)
a = look("01_start")
v.press("1", 1.0)
b = look("02_maps")
check("1 opens the maps", same(a, b) > 5)
v.press(ESC, 0.5)
v.click(280, 510, 1.5)
c = look("03_replays")
v.click(92, 54, 0.6)
v.click(280, 320, 1.2)
check("a click on the first sheet opens the maps", same(v.photo("tmp"), b) < 8)
v.click(1160, 76, 0.8)
look("04_practice")
v.click(800, 76, 1.8)                                             # until the list has stopped gliding
a = v.photo("tmp")
for i in range(3):
    wheel(-120)
time.sleep(0.8)
b = v.photo("tmp")
check("the wheel moves the list down", same(a, b) > 3)
for i in range(3):
    wheel(120)
time.sleep(0.8)
check("the wheel moves it up again (difference %.2f)" % same(a, v.photo("tmp")), same(a, v.photo("tmp")) < 3)
v.click(168, 380, 0.8)
look("05_draw")
# ---- draws a road
P = [(640 + 330 * math.cos(q), 350 + 170 * math.sin(q) + 34 * math.sin(3 * q)) for q in np.linspace(0, 6.1, 90)]
v.drag([(int(x), int(y)) for x, y in P])
look("06_road")
v.click(410, 670, 0.4)
v.click(110, 670, 0.4)
v.click(260, 670, 0.4)
v.press(BACK, 0.4)
before = len(list(mine.glob("*.npz"))) if mine.exists() else 0
v.click(1095, 670, 2.0)
check("SAVE AND DRIVE has saved the road", mine.exists() and len(list(mine.glob("*.npz"))) == before + 1)
look("07_choose_mine")
v.press("3", 0.8)
v.press("3", 0.8)
v.click(280, 500, 1.0)
look("08_count")
time.sleep(5.0)
look("09_warmup_behind")
v.click(570, 694, 0.7)
look("10_above")
v.click(473, 694, 0.7)
look("11_camera")
v.click(376, 694, 0.4)
v.click(764, 694, 1.0)
v.click(714, 694, 0.4)
v.click(848, 694, 0.6)
look("12_pause")
v.press(SPACE, 0.3)
v.press("0", 0.4)
v.press("4", 0.3)
print("processes while driving", len(v.programs()))
v.click(922, 694, 1.2)
look("13_my_map_in_list")
check("no process after EXIT", len(v.programs()) == 0)
# ---- deletes it again: the small x, KEEP IT, then DELETE
v.press(BACK, 0.5)
look("14_delete")
v.click(750, 420, 0.4)
check("KEEP IT keeps it", len(list(mine.glob("*.npz"))) == before + 1)
v.press(BACK, 0.4)
v.click(530, 420, 0.8)
check("DELETE deletes it", len(list(mine.glob("*.npz"))) == before)
# ---- a whole race on Easy pink at 4x, then AGAIN, CHANGE, OTHER MAP
v.press(ESC, 0.5)
v.press("1", 1.0)
v.click(890, 220, 2.0)
look("15_choose_pink")
v.press(ENTER, 2.6)
v.press("4", 0.2)
t, end = time.time(), False
shown = False
while time.time() - t < 110 * SLOW:
    time.sleep(0.5)
    if not shown and time.time() - t > 14:
        shown = look("16_race") is not None
    b, g, red = v.photo("tmp")[605, 345].astype(int)                # the yellow button AGAIN
    if red > 200 and g > 170 and b < 110:
        end = True
        break
check("the race is over, there is a result (%.0f s)" % (time.time() - t), end and results.exists())
print("  ", results.read_text().replace("\n", " ") if results.exists() else "")
time.sleep(0.8)
look("17_result")
v.click(430, 590, 3.5)
look("18_again")
v.press(ESC, 0.8)
# ---- the visitor drives
v.press(ENTER, 1.5)
v.click(660, 500, 0.3)
v.press("2", 1.0)
look("19_you")
v.press(ENTER, 3.6)
look("20_you_ready")
v.press("4", 0.1)
v.hold(up=True)
seen = False
for i in range(24):
    time.sleep(0.25)
    img = v.photo("21_warning")
    seen = seen or ((img[300:420, 400:880, 2] > 150) & (img[300:420, 400:880, 1] < 110)).mean() > 0.12
    if seen:
        break
check("the big warning comes when it leaves the road", seen)
v.hold(up=False)
time.sleep(0.3)
v.mouse(DOWN, 900, 400, True)
time.sleep(0.8)
v.mouse(UP, 900, 400)
look("22_you_mouse")
v.press(ESC, 0.8)
check("no process left in the list", len(v.programs()) == 0)
v.press(ESC, 0.6)
# ---- past drives
v.press("2", 2.0)
v.press(SPACE, 1.0)
look("23_best_first")
v.press(SPACE, 0.6)
v.press("right", 0.3); v.press("down", 0.3); v.press("up", 0.3); v.press("left", 0.3)
v.click(790, 260, 2.0)
a = look("24_play")
v.press(SPACE, 0.4)
a, b = v.photo("tmp"), v.photo("tmp")
v.press("right", 0.5); v.press("right", 0.5); v.press("left", 0.5)
look("25_jump")
v.press("up", 0.2); v.press("down", 0.2); v.press("down", 0.2); v.press("up", 0.2)
v.click(900, 697, 0.6)
look("26_bar")
v.press(SPACE, 0.3)
v.click(1074, 697, 2.5)
look("27_end")
v.click(518, 478, 1.0)
v.press(ENTER, 0.8)
v.press(BACK, 0.8)
for x in (32,):
    v.click(x, 697, 0.8)
look("28_list_again")
v.press(ESC, 0.8)
look("29_start_again")
v.click(120, 660, 1.5)
check("QUIT ends the program", not v.alive())
if v.alive():
    print(v.quit())
else:
    print("exit code", v.p.returncode, "| said:", v.p.stdout.read()[-1500:])
check("nothing in trouble.txt", not (HERE / "trouble.txt").exists())
print("%d of %d good; BAD: %s" % (sum(g for _, g in checks), len(checks), [n for n, g in checks if not g]))
