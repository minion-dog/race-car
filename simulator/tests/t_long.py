"""Ten minutes without a break on the hidden desktop: a visitor who jumps from page to page, drives, draws, plays, and clicks wildly. t_long.py [seconds]"""
import collections
import math
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from win import *

MOST, r = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0, random.Random(5)
u.SendMessageTimeoutW.argtypes = [W.H, W.ctypes.c_uint, W.ctypes.c_size_t, W.ctypes.c_ssize_t, W.ctypes.c_uint, W.ctypes.c_uint, W.H]
OUT = HERE / "tests" / "out" / "long"
v, t0, done, waits, most, ended = Visitor("start", out=OUT), time.time(), collections.Counter(), [], 0, 0


def wheel():
    u.PostMessageW(v.inner, WHEEL, (r.choice([-120, 120, -360]) & 0xFFFF) << 16, (400 << 16) | 700)
    time.sleep(0.05)


def memory():
    out = subprocess.run(["tasklist", "/FI", "PID eq %d" % v.p.pid, "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return int("0" + "".join(c for c in out.split('","')[-1] if c.isdigit())) // 1024


def answer():
    """How long the window needs to answer"""
    t, q = time.perf_counter(), W.ctypes.c_size_t()
    ok = u.SendMessageTimeoutW(v.w[0], 0, 0, 0, 2, 8000, W.ctypes.byref(q))
    waits.append(1000 * (time.perf_counter() - t) if ok else 8000.0)


def maps():
    v.press("1", 0.4)
    for _ in range(r.randint(1, 5)):
        r.choice([lambda: v.press(r.choice(["left", "right", "up", "down"]), 0.1), lambda: v.click(r.choice([800, 980, 1160]), 76, 0.2), wheel])()


def drive():
    """The program or the visitor drives, all views, all speeds"""
    maps()
    v.click(r.choice([420, 660, 890, 1120]), r.choice([230, 430]), 1.0)
    v.press(r.choice("12"), 0.2)
    if r.random() < 0.3:
        v.press("3", 0.3)
    v.click(280, 500, r.choice([0.2, 1.0, 3.5]))
    v.hold(up=True, left=r.random() < 0.3)
    end = time.time() + r.choice([1, 4, 10, 25])
    while time.time() < end:
        r.choice([lambda: v.click(r.choice([376, 473, 570, 664, 714, 764, 848]), 694, 0.2), lambda: v.press(r.choice(["0", "1", "2", "4", " "]), 0.2), lambda: v.click(r.randint(340, 900), r.randint(200, 600), 0.1)])()
        answer()
    v.hold(up=False, left=False)
    v.press(ESC, 0.4)


def draw():
    maps()
    v.click(168, 380, 0.4)
    a, b, n, f = r.uniform(120, 420), r.uniform(80, 210), r.randint(2, 4), r.uniform(0, 60)
    v.drag([(int(640 + a * math.cos(q)), int(350 + b * math.sin(q) + f * math.sin(n * q))) for q in np.linspace(0, 6.1, 70)])
    for _ in range(4):
        v.click(r.choice([110, 260, 410]), 670, 0.15)
        v.drag([(int(640 + a) + k, 350) for k in range(0, 40, 4)])


def films():
    v.press("2", 0.6)
    for _ in range(r.randint(0, 4)):
        r.choice([lambda: v.press(r.choice(["left", "right", "up", "down", " "]), 0.1), wheel])()
    v.click(r.choice([180, 480, 790, 1100]), r.choice([260, 440]), 0.8)
    for _ in range(r.randint(2, 14)):
        r.choice([lambda: v.press(r.choice(["left", "right", "up", "down", " ", ENTER, BACK]), 0.2), lambda: v.click(r.randint(455, 1070), 697, 0.3), lambda: v.click(r.choice([88, 134, 184, 234, 280, 1120, 1248]), 697, 0.2)])()
        answer()
    v.press(ESC, 0.4)


def wild():
    """Clicks anywhere, twenty in a second"""
    v.press(r.choice("12"), 0.3)
    for _ in range(40):
        v.click(r.randint(0, 1279), r.randint(110, 719), 0.0)
        if r.random() < 0.3:
            v.press(r.choice(["left", "right", "up", "down", " ", ENTER, "1", "2", "3", "0", BACK]), 0.0)
    answer()


m0, mem = memory(), []
while time.time() - t0 < MOST:
    what = r.choice([drive, drive, draw, films, films, wild])
    what()
    done[what.__name__] += 1
    answer()
    most = max(most, len(v.programs()))
    for _ in range(3):                                              # back to the first page: BACK is at the same place everywhere
        v.click(92, 54, 0.15)
    if what is wild:                                                # nobody knows which page that was
        v.press(ESC, 0.3)
        for _ in range(3):
            if v.alive():
                v.click(92, 54, 0.15)
    if not v.alive():
        print("%5.0f s  the program ended, code %s %s" % (time.time() - t0, v.p.returncode, "(ESC on the first page)" if v.p.returncode == 0 else "BAD " + (v.p.stdout.read() or "")[-1500:]), flush=True)
        ended += 1
        v = Visitor("start", out=OUT)
    if sum(done.values()) % 6 == 0:
        mem.append(memory())
        print("%5.0f s  %s  memory %d MB, processes now %d, longest wait %.0f ms, trouble %s" % (time.time() - t0, dict(done), mem[-1], len(v.programs()), max(waits), (HERE / "trouble.txt").exists()), flush=True)
v.photo("end")
time.sleep(0.8)
print("rounds %s in %.0f s; ended by itself or by ESC %d times; at most %d processes; memory %d MB at the start, then %s" % (dict(done), time.time() - t0, ended, most, m0, mem))
print("window answers: middle %.0f ms, 95 of 100 under %.0f ms, longest %.0f ms (%d times asked)" % (np.median(waits), np.quantile(waits, 0.95), max(waits), len(waits)))
said, left = v.quit()
print("said:", said[-1500:], "| left:", left, "| exit code", v.p.returncode, "| trouble.txt:", (HERE / "trouble.txt").exists())
