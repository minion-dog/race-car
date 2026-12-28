"""Drives the real program like a visitor, on the hidden desktop: starts studio.py, clicks, types, holds keys, takes pictures of the window (used by the t_win_*.py tests)"""
import os
import subprocess
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
os.environ["TEST_TITLE"] = "Race Simulator"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(HERE)]
import win_tools as W  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

u = W.u
SLOW, _sleep = float(os.environ.get("TEST_SLOW", 1)), time.sleep      # on a laptop that is busy with other things: TEST_SLOW=3 makes the visitor wait three times as long
time.sleep = lambda s: _sleep(s * SLOW)
u.FindWindowExW.argtypes, u.FindWindowExW.restype = [W.H, W.H, W.ctypes.c_wchar_p, W.ctypes.c_wchar_p], W.H
MOVE, DOWN, UP, WHEEL = 0x0200, 0x0201, 0x0202, 0x020A
ENTER, ESC, SPACE, BACK = "\r", "\x1b", " ", "\x08"
ARROW = dict(left=0x25, up=0x26, right=0x27, down=0x28)


class Visitor:
    def __init__(self, page="start", out=HERE / "tests" / "out" / "win", program=None):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.keys = shared_memory.SharedMemory(create=True, size=256)
        self.keys.buf[:256] = bytes(256)
        folder = Path(program or HERE)
        self.p = subprocess.Popen([sys.executable, "-I", str(HERE / "tests" / "start.py"), str(folder), page], env=dict(os.environ, RACE_SIM_KEYS=self.keys.name), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        t = time.time()
        self.w = W.wait_window("Race Simulator", 30)
        self.came = time.time() - t
        self.inner = u.FindWindowExW(self.w[0], None, "HighGUI class", None) or self.w[0]

    def mouse(self, what, x, y, held=False):
        u.PostMessageW(self.inner, what, 1 if held else 0, (int(y) << 16) | (int(x) & 0xFFFF))

    def move(self, x, y):
        self.mouse(MOVE, x, y)

    def click(self, x, y, wait=0.4):
        self.mouse(MOVE, x, y)
        time.sleep(0.05)
        self.mouse(DOWN, x, y, True)
        time.sleep(0.05)
        self.mouse(UP, x, y)
        time.sleep(wait)

    def drag(self, points, pause=0.004):
        """Button down at the first point, up at the last one"""
        self.mouse(DOWN, *points[0], True)
        for q in points:
            self.mouse(MOVE, *q, True)
            time.sleep(pause)
        self.mouse(UP, *points[-1])
        time.sleep(0.3)

    def press(self, key, wait=0.3):
        """A character, or the name of an arrow"""
        W.press((self.inner, 0), ARROW.get(key, key))
        time.sleep(wait)

    def hold(self, **keys):
        for k, on in keys.items():
            self.keys.buf[ARROW[k]] = int(on)

    def photo(self, name):
        W.TITLE = "Race Simulator"
        file = self.out / (name + ".png")
        said = W.photo(self.w, file)
        print("   picture %s %s" % (name, said), flush=True)
        return cv2.imread(str(file))

    def programs(self):
        """The python processes that this program has started, all generations"""
        some, new = [], [self.p.pid]
        while new:
            new = [c for q in new for c in W.children(q)]
            some += new
        return some

    def alive(self):
        return self.p.poll() is None

    def quit(self):
        """The X of the window; -> what the program has printed, and processes that are still there"""
        some = self.programs()
        W.press_x(self.w)
        try:
            said = self.p.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            self.p.kill()
            said = "DID NOT END\n" + (self.p.communicate()[0] or "")
        time.sleep(0.3)
        left = [q for q in some if W.alive(q)]
        self.keys.close()
        return said.strip(), left
