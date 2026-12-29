"""The real car: choose the extras (menu/settings.py), START, and the race opens in its own window. This window waits meanwhile and comes back when the race is closed.
Only there when the folder menu lies beside the simulator (menu/pack.py puts them together)"""
import ctypes
import importlib.util
import os
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import motion
import ui

MENU = Path(__file__).resolve().parent.parent / "menu"
LOG = MENU / "last_race.txt"                                        # what the race program has said
u = ctypes.windll.user32


def there():
    return (MENU / "settings.py").exists()


def settings():
    q = importlib.util.spec_from_file_location("extras_settings", MENU / "settings.py")
    out = importlib.util.module_from_spec(q)
    q.loader.exec_module(out)
    return out


def windows():
    """The windows of OpenCV on this screen: {number: title}"""
    out = {}

    def one(h, _):
        name, title = ctypes.create_unicode_buffer(60), ctypes.create_unicode_buffer(200)
        u.GetClassNameW(wintypes.HWND(h), name, 60)
        if "HighGUI" in name.value and u.IsWindowVisible(wintypes.HWND(h)):
            u.GetWindowTextW(wintypes.HWND(h), title, 200)
            out[h] = title.value
        return True

    u.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(one), 0)
    return out


class Page:
    def __init__(self, app):
        self.app, self.S, self.race, self.step, self.t, self.old, self.mine, self.log = app, settings(), None, "choose", 0.0, {}, None, None
        self.page = self.S.Page(self.S.load(), "", "BACK", motion.floor)

    # ---- the race
    def go(self):
        self.S.save(self.page.q)
        more = [q for q in os.environ.get("RACE_ARGS", "").split("|") if q]      # only for testing
        self.open(*self.S.command(self.page.q, more), LOG)

    def open(self, words, folder, env, file):
        """Starts a program that has a window of its own. What it says goes into the file"""
        self.old, self.file = windows(), file
        self.mine = next((h for h, title in self.old.items() if title == self.app.title), None)
        try:
            self.log = open(file, "w", encoding="utf-8")
            self.race = subprocess.Popen(words, cwd=folder, env=dict(env, PYTHONIOENCODING="utf-8"), stdout=self.log, stderr=subprocess.STDOUT)
        except OSError as e:
            self.over("The race could not be started (%s)." % type(e).__name__)
            return
        self.step, self.t = "starting", time.perf_counter()

    def over(self, say=""):
        """Back to the switches, with the last choice"""
        self.back()
        self.page = self.S.Page(self.S.load(), say, "BACK", motion.floor)

    def back(self):
        """The other window is closed, this one comes back"""
        if self.log:
            self.log.close()
        if self.mine and self.step == "racing":
            u.ShowWindow(wintypes.HWND(self.mine), 9)
            u.SetForegroundWindow(wintypes.HWND(self.mine))
        self.app.slow = self.app.hidden = False
        self.race, self.step, self.log = None, "choose", None

    def same_place(self):
        """The new window comes exactly where this one is, as if it were the same"""
        box = wintypes.RECT()
        if self.mine and u.GetWindowRect(wintypes.HWND(self.mine), ctypes.byref(box)):
            for h in set(windows()) - set(self.old):
                u.SetWindowPos(wintypes.HWND(h), None, box.left, box.top, 0, 0, 0x0001 | 0x0004)      # not its size, not its order

    def look(self):
        """How is the race?"""
        code = self.race.poll()
        if code is not None:
            say = ""
            if code:
                try:
                    said = [q.strip() for q in self.file.read_text(encoding="utf-8", errors="replace").splitlines() if q.strip()]
                except OSError:
                    said = []
                say = "The race stopped with a mistake: " + (said[-1] if said else "code %d" % code)
            self.over(say)
        elif self.step == "starting" and set(windows()) - set(self.old):
            self.step, self.t = "opening", time.perf_counter()
            self.same_place()
        elif self.step == "opening" and time.perf_counter() - self.t > 0.6:
            self.same_place()                                       # once more: some windows go to their own place after they have opened
            self.step, self.app.slow = "racing", True               # this window needs the laptop no more: it only looks four times a second whether the other one is still there
            if self.mine:                                          # and it goes away: one window at a time
                self.app.hidden = True
                u.ShowWindow(wintypes.HWND(self.mine), 0)

    # ---- the picture
    def draw(self):
        if self.step != "choose":
            self.look()
        if self.step == "choose":
            self.page.at = self.app.at
            return self.page.draw()
        on = [words for k, words, _ in self.S.EXTRAS if k in self.page.q["on"]] if self.page.q["driver"] == "program" else []
        return self.wait("THE RACE", "ON: " + ", ".join(on) if on else next(q[1] for q in self.S.DRIVERS if q[0] == self.page.q["driver"]), "Close the race window and you are back here.")

    def wait(self, what, line, end):
        """The picture as long as the other window comes or is open"""
        img = motion.floor() if self.step != "racing" else ui.floor().copy()
        ui.sheet(img, 240, 220, 800, 280, ui.PAPER, 8)
        ui.chequers(img, 240, 220, 800, 10)
        ui.italic(img, what + (" IS OPEN" if self.step == "racing" else " IS STARTING"), 640, 316, 50, align="center")
        ui.text(img, line, 640, 366, 20, ui.SOFT, 550, "center")
        ui.text(img, end if self.step == "racing" else "Its window comes in a few seconds.", 640, 404, 20, ui.TEXT, 550, "center")
        if self.step != "racing":
            f = (time.perf_counter() - self.t) * 0.7 % 1.0          # a small car drives along until the window is there
            ui.sheet(img, 320, 446, 640, 6, ui.EDGE, 1)
            motion.small_car(img, 330 + 600 * f, 449)
        return img

    # ---- what the visitor does
    def act(self):
        if self.page.done == "start":
            self.page.done = None
            self.go()
        elif self.page.done == "quit":
            self.S.save(self.page.q)
            self.app.go("start")

    def key(self, k):
        if self.step == "choose":
            self.page.key(k)
            self.act()

    def mouse(self, event, x, y, flags):
        if self.step == "choose":
            self.page.mouse(event, x, y, flags)
            self.act()

    def close(self):
        self.app.slow = self.app.hidden = False