r"""Race Simulator: the real driving program drives on a map on the screen, on any map or one you draw yourself; and all past drives can be played again.
A double-click on "Race Simulator.bat" starts it.   studio.py [page] = begin with that page (only for testing)"""
import ctypes
import importlib
import multiprocessing as mp
import sys
import time
import traceback
from ctypes import wintypes
from pathlib import Path

import cv2

import ui

TITLE, W, H, FPS = "Race Simulator", 1280, 720, 60
PAGES = {"start": "start_page", "maps": "maps_page", "draw": "draw_page", "drive": "drive_page", "replays": "replays_page", "play": "play_page", "extras": "extras_page", "sound": "sound_page", "settings": "settings_page", "virtual": "virtual_page"}
TROUBLE = Path(__file__).resolve().parent / "trouble.txt"           # what went wrong, for the one who has to repair it


def free_screen():
    """How much of the picture fits on this screen, without the bar of Windows and the frame of the window (1 = all of it)"""
    r = wintypes.RECT()
    if not ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0):
        return 1.0
    return max(min(1.0, (r.right - r.left - 16) / W, (r.bottom - r.top - 40) / (H + ui.Strip.HIGH)), 0.4)


class App:
    """The window and the page it shows. Every page is a file with a class Page(app, **what):
    draw() gives the picture (1280 x 720, BGR), key(k) gets every key (codes of cv2.waitKeyEx), mouse(event, x, y, flags) every move and click, close() when another page comes.
    A page that fails never takes the window away: the start page comes back and says so."""

    def __init__(self):
        self.page, self.name, self.running, self.at, self.failed = None, "", True, (0, 0), []
        self.strip = ui.Strip(((ui.ESC, "ESC", "back"), (ui.SPACE, "SPACE", "pause"), (ui.ENTER, "ENTER", "go")))      # for whoever uses only the mouse
        self.title, self.slow, self.hidden, self.music = TITLE, False, False, None      # slow: a race is on in its own window, this one needs only four pictures a second; hidden: it is not on the screen meanwhile
        try:
            import music
            self.music = music.Music()
        except Exception:                                           # then without music
            self.note()

    def go(self, name, **what):
        """Shows another page: app.go("drive", board="maps/real/camel.npz")"""
        old, self.page = self.page, None
        if old is not None:
            self.safe(old.close)
        try:
            self.page, self.name = importlib.import_module(PAGES[name]).Page(self, **what), name
        except Exception:
            if name == "start":                                     # then nothing can be shown any more
                raise
            self.note()
            self.go("start", sorry=True)

    def note(self):
        """Writes down what went wrong. The same page failing again and again ends the program"""
        self.failed = [t for t in self.failed if time.time() - t < 10] + [time.time()]
        words = "%s   page %s\n%s\n" % (time.strftime("%d.%m.%Y %H:%M:%S"), self.name, traceback.format_exc())
        print(words, flush=True)
        try:
            with open(TROUBLE, "a", encoding="utf-8") as f:
                f.write(words)
        except OSError:
            pass
        if len(self.failed) > 5:
            raise SystemExit("The program fails again and again, see trouble.txt")

    def safe(self, what, *more):
        """Does it; when that fails the start page comes"""
        try:
            return what(*more)
        except Exception:
            self.note()
            if self.page is not None:
                bad, self.page = self.page, None
                try:
                    bad.close()
                except Exception:
                    pass
                self.go("start", sorry=True)

    def quit(self):
        self.running = False

    def mouse(self, event, x, y, flags, _=None):
        self.at = x, y
        k = self.strip.hit(event, x, y)
        if self.page is not None and k is not None:
            self.safe(self.page.key, k)
        elif self.page is not None and (y < H or event != cv2.EVENT_LBUTTONDOWN):
            self.safe(self.page.mouse, event, x, y, flags)

    def show(self):
        img = self.safe(self.page.draw)
        if img is not None and not self.hidden:
            cv2.imshow(TITLE, self.strip.under(img, self.at))

    def run(self, name="start"):
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        k = free_screen()
        cv2.resizeWindow(TITLE, int(W * k), int((H + ui.Strip.HIGH) * k))
        self.go(name)
        self.show()
        cv2.setMouseCallback(TITLE, self.mouse)
        ctypes.windll.winmm.timeBeginPeriod(1)                      # the short waits below last as long as they say, not up to 16 ms
        due = time.perf_counter()                                   # when the next picture is wanted
        try:
            while self.running and (self.hidden or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1):
                self.show()
                now = time.perf_counter()
                due = max(due + 1 / (4 if self.slow else FPS), now)
                k = cv2.waitKeyEx(max(1, int(1000 * (due - now))))
                if k != -1:
                    self.safe(self.page.key, k)
        finally:
            ctypes.windll.winmm.timeEndPeriod(1)
            if self.page is not None:
                self.page.close()
            if self.music:
                self.music.close()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    mp.freeze_support()
    App().run(sys.argv[1] if len(sys.argv) > 1 else "start")
