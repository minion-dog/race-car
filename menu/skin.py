"""The design of the simulator for the windows of the other programs: Hand Car, Manual Car and QR Bridges look like the simulator does: the picture of the car fills the window, over it lie the instruments.
Only drawing: nothing here steers. Without the folder of the simulator there are no instruments, everything else works."""
import functools
import importlib
import re
import sys
from pathlib import Path

import cv2
import numpy as np

W, H = 1280, 720                                         # the window


def paint():
    """(ui, WayHud): the paint of all pages and the instruments, as in the simulator. The Race Car has older files with the same names: they stay what they are for it. Without the folder of the simulator there are no
    instruments (None), everything else works"""
    names, root = ("ui", "hud_art", "hud", "direction"), Path(__file__).resolve().parent.parent
    inside = hasattr(sys.modules.get("ui"), "DEEP")      # in the simulator itself they are already there
    kept, folders = {} if inside else {q: sys.modules.pop(q) for q in names if q in sys.modules}, [str(root / "simulator"), str(root / "menu")]
    sys.path[:0] = folders
    try:
        ui = importlib.import_module("ui")
        try:
            return ui, importlib.import_module("direction").WayHud
        except ImportError:
            return ui, None
    finally:
        for q in folders:
            sys.path.remove(q)
        if not inside:
            for q in names:
                sys.modules.pop(q, None)
            sys.modules.update(kept)


ui, WayHud = paint()


def line(out, words, x, y, size, room, color, weight=600):
    """One line of text in the middle of x, made smaller when it is wider than room"""
    wide = cv2.getTextSize((W, H), words, (0, 0), ui.SANS, size, weight)[2]
    ui.text(out, words, x, y, size if wide <= room else int(size * room / wide), color, weight, "center")


def plate(out, big, small, y=62):
    """The words for the person on a dark plate, at the top in the middle"""
    if big:
        size = 27 if len(big) < 42 else 21
        wide = 640 if len(big) < 42 else 700
        ui.sheet(out, 640 - wide // 2, y, wide, 74 if small else 48, lift=5)
        cv2.rectangle(out, (640 - wide // 2, y), (640 - wide // 2 + 7, y + (73 if small else 47)), ui.YELLOW, -1)
        line(out, big, 640, y + 33, size, wide - 40, ui.TEXT, 700)
        if small:
            line(out, small, 640, y + 60, 16, wide - 40, ui.SOFT, 500)


def keys(out, hands):
    """The four driving keys. A held one is yellow, has a thick white frame and a dark arrow"""
    for x, y, on, (a, b) in ((640, 592, hands.go > 0, (0, -1)), (640, 642, hands.go < 0, (0, 1)), (590, 642, hands.turn > 0, (-1, 0)), (690, 642, hands.turn < 0, (1, 0))):
        ui.glass(out, x - 22, y - 22, 44, 44, ui.YELLOW if on else ui.NIGHT, 0.9 if on else 0.6)
        cv2.rectangle(out, (x - 22, y - 22), (x + 22, y + 22), ui.WHITE, 4 if on else 1, cv2.LINE_AA)
        cv2.arrowedLine(out, (x - 11 * a, y - 11 * b), (x + 11 * a, y + 11 * b), ui.INK if on else ui.WHITE, 4, cv2.LINE_AA, tipLength=0.5)


def foot(out, words):
    """The last line of the window: which keys there are"""
    ui.glass(out, 0, 696, W, 24, ui.NIGHT, 0.7)
    line(out, words, 640, 714, 15, 1240, ui.WHITE, 500)


class Skin:
    """Takes the place of race_car.draw. driver: what drives (with v, wheel, gas, gear, go and turn), or None. Works for every window of the old kind: head = the big words, second = the smaller ones, third = the last line"""

    def __init__(self, rc, driver=None):
        self.rc, self.driver, self.hud = rc, driver, WayHud and WayHud()
        rc.draw, rc.WIDE, rc.HIGH = self.draw, W, H
        rc.Recording = functools.partial(rc.Recording, size=(W // 2, H // 2))

    def source(self):
        return "SIMULATION" if str(self.rc.CAR[0]).startswith("127.") else "REAL CAR"

    def values(self, head, road):
        """What the instruments show"""
        d, on, i = self.driver, re.match(r"YOU DRIVE +([\d.]+) s +([\d.]+) laps", head), dict(source=self.source(), flag=False, lift=20)
        if on:
            i.update(word="YOU DRIVE", time=float(on[1]), laps=float(on[2]))
        if road and road[0] is not None and len(road[0]) > 1:
            i.update(car=road[2], trail=np.array(road[0], float)[:, :2])
        if d is not None:
            i.update(v=d.v, steer=-d.wheel, throttle=(d.gas - 128) / 127, gear="%d of 6" % d.gear)
        return i

    def show(self, img, i):
        """The picture of the car as big as the window, with the instruments"""
        big = cv2.resize(img, (W, H))
        return self.hud.draw(big, i) if self.hud else big

    def no_picture(self, head, second):
        """There was no picture of the car yet: the blue floor of the simulator, not a black window"""
        out = ui.floor().copy()
        ui.sheet(out, 240, 230, 800, 200, lift=8)
        ui.chequers(out, 240, 230, 800, 10)
        ui.text(out, head, 640, 328, 44 if len(head) < 26 else 28, ui.TEXT, 700, "center", ui.ITALIC)
        for k, (words, *_) in enumerate(second[:1]):
            line(out, words, 640, 378 + 30 * k, 22, 740, ui.SOFT, 550)
        return out

    def draw(self, img, head, color, second, third="", marks=(), road=None):
        if not img.any():
            out = self.no_picture(head, second)
        else:
            out = self.show(img, self.values(head, road))
            if self.driver is not None:
                keys(out, self.driver)
            if not head.startswith("YOU DRIVE"):
                plate(out, head, second[0][0] if second and not head.startswith("READY") and self.driver is None else "", 92)
        foot(out, "%s     %s" % (third, self.rc.laptop()[0]))
        return out
