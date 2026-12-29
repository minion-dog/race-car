"""Settings, behind the gear wheel of the opening page: which keys drive, the beeps of the start light, motion, music, and what the real car watches for"""
import math

import cv2
import numpy as np

import extras_page
import motion
import options
import ui
from sound_page import switch

KEYS = ("both", "BOTH"), ("arrows", "ARROWS"), ("letters", "W A S D")
ROWS = (("KEYS", "with which keys you drive in the simulator"), ("START LIGHT", "beep, beep, beep before a race"), ("MOTION", "lines, band and car behind the pages"),
        ("MUSIC", "song, volume, on or off"), ("THE REAL CAR", "signs, people, other cars, night"))


def gear(img, x, y, r, color):
    """A gear wheel: eight teeth and a hole"""
    teeth = [(q, (k + side) * math.pi / 4) for k in range(8) for q, side in ((0.74 * r, -0.32), (r, -0.2), (r, 0.2), (0.74 * r, 0.32))]
    hole = [(0.34 * r, a) for a in np.linspace(0, 2 * math.pi, 17)]
    shapes = [np.round(np.array([(x + q * math.cos(a), y + q * math.sin(a)) for q, a in part]) * 16).astype(np.int32) for part in (teeth, hole)]
    cv2.fillPoly(img, shapes, color, cv2.LINE_AA, 4)


class Page:
    def __init__(self, app):
        self.app, self.back = app, ui.Button("BACK", 40, 34, 104, 40, size=19)
        self.keys = [ui.Button(words, 640 + 192 * i, 146, 180, 50, ui.BLUE, 20) for i, (_, words) in enumerate(KEYS)]
        self.rows = [ui.Button("", 60, 130 + 98 * i, 1160, 82) for i in range(5 if extras_page.there() else 4)]

    def draw(self):
        img, at = motion.floor(), self.app.at
        self.back.draw(img, at)
        gear(img, 190, 55, 26, ui.YELLOW)
        ui.italic(img, "SETTINGS", 232, 72, 46)
        for i, (b, (name, what)) in enumerate(zip(self.rows, ROWS)):
            ui.sheet(img, b.x, b.y, b.w, b.h, ui.EDGE if b.inside(*at) else ui.PAPER, 4)
            ui.text(img, str(i + 1), b.x + 26, b.y + 52, 26, ui.BLUE, 700)
            ui.text(img, name, b.x + 66, b.y + 36, 26, ui.TEXT, 700)
            ui.text(img, what, b.x + 66, b.y + 64, 17, ui.SOFT, 500)
        for (k, _), b in zip(KEYS, self.keys):
            b.draw(img, at, options.get("keys") == k)
        for i, k in ((1, "beeps"), (2, "motion")):
            switch(img, 1108, self.rows[i].y + 23, options.get(k))
        for b in self.rows[3:]:
            ui.text(img, "OPEN", 1160, b.y + 50, 22, ui.YELLOW, 700, "center")
        ui.text(img, "In the window of the real car the arrow keys and W A S D always work, both.     ESC = back", 640, 672, 17, ui.TEXT, 600, "center")
        return img

    def do(self, i):
        if i == 0:
            names = [k for k, _ in KEYS]
            options.put(keys=names[(names.index(options.get("keys")) + 1) % len(names)])
        elif i in (1, 2):
            k = ("beeps", "motion")[i - 1]
            options.put(**{k: not options.get(k)})
        else:
            self.app.go(("sound", "extras")[i - 3])

    def key(self, k):
        if k == ui.ESC:
            self.app.go("start")
        elif ord("1") <= k < ord("1") + len(self.rows):
            self.do(k - ord("1"))

    def mouse(self, event, x, y, flags):
        for (k, _), b in zip(KEYS, self.keys):
            if b.hit(event, x, y):
                return options.put(keys=k)
        if self.back.hit(event, x, y):
            return self.app.go("start")
        for i, b in enumerate(self.rows):
            if i and b.hit(event, x, y):
                return self.do(i)

    def close(self):
        pass
