"""The first page: the car drives its laps on the board in the room, and two sheets of paper ask what you want to do"""
import math
import time

import cv2
import numpy as np

import boards
import world3d
import ui

ASIDE, PLAIN, VEIL = 250, 400, 730                                 # so far to the right the picture is moved; to its left is plain light up to PLAIN, from VEIL on only the picture (pixels)
SHOW, SPEED = "real/easy14", 42.0                                    # the board that is shown, and how fast the car drives on it (cm/s)
CARDS = [("maps", "1", "DRIVE A MAP", "Choose a road, or draw your own.", "The real driving program drives it."),
         ("replays", "2", "PAST DRIVES", "See every drive of the real car again,", "with its speed, steering and laps.")]


class Page:
    def __init__(self, app, sorry=False):
        """sorry: another page has failed, say so"""
        self.app, self.scene, self.t0, self.sorry = app, None, time.perf_counter(), sorry
        self.cards = [ui.Button("", 60, 232 + 196 * k, 452, 172) for k in range(2)]
        self.bye = ui.Button("QUIT", 60, 640, 120, 42, size=19)
        self.chosen = 0
        a = np.clip((VEIL - np.arange(VEIL)) / (VEIL - PLAIN), 0, 1)
        a = np.repeat((a * a * (3 - 2 * a))[None, :, None], 720, 0)
        self.light, self.hole = np.clip(a * ui.floor()[:, :VEIL], 0, 255).astype(np.uint8), np.repeat(np.round(255 * (1 - a)).astype(np.uint8), 3, 2)

    # ---- the picture
    def world(self):
        """The board with the car, seen by the flying camera. The first picture of all is only the floor: so the window is there at once"""
        if self.scene is None:
            self.scene = "soon"
            world3d.begin()
            return ui.floor().copy()
        if self.scene == "soon":
            if not world3d.prepare():                               # room and car come onto the graphics card, a piece with every picture
                return ui.floor().copy()
            m = boards.find(SHOW) or next(iter(boards.all_maps()), None)
            self.board = m and m.board()
            self.scene, self.t0 = world3d.Scene(self.board) if m else "none", time.perf_counter()
            self.way = []
            if m and world3d.the_card() is not None:                # the new world can look past the car
                self.scene.aside = ASIDE
        if self.scene == "none":                                    # somebody has emptied the folder of the maps
            return ui.floor().copy()
        b, s = self.board, (time.perf_counter() - self.t0) * SPEED
        x, y, th = place(b, s)
        nose = place(b, s + 9)[2]
        steer = max(-1.0, min(1.0, -3.2 * math.remainder(nose - place(b, s - 1)[2], 2 * math.pi)))
        self.way = [place(b, s - 1.5 * k)[:2] for k in range(60, -1, -1)]
        return self.scene.draw(dict(x=x, y=y, th=th, steer=steer, v=SPEED), "behind", np.array(self.way), None, b.start)

    def draw(self):
        img = self.world()
        if self.scene not in ("soon", "none"):                      # the car drives on the right side of the window; to the left the picture goes over into plain light floor
            if not self.scene.aside:
                img = np.hstack([img[:, :ASIDE], img[:, :-ASIDE]])
            q = img[:, :VEIL]
            cv2.multiply(q, self.hole, dst=q, scale=1 / 255)
            cv2.add(q, self.light, dst=q)
        ui.text(img, "RACE SIMULATOR", 58, 116, 45, ui.INK, 700, face=ui.ITALIC)
        ui.chequers(img, 62, 134, 448, 8)
        for k, words in enumerate(("A small camera car that learns a road", "from its own camera, then races on it")):
            ui.text(img, words, 62, 178 + 24 * k, 18, ui.SOFT, 500)
        for k, (b, (_, key, name, one, two)) in enumerate(zip(self.cards, CARDS)):
            near = b.inside(*self.app.at)
            if near:
                self.chosen = k
            y, on = b.y - (3 if near else 0), k == self.chosen
            ui.sheet(img, b.x, y, b.w, b.h, (255, 255, 255) if near else ui.PAPER, 8 if near else 5, ui.EDGE)
            cv2.rectangle(img, (b.x, y), (b.x + 9, y + b.h - 1), ui.YELLOW if on else ui.EDGE, -1)
            ui.text(img, name, b.x + 34, y + 62, 40, ui.INK, 700, face=ui.ITALIC)
            ui.text(img, one, b.x + 36, y + 102, 19, ui.SOFT, 500)
            ui.text(img, two, b.x + 36, y + 128, 19, ui.SOFT, 500)
            cv2.rectangle(img, (b.x + b.w - 50, y + 18), (b.x + b.w - 20, y + 48), ui.INK if on else ui.PALE, 2, cv2.LINE_AA)
            ui.text(img, key, b.x + b.w - 35, y + 41, 21, ui.INK if on else ui.SOFT, 700, "center")
        self.bye.draw(img, self.app.at)
        ui.text(img, "Click a sheet, or press 1 or 2", 208, 667, 17, ui.SOFT, 500)
        if self.sorry:
            ui.sheet(img, 640, 20, 600, 54, ui.PAPER, 5, ui.ALERT)
            ui.text(img, "!  That page had a problem. Please try it once more.", 940, 53, 18, ui.ALERT, 650, "center")
        return img

    # ---- what the visitor does
    def open(self, k):
        self.app.go(CARDS[k][0])

    def key(self, k):
        if k in (ord("1"), ord("2")):
            self.open(k - ord("1"))
        elif k in (ui.UP, ui.DOWN, ui.LEFT, ui.RIGHT):
            self.chosen = 1 - self.chosen
        elif k in (ui.ENTER, ui.SPACE):
            self.open(self.chosen)
        elif k == ui.ESC:
            self.app.quit()

    def mouse(self, event, x, y, flags):
        for k, b in enumerate(self.cards):
            if b.hit(event, x, y):
                self.open(k)
                return
        if self.bye.hit(event, x, y):
            self.app.quit()

    def close(self):
        pass


def place(b, s):
    """(x, y, heading) on the middle of the road after s cm"""
    k = s / b.lap % 1.0 * b.n
    i, f = int(k) % b.n, k % 1.0
    j = (i + 1) % b.n
    p = b.mid[i] + f * (b.mid[j] - b.mid[i])
    return float(p[0]), float(p[1]), float(b.th[i] + f * math.remainder(b.th[j] - b.th[i], 2 * math.pi))
