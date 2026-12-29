"""The first page: the car drives its laps on the board in the room, and two plates on race blue ask what you want to do"""
import math
import time

import cv2
import numpy as np

import boards
import extras_page
import motion
import options
import world3d
import ui
import virtual_page
from settings_page import gear

ASIDE, VEIL = 250, 860                                              # so far to the right the picture is moved; from VEIL on there is only the picture (pixels)
SHOW, SPEED = "real/easy14", 42.0                                    # the board that is shown, and how fast the car drives on it (cm/s)
CARDS = [("extras", "RACE THE REAL CAR", "Choose the extras, then START.", "Your real car drives on the road."),
         ("maps", "DRIVE A MAP", "Choose a road, or draw your own.", "The real driving program drives it."),
         ("replays", "PAST DRIVES", "See every drive of the real car again,", "with its speed, steering and laps."),
         ("virtual", "VIRTUAL CAR", "Several cars at once: ghosts or a race.", "Your phone or another PC can drive too.")]


class Page:
    def __init__(self, app, sorry=False):
        """sorry: another page has failed, say so"""
        self.app, self.scene, self.t0, self.sorry = app, None, time.perf_counter(), sorry
        there = dict(extras=extras_page.there(), virtual=virtual_page.there())
        self.links, self.came = [q for q in CARDS if there.get(q[0], True)], time.perf_counter()      # alone, without the race program and the Virtual Car, the simulator has two plates
        n = len(self.links)
        high, step, top = {2: (172, 196, 232), 3: (122, 134, 220)}.get(n, (92, 102, 214))
        self.cards = [ui.Button("", 60, top + step * k, 452, high) for k in range(n)]
        self.sound = ui.Button("      SETTINGS", 196, 640, 180, 42, size=19)
        self.bye = ui.Button("QUIT", 60, 640, 120, 42, size=19)
        self.chosen = 0
        self.paint, self.hole, self.stripes = side()
        rng = np.random.default_rng(2)
        self.streaks = [(float(rng.uniform(0, 1100)), int(rng.integers(8, 712)), int(rng.integers(90, 260)), float(rng.uniform(260, 620))) for _ in range(13)]      # start, height, length, pixels per second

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
        if self.scene not in ("soon", "none") and not self.scene.aside:      # the car drives on the right side of the window
            img = np.hstack([img[:, :ASIDE], img[:, :-ASIDE]])
        q, paint, t = img[:, :VEIL], self.paint.copy(), time.perf_counter() - self.t0
        for x, y, long, fast in self.streaks:                       # lines of speed rush past on the blue
            x = VEIL + 260 - (x + fast * (t if options.get("motion") else 0)) % (VEIL + 520)
            cv2.fillConvexPoly(paint, ui.slant(x, x + long, y, y + 3), ui.LIGHT, cv2.LINE_AA, 4)
        cv2.copyTo(self.paint, self.stripes, paint)
        cv2.multiply(q, self.hole, dst=q, scale=1 / 255)
        cv2.add(q, paint, dst=q)
        ui.text(img, "RACE SIMULATOR", 58, 116, 46, ui.TEXT, 700, face=ui.ITALIC)
        ui.chequers(img, 62, 134, 448, 8)
        for k, words in enumerate(("A small camera car that learns a road", "from its own camera, then races on it")):
            ui.text(img, words, 62, 178 + 24 * k, 18, ui.SOFT, 500)
        low = self.cards[0].h < 150                                 # three or four plates: their words stand closer together
        first, second, third, big, small, box = (62, 102, 128, 42, 18, 18) if not low else (48, 77, 99, 28, 17, 18) if self.cards[0].h > 100 else (36, 59, 79, 26, 16, 12)
        for k, (place_, (_, name, one, two)) in enumerate(zip(self.cards, self.links)):
            near, key = place_.inside(*self.app.at), str(k + 1)
            b = ui.Button("", place_.x + motion.slide(time.perf_counter() - self.came, 0.09 * k), place_.y, place_.w, place_.h)      # it slides in from the left
            if near:
                self.chosen = k
            y, on = b.y - (3 if near else 0), k == self.chosen
            b.plate(img, y, ui.YELLOW if on else ui.PAPER, ui.WHITE if near else None if on else ui.EDGE, 8 if near else 5)
            ink, soft = (ui.INK, ui.INK) if on else (ui.TEXT, ui.SOFT)
            ui.text(img, name, b.x + (40 if low else 46), y + first, big, ink, 700, face=ui.ITALIC)
            ui.text(img, one, b.x + 34, y + second, small, soft, 550)
            ui.text(img, two, b.x + 29, y + third, small, soft, 550)
            cv2.rectangle(img, (b.x + b.w - 60, y + box), (b.x + b.w - 30, y + box + 30), ink, 2, cv2.LINE_AA)
            ui.text(img, key, b.x + b.w - 45, y + box + 23, 21, ink, 700, "center")
        self.bye.draw(img, self.app.at)
        self.sound.draw(img, self.app.at)
        gear(img, 224, 661, 14, ui.TEXT)
        ui.text(img, "1 to %d = plates" % len(self.links), 390, 658, 15, ui.SOFT, 500)
        ui.text(img, "S = settings", 390, 677, 15, ui.SOFT, 500)
        if self.sorry:
            ui.sheet(img, 640, 20, 600, 54, ui.PAPER, 5, ui.ALERT)
            ui.text(img, "!  That page had a problem. Please try it once more.", 940, 53, 18, ui.ALERT, 650, "center")
        return img

    # ---- what the visitor does
    def open(self, k):
        self.app.go(self.links[k][0])

    def key(self, k):
        if ord("1") <= k < ord("1") + len(self.links):
            self.open(k - ord("1"))
        elif k in (ui.UP, ui.DOWN, ui.LEFT, ui.RIGHT):
            self.chosen = (self.chosen + (1 if k in (ui.DOWN, ui.RIGHT) else -1)) % len(self.links)
        elif k in (ord("m"), ord("M")):
            self.app.go("sound")
        elif k in (ord("s"), ord("S")):
            self.app.go("settings")
        elif k in (ui.ENTER, ui.SPACE):
            self.open(self.chosen)
        elif k == ui.ESC:
            self.app.quit()

    def mouse(self, event, x, y, flags):
        for k, b in enumerate(self.cards):
            if b.hit(event, x, y):
                self.open(k)
                return
        if self.sound.hit(event, x, y):
            self.app.go("settings")
        elif self.bye.hit(event, x, y):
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


def side():
    """The painted left side: race blue with a slanted edge, along it a dark, a yellow and a red stripe. (paint, how much of the 3D world stays (0 to 255), where the stripes are)"""
    paint, solid, stripes = ui.floor()[:, :VEIL].copy(), np.zeros((720, VEIL), np.uint8), np.zeros((720, VEIL), np.uint8)
    cv2.fillConvexPoly(solid, ui.slant(-600, 806), 255, cv2.LINE_AA, 4)
    for x0, x1, color in ((690, 742, ui.DEEP), (742, 782, ui.YELLOW), (788, 806, ui.RED)):
        cv2.fillConvexPoly(paint, ui.slant(x0, x1 + 4 if color == ui.RED else x1), color, cv2.LINE_AA, 4)
    cv2.fillConvexPoly(stripes, ui.slant(688, 830), 255, cv2.LINE_8, 4)
    solid = cv2.cvtColor(solid, cv2.COLOR_GRAY2BGR)
    return cv2.multiply(paint, solid, scale=1 / 255), 255 - solid, stripes
