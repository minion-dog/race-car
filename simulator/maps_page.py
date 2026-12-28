"""The list of maps: the real boards, the practice boards and the ones people have drawn; and the big tile to draw a new one"""
import math
import threading

import cv2
import numpy as np

import boards
import drive_page
import motion
import ui

GROUPS = [("real", "REAL BOARDS"), ("mine", "MY MAPS"), ("practice", "PRACTICE")]
LEFT, TOP, WIDE, HIGH, GAP, COLS = 316, 104, 218, 188, 16, 4        # the tiles: first column, first row, size, space between them, columns
PIC, HEAD, SHOWN = 118, 44, 720 - 104                               # height of the picture in a tile, height of a headline, height of the part that is seen
DRAW = 40, TOP, 256, 556                                            # the big tile: x, y, width, height


class Page:
    def __init__(self, app, show=None):
        """show: a map to begin with (its key), for example the one that was just driven"""
        self.app, self.scroll, self.goal, self.sure, self.pull = app, 0.0, 0.0, None, False
        self.tabs = [ui.Button(words, 716 + 180 * i, 58, 168, 36, size=17) for i, (_, words) in enumerate(GROUPS)]
        self.yes, self.no = ui.Button("DELETE", 430, 390, 200, 60, ui.RED, 26), ui.Button("KEEP IT", 650, 390, 200, 60, size=26)
        self.back = ui.Button("BACK", 40, 34, 104, 40, size=19)
        self.pencil = draw_tile()
        self.on = True
        self.read(show)

    def read(self, show=None):
        """The list anew; the pictures of the roads come one after the other while the page is already there"""
        self.maps, self.best = boards.all_maps(), boards.results()
        self.place, self.heads, y = [], {}, 0                       # place: (map, x, y) in the long list of all tiles
        for group, words in GROUPS:
            some = [m for m in self.maps if m.group == group]
            if some:
                self.heads[group] = y
                self.place += [(m, i % COLS * (WIDE + GAP), y + HEAD + i // COLS * (HIGH + GAP)) for i, m in enumerate(some)]
                y += HEAD + ((len(some) - 1) // COLS + 1) * (HIGH + GAP) + 10
        self.long = max(y, SHOWN)
        self.tiles, self.todo = [self.tile(m, None) for m, _, _ in self.place], list(range(len(self.place)))
        self.chosen = next((i for i, (m, _, _) in enumerate(self.place) if m.key == show), 0 if self.place else -1)
        if show:
            self.look_at_chosen()
            self.scroll = self.goal
        threading.Thread(target=self.prepare, args=([m for m, _, _ in self.place],), daemon=True).start()

    def prepare(self, maps):
        """In the background, so the page never waits: the pictures of the roads one after the other, then the instruments of the driving page"""
        for m in maps:
            if not self.on:
                return
            m.picture(WIDE, PIC)
        drive_page.instruments()

    def tile(self, m, picture):
        """One map as a sheet of paper: the road, its name, the length of a lap, the best result"""
        q = np.full((HIGH, WIDE, 3), ui.PAPER, np.uint8)
        q[:PIC] = ui.EDGE if picture is None else picture
        cv2.line(q, (0, PIC), (WIDE, PIC), ui.EDGE, 1)
        ui.text(q, m.name, 12, PIC + 28, 19 if len(m.name) < 20 else 15, ui.TEXT, 700)
        if picture is not None:
            ui.text(q, "%.1f m" % (m.lap / 100), 12, PIC + 54, 16, ui.SOFT, 500)
        best = self.best.get(m.key)
        ui.text(q, "best %.2f laps" % best["laps"] if best else "not driven yet", WIDE - 12, PIC + 54, 16, ui.TEXT if best else ui.PALE, 650 if best else 500, "right")
        if m.group == "mine":
            cv2.rectangle(q, (WIDE - 31, 5), (WIDE - 6, 30), ui.PAPER, -1)
            ui.text(q, "x", WIDE - 18, 24, 21, ui.TEXT, 700, "center")
        return q

    # ---- the picture
    def draw(self):
        for i in [i for i in self.todo if (WIDE, PIC) in self.place[i][0].tile][:3]:      # a few new pictures every time
            m = self.place[i][0]
            self.tiles[i] = self.tile(m, m.picture(WIDE, PIC))
            self.todo.remove(i)
        self.scroll += (self.goal - self.scroll) * 0.3
        ground, a = motion.floor(), int(round(self.scroll))
        img = ground.copy()
        over = self.under(*self.app.at) if self.sure is None else None
        for (group, words) in GROUPS:
            if group in self.heads and -HEAD < self.heads[group] - a < SHOWN:
                ui.text(img, words, LEFT + 2, TOP + self.heads[group] - a + 31, 23, ui.TEXT, 700, face=ui.ITALIC)
        for i, (_, tx, ty) in enumerate(self.place):
            x, y = LEFT + tx, TOP + ty - a
            if TOP - HIGH < y < 720:
                ui.sheet(img, x, y, WIDE, HIGH, ui.PAPER, 8 if i == over else 4)
                img[max(y, 0):y + HIGH, x:x + WIDE] = self.tiles[i][max(-y, 0):720 - y]
                if i == self.chosen or i == over:                   # the chosen one has a thick frame, the one under the mouse lies higher
                    k = 4 if i == self.chosen else 1
                    cv2.rectangle(img, (x - k + 1, y - k + 1), (x + WIDE + k - 2, y + HIGH + k - 2), ui.YELLOW if i == self.chosen else ui.WHITE, k)
        img[:TOP] = ground[:TOP]
        ui.stripe(img, 0, TOP - 3, 1280)
        self.back.draw(img, self.app.at)
        ui.italic(img, "CHOOSE A MAP", 164, 70, 42)
        ui.tag(img, "SIMULATION")
        for b, (group, _) in zip(self.tabs, GROUPS):
            b.on = group in self.heads
            b.draw(img, self.app.at, b.on and self.group_now() == group)
        x, y, w, h = DRAW
        ui.sheet(img, x, y, w, h, ui.PAPER, 8 if over == "draw" else 5)
        img[y:y + h, x:x + w] = self.pencil
        if self.chosen < 0 or over == "draw":
            k = 4 if self.chosen < 0 else 1
            cv2.rectangle(img, (x - k + 1, y - k + 1), (x + w + k - 2, y + h + k - 2), ui.YELLOW if self.chosen < 0 else ui.WHITE, k)
        if self.long > SHOWN:                                       # the scroll bar
            k = SHOWN / self.long
            cv2.rectangle(img, (1262, TOP + 4), (1268, 712), ui.PAPER, -1)
            cv2.rectangle(img, (1262, TOP + 4 + int(a * k)), (1268, TOP + int((a + SHOWN) * k) - 8), ui.YELLOW if self.pull else ui.WHITE, -1)
        ui.text(img, "ENTER = drive    ESC = back", DRAW[0] + DRAW[2] / 2, 692, 16, ui.SOFT, 500, "center")
        if self.sure is not None:
            img[:] = cv2.convertScaleAbs(img, alpha=0.6)
            ui.sheet(img, 390, 250, 500, 230, lift=10)
            ui.text(img, "DELETE  %s ?" % self.sure.name.upper(), 640, 316, 30, ui.TEXT, 700, "center", ui.ITALIC)
            ui.text(img, "This cannot be undone.", 640, 354, 19, ui.SOFT, 500, "center")
            self.yes.draw(img, self.app.at)
            self.no.draw(img, self.app.at)
        return img

    def group_now(self):
        """The group at the top of the screen"""
        return max((y, g) for g, y in self.heads.items() if y <= self.goal + HIGH or y == 0)[1] if self.heads else None

    def under(self, x, y):
        """What is at this place of the window: "draw", the number of a tile, or None"""
        if DRAW[0] <= x < DRAW[0] + DRAW[2] and DRAW[1] <= y < DRAW[1] + DRAW[3]:
            return "draw"
        if y < TOP:
            return None
        return next((i for i, (_, tx, ty) in enumerate(self.place) if tx <= x - LEFT < tx + WIDE and ty <= y - TOP + self.scroll < ty + HIGH), None)

    # ---- what the visitor does
    def move(self, way):
        """The list goes up or down"""
        self.goal = max(0.0, min(float(self.long - SHOWN), self.goal + way))

    def look_at_chosen(self):
        """The chosen tile comes into sight"""
        if self.chosen >= 0:
            y = self.place[self.chosen][2]
            if y - HEAD < self.goal:
                self.goal = max(float(y - HEAD), 0.0)
            elif y + HIGH + 12 > self.goal + SHOWN:
                self.goal = float(min(y + HIGH + 12 - SHOWN, self.long - SHOWN))

    def step(self, dx, dy):
        """The arrows: to the next tile in this direction; left of the first column is the big tile"""
        if self.chosen < 0:
            if dx > 0 and self.place:
                self.chosen = next((i for i, (_, _, y) in enumerate(self.place) if y >= self.goal), 0)
        else:
            _, x, y = self.place[self.chosen]
            if dx < 0 and x == 0:
                self.chosen = -1
            elif dx:
                self.chosen = max(0, min(len(self.place) - 1, self.chosen + dx))
            else:                                                   # the nearest tile in the next row
                rows = [(abs(ty - y), abs(tx - x), i) for i, (_, tx, ty) in enumerate(self.place) if (ty - y) * dy > 0]
                self.chosen = min(rows)[2] if rows else self.chosen
        self.look_at_chosen()

    def open(self, i):
        if i == "draw" or i == -1:
            self.app.go("draw")
        else:
            self.app.go("drive", board=self.place[i][0])

    def key(self, k):
        if self.sure is not None:
            if k in (ui.ENTER, ord("1")):
                self.delete()
            elif k in (ui.ESC, ui.BACKSPACE, ord("2")):
                self.sure = None
        elif k == ui.ESC:
            self.app.go("start")
        elif k in (ui.ENTER, ui.SPACE):
            self.open(self.chosen)
        elif k == ui.BACKSPACE and self.chosen >= 0 and self.place[self.chosen][0].group == "mine":
            self.sure = self.place[self.chosen][0]
        elif k in (ui.LEFT, ui.RIGHT, ui.UP, ui.DOWN):
            self.step(*{ui.LEFT: (-1, 0), ui.RIGHT: (1, 0), ui.UP: (0, -1), ui.DOWN: (0, 1)}[k])

    def delete(self):
        i = self.chosen
        boards.delete_mine(self.sure)
        self.sure = None
        self.read()
        self.chosen = min(i, len(self.place) - 1)                   # the one that is now in its place
        self.move(0)

    def mouse(self, event, x, y, flags):
        if self.sure is not None:
            if self.yes.hit(event, x, y):
                self.delete()
            elif self.no.hit(event, x, y):
                self.sure = None
            return
        if event == cv2.EVENT_MOUSEWHEEL:
            self.move(150 if flags >> 16 & 0x8000 else -150)        # the upper half of flags: how far it was turned, below 0 = towards the visitor
        elif event == cv2.EVENT_LBUTTONUP or not flags & cv2.EVENT_FLAG_LBUTTON:
            self.pull = False
        if event == cv2.EVENT_LBUTTONDOWN and x > 1254 and y > TOP or self.pull and event == cv2.EVENT_MOUSEMOVE:
            self.pull = True
            self.goal = 0.0
            self.move((y - TOP) / SHOWN * self.long - SHOWN / 2)
            return
        if self.back.hit(event, x, y):
            self.app.go("start")
            return
        for b, (group, _) in zip(self.tabs, GROUPS):
            if b.hit(event, x, y):
                self.goal = 0.0
                self.move(self.heads[group])
                self.chosen = next(i for i, (m, _, _) in enumerate(self.place) if m.group == group)
                return
        if event == cv2.EVENT_LBUTTONDOWN:
            i = self.under(x, y)
            if i is None:
                return
            if i != "draw" and self.place[i][0].group == "mine":    # the small x in the corner of an own map
                _, tx, ty = self.place[i]
                if x - LEFT > tx + WIDE - 32 and y - TOP + self.scroll < ty + 32:
                    self.chosen, self.sure = i, self.place[i][0]
                    return
            self.open(i)

    def close(self):
        self.on = False


def draw_tile():
    """The big tile: a sheet with a road that somebody is just drawing"""
    _, _, w, h = DRAW
    img, t = np.full((h, w, 3), ui.YELLOW, np.uint8), np.linspace(0, 5.35, 160)
    r = 70 + 13 * np.sin(3 * t + 0.6) + 7 * np.sin(2 * t)
    P = np.stack([w / 2 + 6 + 0.92 * r * np.cos(t - 1.2), 238 + 1.35 * r * np.sin(t - 1.2)], 1)
    dot = lambda Q: np.round(Q * 8).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillConvexPoly(img, ui.slant(190, 300, 0, h), (110, 232, 255), cv2.LINE_AA, 4)
    ui.sheet(img, 22, 92, w - 45, 292, ui.PAPER, 5)
    d = np.gradient(P, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.hypot(*d.T)[:, None]
    dots = [dot(P + side * n) for side in (-15, 15)]
    cv2.fillPoly(img, [np.vstack([dots[0], dots[1][::-1]])], ui.ASPHALT, cv2.LINE_AA, 3)
    for side in (-15, 15):
        cv2.polylines(img, [dot(P + side * n)], False, ui.TEXT, 3, cv2.LINE_AA, 3)
    for i in range(4, len(P) - 6, 11):
        cv2.polylines(img, [dot(P[i:i + 5])], False, ui.TEXT, 2, cv2.LINE_AA, 3)
    e, u = P[-1], np.array([0.62, -0.78])                           # the pencil at the end of the road
    v = np.array([-u[1], u[0]])
    for a, b, wide, color in ((0, 9, 0.0, (60, 60, 70)), (9, 22, 8, (170, 205, 235)), (22, 84, 8, ui.RED), (84, 98, 8, (150, 130, 230))):
        a0 = 8 * min(a / 22, 1.0)
        b0 = 8 * min(b / 22, 1.0)
        cv2.fillPoly(img, [dot(np.array([e + a * u + a0 * v, e + b * u + b0 * v, e + b * u - b0 * v, e + a * u - a0 * v]))], color, cv2.LINE_AA, 3)
    ui.text(img, "DRAW", w / 2, 62, 46, ui.INK, 700, "center", ui.ITALIC)
    ui.text(img, "YOUR OWN", w / 2, 440, 36, ui.INK, 700, "center", ui.ITALIC)
    ui.text(img, "Draw a road with the mouse.", w / 2, 482, 15, ui.INK, 600, "center")
    ui.text(img, "The car learns it by itself", w / 2, 506, 15, ui.INK, 600, "center")
    ui.text(img, "and then races on it.", w / 2, 530, 15, ui.INK, 600, "center")
    return img
