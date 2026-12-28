"""Draw your own map: hold the mouse button and draw one loop. It is closed, made smooth and shown as a road of the real width. What the car cannot drive gets a sign and is red. Every point of the road can be pulled with the mouse"""
import math

import cv2
import numpy as np

import boards
import ui

X0, Y0, K, WIDE, HIGH = 40, 92, 6.0, 200.0, 86.0                    # the sheet: left, top (pixels), pixels per cm, size in cm
EDGE = boards.HALF + 2.5                                            # so far from the border of the sheet the middle of the road stays (cm)
TIGHT, ROUND = 8.0, 11.0                                            # a bend with a smaller radius than this is red (cm); corners are made this round by themselves
NEAR = 2 * boards.HALF + 1.6                                        # two pieces of road whose middles are nearer than this touch each other (cm)
SHORT = 130.0                                                       # a shorter lap than this is no road (cm)
CAR = np.array([(-3.5, -1.3), (-3.1, -1.65), (2.9, -1.65), (3.5, -1.1), (3.5, 1.1), (2.9, 1.65), (-3.1, 1.65), (-3.5, 1.3)])      # seen from above, cm


# ---- the shape of the road
def even(P, closed=True, step=boards.STEP):
    """The same line with a point every step cm"""
    P = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    n = max(int(round(s[-1] / step)), 8)
    t = np.arange(n) * s[-1] / n if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, i]) for i in (0, 1)], 1)


def soft(P, cm):
    """A closed line, made smooth over so many cm"""
    f = np.fft.rfftfreq(len(P), boards.STEP)
    return np.fft.irfft(np.fft.rfft(P, axis=0) * np.exp(-2 * (math.pi * cm * f) ** 2)[:, None], len(P), axis=0)


def rounded(P, times):
    """Only the tight corners are made rounder, the rest of the road stays"""
    for _ in range(times):
        k = np.abs(boards.bends(P, boards.STEP, 4.0))
        if k.max() < 1 / ROUND:
            break
        much = soft(np.repeat(np.clip((k * ROUND - 1) * 4, 0, 1)[:, None], 2, 1), 3.0)
        P = even(P + np.clip(1.6 * much, 0, 1) * (soft(P, 2.5) - P))
    return P


def closed_loop(P):
    """A line drawn by hand (cm) -> a closed smooth road, or None if it is too short. Ends that cross or run past each other are cut off"""
    if np.hypot(*np.diff(P, axis=0).T).sum() < 40:
        return None
    P = even(P, False, 1.0)
    n = len(P)
    m = max(n // 4, 2)
    d = np.hypot(P[:m, None, 0] - P[None, -m:, 0], P[:m, None, 1] - P[None, -m:, 1]) + 0.12 * (np.arange(m)[:, None] + np.arange(m)[None, ::-1])
    i, j = np.unravel_index(int(d.argmin()), d.shape)
    return rounded(soft(even(P[i:n - m + j + 1]), 2.5), 80)


def troubles(P):
    """What the car cannot drive -> (True for every bad point, one sentence what to do or None)"""
    lap = len(P) * boards.STEP
    tight = np.abs(boards.bends(P, boards.STEP, 4.0)) > 1 / TIGHT
    Q = P[::2]                                                      # every cm is enough for this
    i = np.arange(len(Q))
    way = np.abs(i[:, None] - i[None])
    gap = np.hypot(Q[:, None, 0] - Q[None, :, 0], Q[:, None, 1] - Q[None, :, 1])
    gap[np.minimum(way, len(Q) - way) < 14] = 99
    touch = np.repeat(gap.min(1) < NEAR, 2)[:len(P)]
    if lap < SHORT:
        return np.ones(len(P), bool), "This road is too short for the car. Draw a bigger loop."
    if gap.min() < 1.0:
        return tight | touch, "The road crosses itself. Pull it apart, or press CLEAR and draw one simple loop."
    if touch.any():
        return tight | touch, "The road touches itself. Pull the pieces with the sign ! away from each other."
    if tight.any():
        return tight, "The bend with the sign ! is too tight for the car. Press SMOOTHER, or pull it wider."
    return tight, None


# ---- the page
class Page:
    def __init__(self, app):
        self.app, self.mid, self.old, self.line, self.pull, self.bad, self.say = app, None, [], None, None, None, None
        self.undo, self.clear, self.smoother = (ui.Button(w, X0 + 150 * i, 644, 140, 52, size=19) for i, w in enumerate(("UNDO", "CLEAR", "SMOOTHER")))
        self.save, self.back = ui.Button("SAVE AND DRIVE", 950, 638, 290, 62, ui.YELLOW, 27), ui.Button("BACK", 40, 34, 104, 40, size=19)
        self.ground = ground()
        self.set(None)

    def set(self, mid):
        """Shows this road (or an empty sheet) and looks what is wrong with it"""
        self.mid = mid
        self.bad, self.say = troubles(mid) if mid is not None else (None, None)
        self.undo.on, self.clear.on, self.smoother.on, self.save.on = bool(self.old), mid is not None, mid is not None, mid is not None and self.say is None

    def change(self, mid):
        """The same, but it can be undone"""
        self.old = self.old[-49:] + [self.mid]
        self.set(mid)

    # ---- the picture
    def draw(self):
        img = self.ground.copy()
        at = self.app.at
        inside = X0 <= at[0] < X0 + WIDE * K and Y0 <= at[1] < Y0 + HIGH * K
        if self.mid is not None:
            self.draw_road(img)
            if self.pull is None and self.line is None and inside and self.near(*at) is not None:
                cv2.circle(img, self.dots(self.mid[self.near(*at)][None])[0, 0].tolist(), 13 * 16, ui.BLUE, 3, cv2.LINE_AA, 4)
        if self.line is not None and len(self.line) > 1:            # while it is drawn: the pen, and how wide the road will be
            q = np.array(self.line, np.int32).reshape(-1, 1, 2)
            wide = np.zeros_like(img)
            cv2.polylines(wide, [q], False, ui.RACE, int(2 * boards.HALF * K), cv2.LINE_AA)
            img = cv2.max(img, wide)
            cv2.polylines(img, [q], False, ui.YELLOW, 5, cv2.LINE_AA)
        if self.mid is None and self.line is None:
            ui.text(img, "HOLD THE MOUSE BUTTON AND DRAW ONE LOOP", 640, 330, 34, ui.TEXT, 700, "center", ui.ITALIC)
            ui.text(img, "Let go: the road closes by itself. The yellow car shows the real size.", 640, 368, 20, ui.SOFT, 500, "center")
        if inside and self.pull is None:
            self.draw_car(img, at)
        ui.italic(img, "DRAW YOUR OWN ROAD", 164, 70, 42)
        ui.tag(img, "SIMULATION")
        if self.mid is not None:
            ui.text(img, "one lap %.1f m" % (len(self.mid) * boards.STEP / 100), 1240, 66, 22, ui.TEXT, 650, "right")
        for b in (self.undo, self.clear, self.smoother, self.back):
            b.draw(img, at)
        self.save.draw(img, at, self.save.on)
        if self.mid is not None:
            words = self.say or "Good road. Pull it with the mouse to change it, or let the car drive it."
            half = words.find(" ", len(words) // 2)
            ui.sheet(img, 494, 642, 442, 58, ui.PAPER, 3)
            for i, part in enumerate((words[:half], words[half + 1:])):
                ui.text(img, part, 726, 666 + 25 * i, 18, ui.ALERT if self.say else ui.TEXT, 650, "center")
            if self.say:                                            # a sign beside the red words
                cv2.fillPoly(img, [np.int32([(506, 654), (526, 688), (486, 688)])], ui.ALERT, cv2.LINE_AA)
                ui.text(img, "!", 506, 684, 22, ui.INK, 700, "center")
        return img

    def dots(self, P):
        """cm -> 1/16 pixels of the window (then slanted lines are smooth)"""
        return np.round(np.stack([X0 + P[:, 0] * K, Y0 + (HIGH - P[:, 1]) * K], 1) * 16).astype(np.int32).reshape(-1, 1, 2)

    def draw_road(self, img):
        r = boards.road(self.mid)
        left, right = self.dots(r["left"]), self.dots(r["right"])
        cv2.fillPoly(img, [left, right], (92, 80, 74), cv2.LINE_AA, 4)
        if self.bad.any():                                          # the places that are not good
            red = img.copy()
            for i in np.nonzero(np.any([np.roll(self.bad, k) for k in range(-5, 6)], 0))[0]:      # and 2.5 cm more on both sides, so that it is seen
                j = (i + 1) % len(left)
                cv2.fillConvexPoly(red, np.vstack([left[i], left[j], right[j], right[i]]), (70, 60, 255), cv2.LINE_8, 4)
            cv2.addWeighted(red, 0.65, img, 0.35, 0, dst=img)
        for q in (left, right):
            cv2.polylines(img, [q], True, ui.WHITE, 5, cv2.LINE_AA, 4)
        for x, y, a, long in r["dash"]:
            d = 0.5 * long * np.array([math.cos(a), math.sin(a)])
            cv2.polylines(img, [self.dots(np.array([(x, y) - d, (x, y) + d]))], False, (235, 235, 235), 3, cv2.LINE_AA, 4)
        first = np.flatnonzero(self.bad & ~np.roll(self.bad, 1))    # a sign on every bad place: seen without its colour too
        for i in first[:12] if len(first) else np.flatnonzero(self.bad)[:1]:
            long = int(np.argmin(np.roll(self.bad, -i)))            # so many bad points one after the other
            x, y = (self.dots(self.mid[(i + long // 2) % len(self.mid)][None])[0, 0] / 16).astype(int).tolist()
            cv2.fillPoly(img, [np.int32([(x, y - 19), (x + 20, y + 15), (x - 20, y + 15)])], ui.INK, cv2.LINE_AA)
            cv2.polylines(img, [np.int32([(x, y - 19), (x + 20, y + 15), (x - 20, y + 15)])], True, ui.ALERT, 3, cv2.LINE_AA)
            ui.text(img, "!", x, y + 12, 22, ui.ALERT, 700, "center")

    def draw_car(self, img, at):
        """The car at the mouse, as big as it is on the board"""
        a = 0.0
        if self.line is not None and len(self.line) > 3:
            q = self.line[-min(len(self.line), 6)]
            a = math.atan2(at[1] - q[1], at[0] - q[0])
        c, s = math.cos(a), math.sin(a)
        lay = lambda P: np.round((np.asarray(P) @ np.array([[c, s], [-s, c]]) * K + at) * 16).astype(np.int32)
        cv2.fillPoly(img, [lay(CAR)], (30, 200, 250), cv2.LINE_AA, 4)
        cv2.polylines(img, [lay(CAR)], True, (30, 60, 70), 2, cv2.LINE_AA, 4)
        for x0, x1 in ((0.7, 1.7), (-2.4, -1.7)):                   # windows
            cv2.fillPoly(img, [lay([(x0, -1.2), (x1, -1.05), (x1, 1.05), (x0, 1.2)])], (50, 40, 40), cv2.LINE_AA, 4)
        cv2.fillPoly(img, [lay([(-0.9, -0.7), (0.3, -0.7), (0.3, 0.7), (-0.9, 0.7)])], (40, 30, 30), cv2.LINE_AA, 4)      # the camera box

    # ---- what the visitor does
    def cm(self, x, y):
        """Pixels of the window -> cm on the sheet, not too near to its border"""
        return min(max((x - X0) / K, EDGE), WIDE - EDGE), min(max(HIGH - (y - Y0) / K, EDGE), HIGH - EDGE)

    def near(self, x, y):
        """The point of the road under the mouse, or None"""
        d = np.hypot(X0 + self.mid[:, 0] * K - x, Y0 + (HIGH - self.mid[:, 1]) * K - y)
        return int(d.argmin()) if d.min() < (boards.HALF + 1) * K else None

    def mouse(self, event, x, y, flags):
        if event == cv2.EVENT_LBUTTONDOWN:
            for b, do in ((self.undo, self.go_back), (self.clear, self.wipe), (self.smoother, self.smooth), (self.save, self.keep), (self.back, lambda: self.app.go("maps"))):
                if b.hit(event, x, y):
                    do()
                    return
            if X0 <= x < X0 + WIDE * K and Y0 <= y < Y0 + HIGH * K:
                i = self.near(x, y) if self.mid is not None else None
                if i is None:
                    self.line = [(x, y)]
                else:
                    self.old = self.old[-49:] + [self.mid]
                    self.pull = self.mid, i, self.cm(x, y)
        elif self.line is not None or self.pull is not None:
            let_go = event == cv2.EVENT_LBUTTONUP or event == cv2.EVENT_MOUSEMOVE and not flags & cv2.EVENT_FLAG_LBUTTON
            if self.line is not None:
                a, b = self.cm(x, y)
                x, y = int(X0 + a * K), int(Y0 + (HIGH - b) * K)
                if math.hypot(x - self.line[-1][0], y - self.line[-1][1]) > 2:
                    self.line.append((x, y))
                if let_go:
                    self.finish_line()
            else:
                self.drag(x, y, let_go)

    def finish_line(self):
        """The button is let go: the line becomes a road"""
        P, self.line = np.array([self.cm(*q) for q in self.line], float), None
        mid = closed_loop(P) if len(P) > 4 else None
        if mid is not None:
            self.change(mid)

    def drag(self, x, y, let_go):
        """One place of the road follows the mouse, the road beside it comes along"""
        base, i, start = self.pull
        way = np.array(self.cm(x, y)) - start
        n = len(base)
        s = np.abs((np.arange(n) - i + n // 2) % n - n // 2) * boards.STEP
        P = base + np.exp(-0.5 * (s / max(9.0, 0.6 * float(np.hypot(*way)))) ** 2)[:, None] * way
        P = np.clip(P, EDGE, (WIDE - EDGE, HIGH - EDGE))
        if let_go:
            self.pull = None
            P = rounded(soft(even(P), 1.0), 30) if np.hypot(*way) > 0.3 else base
        self.set(P)

    def go_back(self):
        if self.old:
            mid = self.old.pop()
            self.set(mid)

    def wipe(self):
        if self.mid is not None:
            self.change(None)

    def smooth(self):
        if self.mid is not None:
            self.change(rounded(soft(self.mid, 4.0), 80))

    def keep(self):
        if self.save.on:
            try:
                m = boards.save_mine(self.mid)
            except OSError:
                self.say = "This road cannot be saved: nothing can be written into the folder of the program."
            else:
                self.app.go("drive", board=m)

    def key(self, k):
        if k == ui.ESC:
            self.app.go("maps")
        elif self.line is None and self.pull is None and k in (ui.BACKSPACE, ui.SPACE, ui.ENTER):
            {ui.BACKSPACE: self.go_back, ui.SPACE: self.smooth, ui.ENTER: self.keep}[k]()

    def close(self):
        pass


def ground():
    """The painted ground with the empty dark sheet"""
    img = ui.floor().copy()
    x1, y1 = int(X0 + WIDE * K), int(Y0 + HIGH * K)
    ui.sheet(img, X0, Y0, x1 - X0, y1 - Y0, ui.PAPER, 7)
    for i in range(1, int(WIDE / 10)):
        cv2.line(img, (int(X0 + 10 * i * K), Y0), (int(X0 + 10 * i * K), y1 - 1), (92, 52, 28), 1)
    for i in range(1, int(HIGH / 10) + 1):
        cv2.line(img, (X0, int(y1 - 10 * i * K)), (x1 - 1, int(y1 - 10 * i * K)), (92, 52, 28), 1)
    ui.text(img, "10 cm", X0 + 33, y1 - 8, 14, ui.SOFT, 500)
    return img
