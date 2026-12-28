"""One past drive: its film with the racing instruments, a time bar and buttons.

Picture k of original.mp4 is line k of drive.csv, and the column "time" says when it was seen: so the film runs exactly as fast as the car drove.
SPACE = pause   left, right = 2 s   up, down = speed   ENTER = next drive   BACKSPACE = the drive before   ESC = back to the list"""
import math
import os
import time

import cv2
import numpy as np

import library
import ui
from direction import WayHud

W, H, STRIP = 1280, 720, 48                      # the window, and the strip with the buttons at the bottom
BAR_L, BAR_R, BAR_Y = 452, 1076, H - STRIP // 2     # the time bar
SPEEDS, JUMP_S = (0.25, 0.5, 1, 2, 4), 2.0
SAYS = {"LEARN": "WARM-UP", "FIND": "FINDS ITS PLACE", "STOPPING": "READY", "MAP READY": "READY",      # words of the program that a visitor would not understand
        "BLIND": "FROM MEMORY", "HOLD": "FROM MEMORY", "NO LINE": "LOST", "BACK": "PULLS BACK", "LINE": "ON THE LINE", "MANUAL": "BY HAND"}
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
LONG_CM = 150.0                                  # in the warm-up lap the start line is shown so far before the race begins there
GAP_S, WORD_S = 0.4, 0.8                         # no new picture for so long: NO PICTURE; the word for a jump of the place stays so long
PLATE_S = 3.0                                    # the big warning stays for so long at most, then the film can be seen again (the red word above stays)
_kept = {}                                       # the instruments, made only once, and the drive that was open last


def date(day, clock):
    """2026-12-27, 05:14 -> 27 Dec, 05:14"""
    return "%d %s, %s" % (int(day[8:]), MONTHS[int(day[5:7]) - 1], clock) if day else "no date"


def minutes(s):
    return "%d:%02d" % (s // 60, s % 60)


def instruments():
    """The instruments take half a second to be drawn for the first time: they are kept"""
    if "hud" not in _kept:
        _kept["hud"] = WayHud()
    return _kept["hud"]


def last_drive():
    """The drive that was seen last, or None: the list begins with it"""
    return _kept.get("drive")


class Film:
    """The pictures of a film by their number"""

    def __init__(self, file):
        self.cap = cv2.VideoCapture(str(file)) if os.path.exists(file) else None
        self.n = max(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), 0) if self.cap is not None and self.cap.isOpened() else 0
        self.k, self.img = -1, None

    def picture(self, k):
        k = min(max(k, 0), self.n - 1)
        if k < 0 or k == self.k:
            return self.img
        if not self.k < k < self.k + 25:                     # back, or far ahead: jump there. A little ahead: going through the pictures is quicker
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            self.k = k - 1
        while self.k < k - 1:
            self.cap.grab()
            self.k += 1
        ok, img = self.cap.read()
        self.k = k
        if ok:                                               # a broken picture: the one before stays
            self.img = img
        return self.img

    def close(self):
        if self.cap is not None:
            self.cap.release()


def open_film(folder, table=True):
    """The film of a drive: original.mp4; without a table to draw instruments from it: overlay.mp4, as the program showed it. If there is only one of them: that one"""
    for name in ("original.mp4", "overlay.mp4") if table else ("overlay.mp4", "original.mp4"):
        film = Film(os.path.join(folder or "", name))
        if film.n:
            break
    return film


class Icon:
    """A small round button with a drawing instead of words; tip = what it does, shown when the mouse is on it"""
    TRIANGLE = np.array([(-6, -8), (8, 0), (-6, 8)], float)

    def __init__(self, name, x, tip, r=17):
        self.name, self.x, self.y, self.tip, self.r = name, x, BAR_Y, tip, r

    def inside(self, x, y):
        return abs(x - self.x) <= self.r + 2 and abs(y - self.y) <= self.r + 6

    def draw(self, img, at, playing):
        near, x, y = self.inside(*at), self.x, self.y
        color = ui.WHITE
        if near or self.name == "play":
            cv2.circle(img, (x, y), self.r + 2, (120, 112, 106) if near else (78, 72, 68), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), self.r + 2, color, 1, cv2.LINE_AA)
        tri = lambda dx, way=1, k=1.0: cv2.fillPoly(img, [np.round((self.TRIANGLE * (way * k, k) + (x + dx, y)) * 16).astype(np.int32)], color, cv2.LINE_AA, 4)
        box = lambda a, b, c, d: cv2.rectangle(img, (x + a, y + b), (x + c, y + d), color, -1)
        if self.name == "play" and playing:
            box(-6, -7, -3, 7)
            box(3, -7, 6, 7)
        elif self.name == "play":
            tri(1)
        elif self.name in ("back", "ahead"):
            way = 1 if self.name == "ahead" else -1
            tri(-5 * way, way, 0.8)
            tri(5 * way, way, 0.8)
        elif self.name in ("before", "next"):
            way = 1 if self.name == "next" else -1
            tri(-2 * way, way, 0.9)
            box(*((6, -7, 8, 7) if way > 0 else (-8, -7, -6, 7)))
        elif self.name == "list":
            for k in (-6, 0, 6):
                box(-8, k - 1, 8, k)
        elif self.name in ("slower", "faster"):
            box(-6, -1, 6, 1)
            if self.name == "faster":
                box(-1, -6, 1, 6)


class Page:
    def __init__(self, app, drive=None, order=None):
        """drive = its folder (none: the newest), order = the folders of the list, for next and previous"""
        self.app, self.hud, self.film, self.speed = app, instruments(), None, SPEEDS.index(1)
        self.order = list(order or library.shelf().real())
        self.icons = [Icon("list", 32, "ALL DRIVES   (ESC)"), Icon("before", 88, "DRIVE BEFORE   (BACKSPACE)"), Icon("back", 134, "2 s BACK   (LEFT)"),
                      Icon("play", 184, "PLAY / PAUSE   (SPACE)", 19), Icon("ahead", 234, "2 s ON   (RIGHT)"), Icon("next", 280, "NEXT DRIVE   (ENTER)"),
                      Icon("slower", 1120, "SLOWER   (DOWN)"), Icon("faster", 1248, "FASTER   (UP)")]
        self.again, self.other = ui.Button("AGAIN", 408, 452, 220, 54, size=24), ui.Button("NEXT DRIVE", 652, 452, 220, 54, ui.YELLOW, 24)
        self.show(drive if drive is not None else self.order[0] if self.order else None)

    # ---- which drive
    def show(self, folder):
        """Opens the film and the table of a drive. Without a usable table: overlay.mp4 as it is, the picture the program showed at that time"""
        if self.film is not None:
            self.film.close()
        self.folder, self.drive, self.at, self.playing, self.held, self.before = folder, None, 0.0, True, False, time.perf_counter()
        _kept["drive"] = folder
        try:
            self.drive = library.Drive(folder) if folder else None
        except Exception as e:                                  # a table that nobody has thought of: then only the film
            print("%s: %s" % (folder, e), flush=True)
        good = self.drive is not None and self.drive.n > 1
        self.film = open_film(folder, good)
        if not good:
            self.drive = None
        self.t = self.drive.t[:self.film.n or None] if good else np.arange(max(self.film.n, 1)) / 25
        self.start = self.drive.start() if good else None
        self.back = self.make_bar()

    def other_drive(self, way):
        shelf = library.shelf()
        order = [f for f in self.order if f == self.folder or not shelf.empty(f)]
        if self.folder in order and len(order) > 1:
            self.show(order[(order.index(self.folder) + way) % len(order)])

    # ---- time
    @property
    def end(self):
        return float(self.t[-1])

    def jump(self, to):
        self.at = min(max(to, 0.0), self.end)

    def move(self):
        now = time.perf_counter()
        if self.playing and not self.held:
            self.at = min(self.at + min(now - self.before, 0.25) * SPEEDS[self.speed], self.end)
            self.playing = self.at < self.end
        self.before = now
        return max(int(np.searchsorted(self.t, self.at + 1e-6, "right")) - 1, 0)

    @property
    def over(self):
        return self.at >= self.end and not self.held

    # ---- what the instruments show
    def values(self, k):
        """The dict for the instruments at picture k"""
        d, word = self.drive, self.drive.says[k]
        word = d.warning[k] or ("PLACE JUMPS" if any(0 <= self.at - d.t[j] < WORD_S for j in d.jumps) else "TURNING TEST" if word.startswith("TEST") else SAYS.get(word, word))
        if self.at - d.t[k] > GAP_S and k + 1 < d.n:
            word = "NO PICTURE"
        i = dict(word=word, source="REAL CAR", note="%s \u00b7 %s" % (d.program.upper(), date(d.day, d.clock)),
                 v=d.v[k], steer=d.steer[k], throttle=d.gas[k], time=float(self.at), lift=STRIP, flag=not self.over)
        if d.warning[k] and self.film.n and not self.over and self.at - d.t[d.warned[k]] < PLATE_S:
            i["warning"] = d.warning[k]
        if math.isfinite(d.gear[k]) and d.gear[k] > 0:
            i["gear"] = "%d" % d.gear[k]
        if d.kind in ("race", "warm-up") or d.lap_ends:
            i["laps"] = d.laps[k]
        if d.race and k >= d.race[0]:
            gone, whole = self.at - d.t[d.race[0]], d.t[d.race[1]] - d.t[d.race[0]]
            i.update(left=max(library.RACE_S - gone, 0.0), last=d.last[k], best=d.best[k], share=gone / library.RACE_S)
            if whole > 3.0 and d.laps[d.race[1]] > 0.2:                                     # the whole way of this race; it was stopped early: what it would have been
                i["goal"] = d.laps[d.race[1]] * max(library.RACE_S / whole, 1.0)
        if np.isfinite(d.z[k]):
            z, th, n = d.z[k], d.th[k], min(k + 1, d.n - 1)
            if n > k and d.way[n] - d.way[k] < 100 and d.t[n] > d.t[k]:                  # between two pictures the car goes on evenly
                f = min((self.at - d.t[k]) / (d.t[n] - d.t[k]), 1.0)
                z, th = z + (d.z[n] - z) * f, th + (d.th[n] - th) * f
            mid, edges, closed = d.road(k)
            i.update(car=(z.real, z.imag, th), mid=mid, edges=edges, closed=closed, trail=np.vstack([d.trail(k), [(z.real, z.imag)]]))
            if self.start and (k >= d.race[0] or d.way[d.race[0]] - d.way[k] < LONG_CM):
                i["start"] = self.start
        return i

    # ---- drawing
    def make_bar(self):
        """The time bar without the part that moves: laps, trouble, the start of the race"""
        img = np.zeros((STRIP, BAR_R - BAR_L + 24, 3), np.uint8)
        x = lambda s: 12 + int(round((BAR_R - BAR_L) * s / max(self.end, 0.1)))
        cv2.line(img, (12, STRIP // 2), (x(self.end), STRIP // 2), (100, 94, 90), 7, cv2.LINE_AA)
        d = self.drive
        if d is not None:
            for a, b, what in d.troubles:
                cv2.line(img, (x(d.t[a]), STRIP // 2), (max(x(d.t[b]), x(d.t[a]) + 2), STRIP // 2), ui.RED if what in ("LOST", "WRONG WAY") else ui.ORANGE, 7)
            for a, _, _ in d.marks:                             # a small triangle under every place of trouble: seen without colours too
                cv2.fillPoly(img, [np.int32([(x(d.t[a]) - 5, 44), (x(d.t[a]) + 5, 44), (x(d.t[a]), 36)])], ui.WHITE, cv2.LINE_AA)
            for k, _ in d.lap_ends:
                cv2.line(img, (x(d.t[k]), STRIP // 2 - 8), (x(d.t[k]), STRIP // 2 - 5), ui.WHITE, 1)
            if d.race and d.race[0]:
                for k in range(8):                              # a small chequered flag where the race begins
                    p = x(d.t[d.race[0]]) + k % 4 * 3, STRIP // 2 - 18 + k // 4 * 3
                    cv2.rectangle(img, p, (p[0] + 2, p[1] + 2), ui.WHITE if (k % 4 + k // 4) % 2 else (60, 50, 50), -1)
                cv2.line(img, (x(d.t[d.race[0]]), STRIP // 2 - 18), (x(d.t[d.race[0]]), STRIP // 2 - 5), ui.WHITE, 1)
        return img

    def controls(self, out):
        ui.glass(out, 0, H - STRIP, W, STRIP, ui.NIGHT, 0.88)
        x = BAR_L + int(round((BAR_R - BAR_L) * self.at / max(self.end, 0.1)))
        q = out[H - STRIP:, BAR_L - 12:BAR_R + 12]
        cv2.add(q, self.back, dst=q)
        cv2.line(out, (BAR_L, BAR_Y + 7), (x, BAR_Y + 7), ui.WHITE, 3, cv2.LINE_AA)
        cv2.circle(out, (x, BAR_Y), 9, ui.NIGHT, -1, cv2.LINE_AA)
        cv2.circle(out, (x, BAR_Y), 7, ui.YELLOW if self.held or self.on_bar(*self.app.at) else ui.WHITE, -1, cv2.LINE_AA)
        ui.text(out, "%s / %s" % (minutes(self.at), minutes(self.end)), 318, BAR_Y + 7, 19, ui.WHITE, 600)
        ui.text(out, "%gx" % SPEEDS[self.speed], 1184, BAR_Y + 7, 21, ui.WHITE if self.speed == SPEEDS.index(1) else ui.YELLOW, 700, "center")
        for q in self.icons:
            q.draw(out, self.app.at, self.playing)
        tip = next((q for q in self.icons if q.inside(*self.app.at)), None)
        if tip is not None:
            self.tip(out, tip.tip, tip.x)
        elif self.on_bar(*self.app.at):
            s = self.time_at(self.app.at[0])
            what = next((q[2] for q in (self.drive.marks if self.drive else ()) if self.drive.t[q[0]] - 0.3 <= s <= self.drive.t[q[1]] + 0.3), "")
            self.tip(out, minutes(s) + ("   " + what if what else ""), self.app.at[0])

    def tip(self, out, words, x):
        w = cv2.getTextSize((W, H), words, (0, 0), ui.SANS, 16, 600)[2] + 24
        x = min(max(x - w // 2, 8), W - w - 8)
        ui.glass(out, x, H - STRIP - 36, w, 28, ui.NIGHT, 0.94)
        ui.text(out, words, x + 12, H - STRIP - 16, 16, ui.WHITE, 600)

    def result(self, out):
        """At the end of the film: how it went"""
        d = self.drive
        ui.sheet(out, 372, 212, 536, 318, lift=9)
        ui.chequers(out, 372, 212, 536)
        head, line = "THE END", ["%.0f s" % self.end]
        if d is not None and d.race:
            head, line = "%.2f LAPS" % d.laps[-1], ["in %.0f s of racing" % (d.t[d.race[1]] - d.t[d.race[0]])]
        elif d is not None and d.kind != "drive":
            head = {"warm-up": "WARM-UP", "manual": "BY HAND", "test": "TURNING TEST"}[d.kind]
            if d.kind == "warm-up":
                line.append("it knew the road at the end" if d.known[-1] else "it stopped before it knew the road")
            elif d.lap_ends:
                line.append("%.1f laps" % d.laps[-1])
        if d is not None and d.lap_ends:
            line.append("best lap %.1f s" % min(q[1] for q in d.lap_ends))
        ui.italic(out, head, 640, 324, 70, ui.YELLOW, "center")
        ui.text(out, "     ".join(line), 640, 372, 22, ui.TEXT, 500, "center")
        ui.text(out, "%s   %s" % (library.names(self.folder)[0].upper(), date(*library.names(self.folder)[1:])), 640, 414, 17, ui.SOFT, 500, "center")
        self.again.draw(out, self.app.at)
        self.other.draw(out, self.app.at)

    def draw(self):
        k = self.move()
        img = self.film.picture(k)
        if self.drive is not None:
            i = self.values(k)
            out = self.hud.draw(img if img is not None else ui.floor(), i)
            if "car" in i:                                      # honest: the table knows only what the program thought
                ui.glass(out, 1010, 270, 264, 22, ui.NIGHT, 0.8)
                ui.text(out, "where the car believed it was", 1142, 286, 13, ui.WHITE, 500, "center")
        else:
            out = ui.floor().copy()
            if img is not None:                                 # the whole picture, not stretched
                f = min(W / img.shape[1], (H - STRIP) / img.shape[0])
                q = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_LINEAR)
                y, x = (H - STRIP - q.shape[0]) // 2, (W - q.shape[1]) // 2
                out[y:y + q.shape[0], x:x + q.shape[1]] = q
        if img is None:
            head, line = "THIS DRIVE HAS NO FILM", "It was stopped before the first picture, or it is still being recorded"
            if self.folder is None:
                head, line = "NO DRIVES FOUND", "Drives of the car are looked for in Downloads and beside this program"
            ui.italic(out, head, 640, 340, 44, align="center")
            ui.text(out, line, 640, 384, 20, ui.SOFT, 500, "center")
        elif self.over:
            self.result(out)
        if self.drive is None:
            ui.tag(out, "REAL CAR")
        self.controls(out)
        return out

    # ---- mouse and keys
    def on_bar(self, x, y):
        return BAR_L - 10 <= x <= BAR_R + 10 and y >= H - STRIP + 4

    def time_at(self, x):
        return min(max((x - BAR_L) / (BAR_R - BAR_L), 0.0), 1.0) * self.end

    def do(self, name):
        if name == "list":
            self.app.go("replays")
        elif name in ("before", "next"):
            self.other_drive(1 if name == "next" else -1)
        elif name in ("back", "ahead"):
            self.playing = self.playing or self.over            # back from the end: it goes on
            self.jump(self.at + (JUMP_S if name == "ahead" else -JUMP_S))
        elif name in ("slower", "faster"):
            self.speed = min(max(self.speed + (1 if name == "faster" else -1), 0), len(SPEEDS) - 1)
        elif name == "play":
            if self.over:
                self.jump(0.0)
                self.playing = True
            else:
                self.playing = not self.playing

    def key(self, k):
        name = {ui.SPACE: "play", ui.LEFT: "back", ui.RIGHT: "ahead", ui.UP: "faster", ui.DOWN: "slower", ui.ENTER: "next", ui.BACKSPACE: "before", ui.ESC: "list"}.get(k)
        if name:
            self.do(name)

    def mouse(self, event, x, y, flags):
        if event == cv2.EVENT_LBUTTONDOWN:
            icon = next((q for q in self.icons if q.inside(x, y)), None)
            if icon is not None:
                self.do(icon.name)
            elif self.on_bar(x, y):
                self.playing, self.held = self.playing or self.over, True      # while it is held the time stands still; a film that was paused stays paused
                self.jump(self.time_at(x))
            elif self.over and self.film.n:
                if self.again.hit(event, x, y):
                    self.do("play")
                elif self.other.hit(event, x, y):
                    self.do("next")
            elif y < H - STRIP:
                self.do("play")
        elif event == cv2.EVENT_LBUTTONUP or self.held and not flags & cv2.EVENT_FLAG_LBUTTON:
            if self.held:
                self.held = False
        elif event == cv2.EVENT_MOUSEMOVE and self.held:
            self.jump(self.time_at(x))

    def close(self):
        self.film.close()
