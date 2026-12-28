"""All past drives as tiles with the road, laps and best lap. A click plays one.

Arrows = choose   ENTER = play   SPACE = newest first / best first   wheel = scroll   ESC = back.   The tile under the mouse shows its film."""
import threading
import time

import cv2
import numpy as np

import library
import motion
import ui
from play_page import date, instruments, last_drive, minutes, open_film

W, H, TOP = 1280, 720, 116                                   # the list begins under the head of the page
WIDE, HIGH, GAP, LEFT, HEAD = 294, 168, 12, 34, 54           # a tile, between two, left edge, the line with the name of a group
KINDS = {"race": ("RACE", ui.BLUE), "warm-up": ("WARM-UP", ui.SOFT), "manual": ("BY HAND", ui.BLUE), "test": ("TURNING TEST", ui.SOFT), "drive": ("DRIVE", ui.SOFT)}
kept = dict(best=False, scroll=0.0, tiles={}, photos={})      # how the page was left, and what is drawn only once: so it comes back at once, and as it was


def road_picture(points, closed, w, h, name=""):
    """The road of a drive, as the car has learned it, as asphalt on a bright ground: w x h pixels"""
    z, P = 3, np.asarray(points, float)
    lo, hi = P.min(0), P.max(0)
    k = min((w - 24) / (hi[0] - lo[0] + 9), (h - 24) / (hi[1] - lo[1] + 9), 1.7) * z      # pixels for a cm
    Q = [np.round((P - (lo + hi) / 2) * (k, -k) + (w * z / 2, h * z / 2)).astype(np.int32)]
    img, broad = ui.ground_of(name, w * z, h * z), max(int(9 * k), 9)
    cv2.polylines(img, Q, closed, ui.WHITE, broad + 14, cv2.LINE_AA)
    cv2.polylines(img, Q, closed, ui.ASPHALT, broad, cv2.LINE_AA)
    for a in range(0, len(P) - 2, 5):                        # dashes in the middle, one every 10 cm
        cv2.line(img, Q[0][a].tolist(), Q[0][a + 2].tolist(), (225, 225, 225), 3, cv2.LINE_AA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


class Preview(threading.Thread):
    """Runs through the film of the tile under the mouse, quicker than it was. Beside the window: so nothing ever waits for the disk"""

    def __init__(self, folder):
        super().__init__(daemon=True)
        self.folder, self.img, self.on = folder, None, True
        self.start()

    def run(self):
        film = open_film(self.folder)
        k = film.n // 5
        while self.on and film.n:
            img = film.picture(k)
            self.img = None if img is None else cv2.resize(img, (WIDE, HIGH), interpolation=cv2.INTER_AREA)
            k = (k + 5) % film.n
            time.sleep(0.07)
        film.close()


def take_photos(folders):
    """One picture of the film for each of these drives (nothing is known about their way)"""
    for f in folders:
        if f not in kept["photos"]:
            film = open_film(f)
            img = film.picture(film.n // 3)
            film.close()
            kept["photos"][f] = None if img is None else cv2.resize(img, (140, 79), interpolation=cv2.INTER_AREA)


class Page:
    def __init__(self, app):
        self.app, self.shelf, self.back, self.preview, self.photographer = app, library.shelf(), ui.floor(), None, None
        self.scroll, self.to, self.before = kept["scroll"], kept["scroll"], time.perf_counter()
        self.buttons = [ui.Button("BACK", 40, 34, 104, 40, size=19), ui.Button("NEWEST FIRST", 866, 62, 184, 38, size=17), ui.Button("BEST FIRST", 1062, 62, 184, 38, size=17)]
        self.chosen, self.bar, self.pull = last_drive(), None, None      # the tile with the thick frame; the scroll bar (y, height); where it is held
        self.arrange()
        if last_drive():
            self.bring(self.chosen)
            self.scroll = self.to

    # ---- which drives where
    def state(self):
        """Changes when there is something new to show"""
        every = self.shelf.real()
        return len(every), sum(self.shelf.about.get(f) is not None for f in every), kept["best"]

    def arrange(self):
        """Every drive gets its place in the list: (folder, x, y), and every group its name: (words, small words, y)"""
        about, every, self.known = self.shelf.about, self.shelf.real(), self.state()
        if kept["best"]:
            races = [f for f in every if (about.get(f) or {}).get("kind") == "race" and about[f]["laps"] > 0]
            races.sort(key=lambda f: (-about[f]["laps"], about[f]["best"] or 99))
            others = [f for f in every if f not in races]
            groups = [("MOST LAPS IN 60 s", "a short road gives more laps", races), ("NO RACE", "warm-up laps, tests, drives by hand", others)]
        else:
            of = {}
            for f in every:                                  # the program with the newest drive comes first
                of.setdefault(library.names(f)[0], []).append(f)
            groups = [(name.upper(), "%d drive%s" % (len(q), "s" * (len(q) > 1)), q) for name, q in of.items()]
        self.places, self.names, self.rank, y = [], [], {}, 4
        for name, small, folders in groups:
            if folders:
                self.names.append((name, small, y))
                self.places += [(f, LEFT + k % 4 * (WIDE + GAP), y + HEAD + k // 4 * (HIGH + GAP)) for k, f in enumerate(folders)]
                if name.startswith("MOST"):
                    self.rank = {f: k + 1 for k, f in enumerate(folders)}
                y += HEAD + (len(folders) + 3) // 4 * (HIGH + GAP) + 10
        self.long = max(y + 16 - (H - TOP), 0)
        self.to = min(self.to, self.long)
        if self.chosen not in [q[0] for q in self.places]:
            self.chosen = self.places[0][0] if self.places else None
        need = [f for f, _, _ in self.places if about.get(f) and not about[f].get("map") and about[f]["film"] and f not in kept["photos"]]
        if need and (self.photographer is None or not self.photographer.is_alive()):
            self.photographer = threading.Thread(target=take_photos, args=(need,), daemon=True)
            self.photographer.start()

    def key_of(self, f):
        """A tile is drawn anew when one of these changes"""
        a = self.shelf.about.get(f)
        return f, self.rank.get(f), kept["photos"].get(f) is not None, a and (a["pictures"], a.get("laps"))

    def tile(self, f):
        """The picture of one drive"""
        a, img = self.shelf.about.get(f), np.full((HIGH, WIDE, 3), ui.PAPER, np.uint8)
        if a is None:
            ui.text(img, "reading ...", WIDE / 2, HIGH / 2 + 6, 18, ui.SOFT, 400, "center")
            return img
        words, color = KINDS[a["kind"]]
        photo, x = kept["photos"].get(f), 157
        if a.get("map"):
            img[3:HIGH - 3, 3:152] = road_picture(a["map"], a["closed"], 149, HIGH - 6, f)
        elif photo is not None:
            img[44:44 + 79, 9:149] = photo
            cv2.rectangle(img, (9, 44), (148, 122), ui.EDGE, 1)
        ui.italic(img, words, x, 32, 15, color)
        if a["kind"] == "race" and a["pictures"]:
            w = ui.italic(img, "%.2f" % a["laps"], x, 74, 32, ui.TEXT)
            ui.italic(img, "LAPS", x + w + 4, 74, 12, ui.TEXT)
            ui.text(img, "best %.1f s" % a["best"] if a["best"] else "no full lap", x, 101, 17, ui.TEXT, 500)
            if a.get("length"):
                ui.text(img, "road %.1f m" % a["length"], x, 123, 15, ui.SOFT, 400)
        elif a["pictures"]:
            w = ui.italic(img, minutes(max(a["seconds"], 1)), x, 74, 32, ui.TEXT)
            ui.italic(img, "MIN", x + w + 4, 74, 12, ui.TEXT)
            if a["kind"] == "warm-up":
                ui.text(img, "road learned" if a["learned"] else "not finished", x, 101, 17, ui.TEXT if a["learned"] else ui.SOFT, 500)
            elif a["best"]:                                  # by hand
                ui.text(img, "%.1f laps" % a["laps"], x, 101, 17, ui.TEXT, 500)
                ui.text(img, "best %.1f s" % a["best"], x, 123, 15, ui.SOFT, 400)
        else:
            ui.italic(img, "FILM ONLY", x, 70, 22, ui.TEXT)
        ui.text(img, date(a["day"], a["clock"]), x, 151, 15, ui.SOFT, 500)
        if f in self.rank:
            n = self.rank[f]
            cv2.fillPoly(img, [np.int32([(1, 1), (48, 1), (39, 30), (1, 30)])], {1: ui.YELLOW, 2: (214, 210, 206), 3: (120, 168, 214)}.get(n, ui.NIGHT), cv2.LINE_AA)
            ui.italic(img, str(n), 20, 23, 21, ui.INK if n < 4 else ui.WHITE, "center")
        return img

    # ---- drawing
    def draw(self):
        if self.state() != self.known:
            self.arrange()
        now = time.perf_counter()
        self.scroll += (self.to - self.scroll) * (1 - 0.5 ** ((now - self.before) / 0.045))      # half of the rest every 45 ms, however busy the laptop is
        self.before = now
        if abs(self.to - self.scroll) < 0.6:
            self.scroll = self.to
        self.back = motion.floor()
        out, up, new = self.back.copy(), TOP - int(round(self.scroll)), 0
        for name, small, y in self.names:
            if TOP - HEAD < y + up < H:
                w = ui.italic(out, name, LEFT, y + up + 40, 30, ui.TEXT)
                w += 16 + ui.text(out, small, LEFT + w + 16, y + up + 39, 16, ui.SOFT, 400)
                cv2.line(out, (LEFT + int(w) + 18, y + up + 33), (LEFT + 4 * WIDE + 3 * GAP, y + up + 33), ui.BLUE, 2)
        for f, x, y in self.places:
            if TOP - HIGH < y + up < H:
                key, tiles = self.key_of(f), kept["tiles"]
                if (f not in tiles or tiles[f][0] != key) and new < 2:          # two new ones in every picture: scrolling stays smooth
                    tiles[f], new = (key, self.tile(f)), new + 1
                if f in tiles:
                    self.lay(out, tiles[f][1], x, y + up, f)
        if not new and self.known[0] == self.known[1] and self.scroll == self.to:
            instruments()                                    # nothing moves now: what the first film needs is made here (half a second, once)
        out[:TOP] = self.back[:TOP]
        self.head(out)
        if self.long:
            h = max(int((H - TOP - 16) * (H - TOP) / (self.long + H - TOP)), 40)
            self.bar = TOP + 8 + int((H - TOP - 16 - h) * self.scroll / self.long), h
            cv2.line(out, (W - 14, TOP + 8), (W - 14, H - 8), ui.PAPER, 6, cv2.LINE_AA)
            cv2.line(out, (W - 14, self.bar[0]), (W - 14, self.bar[0] + h), ui.YELLOW if self.pull is not None or self.app.at[0] > W - 26 else ui.WHITE, 6, cv2.LINE_AA)
        return out

    def lay(self, out, img, x, y, f):
        """Puts a tile into the picture; the chosen one has a thick frame and shows its film"""
        a, b = max(y, 0), min(y + HIGH, H)
        ui.sheet(out, x, y, WIDE, HIGH, ui.PAPER, 7 if f == self.chosen else 4)
        if f == self.chosen:
            if self.preview is not None and self.preview.folder == f and self.preview.img is not None:
                rank, img = img[:31, :49], img.copy()        # the film where the road was; the numbers stay
                img[2:HIGH - 2, 2:152] = self.preview.img[2:HIGH - 2, (WIDE - 150) // 2:(WIDE + 150) // 2]
                if f in self.rank:
                    img[:31, :49] = rank
        out[a:b, x:x + WIDE] = img[a - y:b - y]
        if f == self.chosen:
            cv2.rectangle(out, (x - 3, y - 3), (x + WIDE + 2, y + HIGH + 2), ui.YELLOW, 4)

    def head(self, out):
        every, read, _ = self.known
        races = sum(q["kind"] == "race" for q in map(self.shelf.about.get, self.shelf.real()) if q)
        ui.italic(out, "PAST DRIVES", 164, 70, 42)
        if every:
            ui.text(out, "%d drives, %d races.  The roads are drawn as the car believed them." % (every, races) if read == every else "reading %d of %d ..." % (read, every), 166, 97, 16, ui.SOFT, 500)
        else:
            ui.italic(out, "NO DRIVES FOUND", 640, 380, 46, ui.TEXT, "center")
            ui.text(out, "Drives of the car are looked for in Downloads and beside this program", 640, 420, 20, ui.SOFT, 400, "center")
        for q, chosen in zip(self.buttons, (False, not kept["best"], kept["best"])):
            q.draw(out, self.app.at, chosen)
        ui.stripe(out, 0, TOP - 3, W)
        ui.tag(out, "REAL CAR")

    # ---- choosing
    def choose(self, f):
        """This tile shines now, and its film begins to run"""
        if f != self.chosen or self.preview is None:
            self.stop_preview()
            self.chosen = f
            if (self.shelf.about.get(f) or {}).get("film"):
                self.preview = Preview(f)

    def bring(self, f):
        """Scrolls so far that this tile can be seen"""
        y = next((q[2] for q in self.places if q[0] == f), 0)
        self.to = min(max(min(self.to, y - HEAD), y + HIGH + 16 - (H - TOP), 0), self.long)

    def stop_preview(self):
        if self.preview is not None:
            self.preview.on, self.preview = False, None

    def step(self, dx, dy):
        """The next tile in this direction"""
        if not self.places:
            return
        k = [q[0] for q in self.places].index(self.chosen)
        if dx:
            k = min(max(k + dx, 0), len(self.places) - 1)
        else:
            _, x, y = self.places[k]
            rows = sorted({q[2] for q in self.places if (q[2] - y) * dy > 0}, reverse=dy < 0)
            if rows:
                k = min((j for j, q in enumerate(self.places) if q[2] == rows[0]), key=lambda j: abs(self.places[j][1] - x))
        self.choose(self.places[k][0])
        self.bring(self.chosen)

    def order(self, best):
        kept["best"], self.to = best, 0.0
        self.arrange()
        if self.places:
            self.choose(self.places[0][0])

    def play(self, f):
        if f is not None:
            self.app.go("play", drive=f, order=[q[0] for q in self.places])

    def at(self, x, y):
        """The drive under the mouse"""
        up = TOP - int(round(self.scroll))
        return next((f for f, a, b in self.places if a <= x < a + WIDE and b + up <= y < b + up + HIGH), None) if y >= TOP else None

    def key(self, k):
        if k in (ui.LEFT, ui.RIGHT, ui.UP, ui.DOWN):
            self.step(*{ui.LEFT: (-1, 0), ui.RIGHT: (1, 0), ui.UP: (0, -1), ui.DOWN: (0, 1)}[k])
        elif k == ui.ENTER:
            self.play(self.chosen)
        elif k == ui.SPACE:
            self.order(not kept["best"])
        elif k in (ui.ESC, ui.BACKSPACE):
            self.app.go("start")

    def mouse(self, event, x, y, flags):
        if event == cv2.EVENT_MOUSEWHEEL:
            turn = flags >> 16 & 0xFFFF
            self.to = min(max(self.to - (turn - 65536 if turn > 32767 else turn) * 1.1, 0), self.long)
        elif event == cv2.EVENT_LBUTTONDOWN:
            if self.buttons[0].hit(event, x, y):
                self.app.go("start")
            elif self.buttons[1].hit(event, x, y) or self.buttons[2].hit(event, x, y):
                self.order(self.buttons[2].hit(event, x, y))
            elif x > W - 26 and self.bar and y > TOP:
                self.pull = y - self.bar[0] if self.bar[0] <= y <= sum(self.bar) else self.bar[1] / 2
                self.drag(y)
            else:
                self.play(self.at(x, y))
        elif self.pull is not None and not flags & cv2.EVENT_FLAG_LBUTTON:
            self.pull = None
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.pull is not None:
                self.drag(y)
            elif self.at(x, y):
                self.choose(self.at(x, y))

    def drag(self, y):
        self.to = self.scroll = min(max((y - self.pull - TOP - 8) / (H - TOP - 16 - self.bar[1]), 0), 1) * self.long

    def close(self):
        film = self.preview
        self.stop_preview()
        if film is not None:
            film.join(0.5)                                   # it closes its film first
        kept["scroll"] = self.to
