"""Virtual Car: a simulated car on this PC that speaks exactly like the real one. Start: "Virtual Car.bat". SIMULATION: nothing here is a result of the real car.

First page: the board, GHOSTS or RACE, day or night, what stands beside the road, and who drives: any Race Car from 9 on, you with the keyboard, a phone, or a program on another PC.
Then the game: the board from above, everybody's laps, how often off the road, hits. One key starts all cars at the same moment.

Without the first page, for whoever likes it:
    python virtual_car.py shape=bean number=7 race night signs 27 19 manual phone guest    dark = night without the night eyes
    python virtual_car.py qr bridges"""
import csv
import ctypes
import json
import math
import multiprocessing as mp
import os
import re
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import car_view  # noqa: E402
import game  # noqa: E402
from radio import own_addresses  # noqa: E402

TITLE = "Virtual Car, SIMULATION"
W, H, SIDE, FOOT = 1280, 760, 400, 44                  # the window; the table on the right; the line with the keys
PAPER, WHITE, INK, SOFT, EDGE, BLUE = (240, 238, 236), (255, 255, 255), (38, 32, 28), (120, 114, 108), (205, 200, 196), (150, 80, 20)
COLOURS = (0, 190, 245), (45, 45, 210), (190, 105, 30), (236, 236, 236)             # car 1 to 4, as car_view.LOOKS. The number on every car says the same
KEYS_FROM, NEWS_FROM, OLDEST = 47400, 47500, 9         # as in join.py and phone_car.py; the first Race Car that can be plugged in like this
BOARDS = (("Oval", dict(shape="oval", number=4101)), ("Bean", dict(shape="bean", number=7)), ("Rectangle", dict(shape="rectangle", number=3)), ("Triangle", dict(shape="triangle", number=3)),
          ("Deep bean", dict(shape="deep bean", number=5)), ("Letter L", dict(shape="L", number=5)), ("Free shape", dict(shape="free", number=11)),
          ("Board #4, camel", dict(shape="pink")), ("Road #1", dict(shape="white1")), ("Long easy board", dict(shape="long")))
FIELDS = "date", "board", "mode", "light", "beside the road", "car", "program", "laps in 60 s", "best lap", "off the road", "hits", "signs obeyed", "signs missed", "overtook"


@dataclass
class Driver:
    """Who drives a car"""
    name: str
    file: Path | None = None                           # None = nobody starts here: a program on another PC
    env: dict = field(default_factory=dict)
    key: str = ""                                      # this key comes before every W and G, for example its gear


GUEST = Driver("Another PC")
PHONE = "A phone, by QR code"
BRIDGES, SLOW = "QR Bridges", "A slow car, to overtake"
LIGHTS = "Day", "Night, with night eyes", "Night, without them"
THINGS = ("Nothing", ""), ("STOP sign and traffic light", "signs"), ("QR cards and no road", "qr")


def drivers():
    """Everything that can drive a virtual car: the Race Cars beside this folder, the newest first, then the other programs of this project"""
    found = {}
    for file in [HERE.parent / "race_car" / "race_car.py", *sorted(HERE.parent.parent.glob("Race_Car_*/race_car.py")), *sorted(HERE.parent.parent.glob("Race_Car_*/race_car/race_car.py"))]:
        try:
            text = file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        name = re.search(r'^[^#\n]*\bTITLE\b[^\n]*"Race Car (\d+)"', text, re.M)
        if name and int(name[1]) >= OLDEST and "IS_FILE" in text and "def only_one" in text:
            found.setdefault(int(name[1]), file)
    out = [Driver("Race Car %d" % n, found[n]) for n in sorted(found, reverse=True)]
    slow = slow_car(out)
    out += [slow] if slow else []
    for name, file, env in (("You, with the arrow keys", HERE.parent / "manual_car" / "manual_car.py", {}),
                            (PHONE, HERE / "phone_car.py", {}),
                            ("Race Car that obeys signs", HERE.parent / "signs" / "race_with_signs.py", dict(RACE_OTHERS="1", RACE_SMALL="1")),
                            (BRIDGES, HERE.parent / "qr_bridges" / "bridges.py", {})):
        if file.exists():
            out.append(Driver(name, file, env))
    return out + [GUEST]


def slow_car(can):
    """The newest Race Car in its slowest gear. In a race it starts as car 1, the others come from behind"""
    return Driver(SLOW, can[0].file, can[0].env, "1") if can else None


def for_phone(plan, cars, i):
    """The numbers of the referee for the page of the phone that drives car i"""
    q, done, (place, behind) = cars[i], cars[i]["laps60"] is not None, place_of(cars, i)
    return dict(laps=round((4 if plan.empty else 1) * float(counted(q)), 2), unit="CARDS" if plan.empty else "LAPS", left=0 if done else round(max(game.RACE_S - float(q["s"]), 0), 1), done=done,
                v=round(float(q["v"]), 1), out=bool(q["out"]), place=int(place), behind=round(float(behind), 1), cars=[[round(float(c[k]), 2) for k in ("x", "y", "th")] for c in cars])


def map_for_phone(plan):
    """The board for its round map, a point every 3 cm. Free floor has none"""
    if plan.empty:
        return ""
    b = plan.board()
    return json.dumps(dict(key=plan.shape, size=[float(q) for q in b.size], way=[float(b.way[0])], **{name: np.round(np.asarray(getattr(b, name))[::6], 1).tolist() for name in ("mid", "left", "right")}))


def told(plan, driver, size, place):
    """What a program is told by its surroundings: where its window stands, that there are other cars, that it is dark"""
    return dict(VIRTUAL_SIZE="%.2f" % size, VIRTUAL_PLACE="%d,%d" % place, **(dict(RACE_OTHERS="1") if plan.race else {}), **(dict(VIRTUAL_NIGHT="1") if plan.night and plan.night_eyes else {}), **driver.env)


class Table:
    """Everything that runs for one game: the cameras, the game, and the programs that drive"""

    def __init__(self, plan, who, places=None, ports=(game.COMMANDS, game.CAMERA)):
        self.plan, self.who, self.state, self.waiting, self.running, self.logs = plan, who, None, False, [], []
        self.guests = own_addresses() if GUEST in who else []
        homes = [None if d is GUEST else "127.0.0.%d" % (i + 2) for i, d in enumerate(who)]
        its, self.pipe = mp.Pipe()
        ends = [mp.Pipe() for _ in who]
        self.jobs = [mp.Process(target=car_view.watch, args=(plan, i, far), daemon=True) for i, (_, far) in enumerate(ends)]
        self.jobs.append(mp.Process(target=game.serve, args=(plan, its, [near for near, _ in ends], homes, self.guests, ports), daemon=True))
        for q in self.jobs:
            q.start()
        self.mouth = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        (HERE / "logs").mkdir(exist_ok=True)
        self.phones = [i for i, d in enumerate(who) if d.name == PHONE]
        if self.phones:
            (HERE / "logs" / "board.json").write_text(map_for_phone(plan), encoding="utf-8")
        for i, (d, home) in enumerate(zip(who, homes)):
            if d.file is not None:
                size, place = (places or window_places(len(who)))[i]
                env = {**os.environ, **told(plan, d, size, place), "VIRTUAL_BOARD": str(HERE / "logs" / "board.json")}
                self.logs.append(open(HERE / "logs" / ("car_%d.txt" % (i + 1)), "w", encoding="utf-8"))
                self.running.append(subprocess.Popen([sys.executable, str(HERE / "join.py"), home, str(i + 1), str(d.file)], env=env, stdout=self.logs[-1], stderr=subprocess.STDOUT, creationflags=0x08000000))
            else:
                self.running.append(None)

    def news(self):
        """The newest state of the game, without waiting for it"""
        try:
            if self.waiting and self.pipe.poll():
                self.state, self.waiting = self.pipe.recv(), False
                for i in self.phones:
                    self.mouth.sendto(json.dumps(for_phone(self.plan, self.state["cars"], i)).encode(), ("127.0.0.1", NEWS_FROM + i + 1))
            if not self.waiting:
                self.pipe.send(("state",))
                self.waiting = True
        except (OSError, EOFError):
            pass
        return self.state

    def tell(self, order):
        try:
            self.pipe.send((order,))
        except OSError:
            pass

    def press(self, key):
        """A key for all programs on this PC"""
        for i, q in enumerate(self.running):
            if q is not None:
                for k in (self.who[i].key, key) if self.who[i].key and key in "wg" else (key,):
                    self.mouth.sendto(k.encode(), ("127.0.0.1", KEYS_FROM + i + 1))

    def close(self):
        """The programs save their drives and end, then the game"""
        self.press("q")
        end = time.perf_counter() + 8
        for q in self.running:
            if q is not None:
                try:
                    q.wait(max(end - time.perf_counter(), 0.1))
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill", "/PID", str(q.pid), "/T", "/F"], capture_output=True, creationflags=0x08000000)       # only what was started here, with its own processes
        self.tell("quit")
        for q in self.jobs:
            q.join(1.0)
            if q.is_alive():
                q.terminate()
        for q in self.logs:
            q.close()
        self.mouth.close()


def window_places(n):
    """(size, (x, y)) of the windows of the programs: beside the window of the game if there is room, else over its lower right corner"""
    wide, high = (ctypes.windll.user32.GetSystemMetrics(k) for k in (0, 1))
    size = min(max((wide - W - 10) / 1440, 0.36), 0.5)
    w, h = int(1440 * size), int(720 * size) + 34
    x = max(min(W + 4, wide - w), 0)
    return [(size, (max(x - (i // max(high // h, 1)) * 60, 0), (i % max(high // h, 1)) * h)) for i in range(n)]


# =====================================================================
# DRAWING
# =====================================================================


class Words:
    """Writes with a font of Windows; without Pillow with the plain one of OpenCV"""

    def __init__(self):
        self.kept, self.fonts = {}, {}
        try:
            from PIL import Image, ImageDraw, ImageFont
            self.tools = Image, ImageDraw, ImageFont
        except ImportError:
            self.tools = None

    def piece(self, text, size, bold):
        key = text, size, bold
        if key not in self.kept:
            if len(self.kept) > 800:
                self.kept.clear()
            if self.tools:
                Image, ImageDraw, ImageFont = self.tools
                if (size, bold) not in self.fonts:
                    try:
                        self.fonts[size, bold] = ImageFont.truetype("seguisb.ttf" if bold else "segoeui.ttf", size)
                    except OSError:
                        self.fonts[size, bold] = ImageFont.load_default(size)
                font = self.fonts[size, bold]
                img = Image.new("L", (int(font.getlength(text)) + 4, int(size * 1.45)))
                ImageDraw.Draw(img).text((1, 0), text, 255, font)
                self.kept[key] = np.asarray(img, np.float32)[..., None] / 255
            else:
                img = np.zeros((int(size * 1.45), int(size * 0.62 * len(text)) + 6), np.uint8)
                cv2.putText(img, text, (1, int(size * 1.05)), cv2.FONT_HERSHEY_SIMPLEX, size / 32, 255, 2 if bold else 1, cv2.LINE_AA)
                self.kept[key] = img.astype(np.float32)[..., None] / 255
        return self.kept[key]

    def __call__(self, out, text, x, y, size=17, color=INK, bold=False, right=False, middle=False):
        """x, y = its upper left corner; right: x is its right end; middle: x is its middle. Returns how wide it is"""
        a = self.piece(str(text), size, bold)
        h, w = a.shape[:2]
        x = int(x - w if right else x - w / 2 if middle else x)
        x0, y0, x1, y1 = max(x, 0), max(int(y), 0), min(x + w, out.shape[1]), min(int(y) + h, out.shape[0])
        if x1 > x0 and y1 > y0:
            a, part = a[y0 - int(y):y1 - int(y), x0 - x:x1 - x], out[y0:y1, x0:x1]
            part[:] = (part * (1 - a) + np.array(color, np.float32) * a + 0.5).astype(np.uint8)
        return w


write = Words()


class Sheet:
    """The board from above"""

    def __init__(self, plan, w, h, x=0, y=0):
        """It fills the place of w times h pixels at x, y"""
        self.b, self.at = plan.board(), (x, y, w, h)
        self.size = (game.FLOOR, game.FLOOR) if plan.empty else tuple(float(q) for q in self.b.size)
        wide, high = self.size
        self.k = min((w - 40) / wide, (h - 40) / high)
        self.x0, self.y0 = x + (w - self.k * wide) / 2, y + (h + self.k * high) / 2
        self.plan = plan

    def dot(self, x, y):
        return int(round(self.x0 + self.k * x)), int(round(self.y0 - self.k * y))

    def line(self, out, P, color, thick, closed=True):
        q = np.stack([self.x0 + self.k * np.asarray(P)[:, 0], self.y0 - self.k * np.asarray(P)[:, 1]], 1)
        cv2.polylines(out, [np.round(q * 16).astype(np.int32)], closed, color, thick, cv2.LINE_AA, 4)

    def draw(self, out):
        b, k = self.b, self.k
        (x0, y1), (x1, y0) = self.dot(0, 0), self.dot(*self.size)
        cv2.rectangle(out, (x0, y0), (x1, y1), WHITE, -1)
        cv2.rectangle(out, (x0, y0), (x1, y1), EDGE, 1)
        if self.plan.empty:
            return self.draw_cards(out)
        for P in (b.left, b.right):
            self.line(out, P, INK, max(round(k * 0.7), 1))
        for x, y, way, long in b.dash:
            d = long / 2 * np.array([math.cos(way), math.sin(way)])
            self.line(out, np.array([(x, y) - d, (x, y) + d]), INK, max(round(k * 0.8), 1), False)
        if self.plan.what == "signs":
            for name, i in self.plan.signs():
                x, y, _ = game.beside(b, i)
                u, v = self.dot(x, y)
                cv2.circle(out, (u, v), 7, INK, 2, cv2.LINE_AA)
                write(out, name.upper(), u, v - 28, 13, INK, True, middle=True)

    def draw_cards(self, out):
        """Free floor, and every QR card as a line with its number"""
        for q, x, y, facing in self.plan.cards()[0]:
            side = 10.5 * np.array([-math.sin(facing), math.cos(facing)])
            self.line(out, np.array([(x, y) - side, (x, y) + side]), INK, 6, False)
            u, v = self.dot(x, y)
            write(out, "%d to %d" % (q.number, q.next), u + 34 * math.cos(facing), v - 11 - 18 * math.sin(facing), 15, INK, True, middle=True)

    def car(self, out, q, i, name, trail=(), row=0):
        """A car as a box with its number, and beside it who drives it. row: so many names stand there already"""
        if len(trail) > 1:
            self.line(out, trail, tuple(int(0.55 * c) for c in COLOURS[i]), 2, False)
        c, s, k = math.cos(q["th"]), math.sin(q["th"]), max(self.k, 4.5) / self.k
        P = np.array([(q["x"] + k * (a * c - b * s), q["y"] + k * (a * s + b * c)) for a, b in ((3.5, 1.1), (2.6, 1.65), (-3.5, 1.65), (-3.5, -1.65), (2.6, -1.65), (3.5, -1.1))])
        q_ = np.array([self.dot(*p) for p in P], np.int32)
        cv2.fillPoly(out, [q_], COLOURS[i], cv2.LINE_AA)
        cv2.polylines(out, [q_], True, INK, 2, cv2.LINE_AA)
        u, v = self.dot(q["x"], q["y"])
        write(out, str(i + 1), u, v - 11, 15, INK if i in (0, 3) else WHITE, True, middle=True)
        write(out, "%d  %s" % (i + 1, name), u + 20, v - 30 - 17 * row, 14, INK, True)


def short(name):
    return name.replace("Race Car that obeys signs", "Signs").replace("You, with the arrow keys", "You").replace(PHONE, "Phone").replace(SLOW, "Slow").replace("Race Car ", "RC ")


def counted(q):
    """The laps that count: those after 60 seconds, until then all"""
    return q["laps"] if q["laps60"] is None else q["laps60"]


def place_of(cars, i):
    """(1 = has driven most laps, so many seconds behind the first one at that one's speed)"""
    first = max(cars, key=counted)
    laps, s = counted(first), first["s"] if first["laps60"] is None else game.RACE_S
    return 1 + sum(counted(q) > counted(cars[i]) + 1e-6 for q in cars), (laps - counted(cars[i])) * s / laps if laps > 0 else 0.0


def show_game(plan, who, sheet, state, trails, note):
    """One picture of the game"""
    out = np.full((H, W, 3), PAPER, np.uint8)
    sheet.draw(out)
    cars = state["cars"] if state else []
    write(out, "SIMULATION", 20, 12, 20, BLUE, True)
    write(out, "   ".join(("RACE: they see each other and can crash" if plan.race else "GHOSTS: they drive through each other", *(["night, " + ("with" if plan.night_eyes else "without") + " night eyes"] if plan.night else []))), 160, 14, 17, SOFT)
    for i, q in enumerate(cars):
        sheet.car(out, q, i, short(who[i].name), trails[i], sum(math.hypot(c["x"] - q["x"], c["y"] - q["y"]) * sheet.k < 60 for c in cars[:i]))
    x, y = W - SIDE + 8, 14
    begun = any(q["laps"] > 0.02 for q in cars)
    for i, q in enumerate(cars):
        cv2.rectangle(out, (x, y), (W - 14, y + 148), WHITE, -1)
        cv2.rectangle(out, (x, y), (W - 14, y + 148), EDGE, 1)
        cv2.rectangle(out, (x + 12, y + 14), (x + 42, y + 40), COLOURS[i], -1)
        cv2.rectangle(out, (x + 12, y + 14), (x + 42, y + 40), INK, 1)
        write(out, i + 1, x + 27, y + 15, 17, INK if i in (0, 3) else WHITE, True, middle=True)
        write(out, who[i].name, x + 54, y + 13, 18, INK, True)
        if who[i] is GUEST and not state["watched"][i]:
            word = "waits for the other PC"
        elif not state["watched"][i]:
            word = "the program is starting"
        else:
            word = "OFF THE ROAD" if q["out"] else "drives" if q["moving"] and abs(q["v"]) > 1 else "stands"
        if begun and len(cars) > 1:
            place, behind = place_of(cars, i)
            write(out, "%d." % place, W - 28, y + 36, 30, BLUE, True, right=True)
            if place > 1:
                write(out, "+%.1f s" % behind, W - 28, y + 76, 15, INK, True, right=True)
        write(out, word, W - 28, y + 15, 15, INK if q["out"] else SOFT, q["out"], right=True)
        w, unit = write(out, "%d" % round(4 * counted(q)) if plan.empty else "%.2f" % counted(q), x + 12, y + 46, 34, INK, True), "cards" if plan.empty else "laps"
        write(out, unit + " in 60 s" if q["laps60"] is not None else "%s in %.0f s" % (unit, q["s"]), x + 20 + w, y + 64, 16, SOFT)
        cv2.rectangle(out, (x + 12, y + 100), (W - 28, y + 106), EDGE, -1)
        cv2.rectangle(out, (x + 12, y + 100), (x + 12 + int((W - 40 - x) * min(q["s"] / game.RACE_S, 1.0)), y + 106), BLUE, -1)
        text = "best %s %s" % ("round" if plan.empty else "lap", "%.2f s" % q["best"] if q["best"] else "-") + ("" if plan.empty else "   off the road %d" % q["outs"])
        text += ("   hits %d   overtook %d" % (q["hits"], q["passed"]) if plan.race else "") + ("   signs %d of %d" % (q["obeyed"], q["obeyed"] + q["missed"]) if plan.what == "signs" else "")
        write(out, text, x + 12, y + 114, 16 if len(text) < 44 else 14 if len(text) < 56 else 12, INK)
        y += 158
    if state and state["trouble"]:
        write(out, "An address is taken: %s. Is another Virtual Car open?" % state["trouble"][0], 20, H - FOOT - 60, 16, INK, True)
    if note:
        write(out, note, 20, H - FOOT - 32, 17, INK, True)
    cv2.rectangle(out, (0, H - FOOT), (W, H), INK, -1)
    write(out, "All cars:   W warm-up     G race     SPACE stop     H back to the start          M menu     Q quit", 20, H - FOOT + 9, 17, WHITE)
    return out


# =====================================================================
# THE TWO PAGES
# =====================================================================


class Menu:
    """The first page. Mouse, or the arrow keys and Enter"""

    def __init__(self, can):
        self.can = [Driver("Nobody"), *can]
        best = 1 if len(can) > 1 else 0
        self.first = best, min(best + 1, len(can) - 1), 0, 0
        self.rows = [["Board", [q for q, _ in BOARDS], 0], ["Cars", ["Ghosts", "Race"], 0], ["Light", list(LIGHTS), 0], ["Beside the road", [q for q, _ in THINGS], 0],
                     *(["Car %d" % (i + 1), [q.name for q in self.can], self.first[i]] for i in range(game.MOST))]
        self.on, self.done, self.spots, self.sheet, self.shown = 0, None, [], None, None

    def plan(self):
        b, race, night, what = (q[2] for q in self.rows[:4])
        who = [self.can[q[2]] for q in self.rows[4:] if q[2] > 0]
        return game.Plan(**BOARDS[b][1], race=race == 1, night=night > 0, night_eyes=night != 2, what=THINGS[what][1], cars=max(len(who), 1)), who

    def change(self, row, by):
        q, was = self.rows[row], self.rows[3][2]
        q[2] = (q[2] + by) % len(q[1])
        if row == 3:                                   # Race Cars need a road, QR Bridges needs cards: the drivers change with it
            bridges = next((i for i, d in enumerate(self.can) if d.name == BRIDGES), 0)
            if THINGS[q[2]][1] == "qr" or THINGS[was][1] == "qr":
                for car, usual in zip(self.rows[4:], self.first):
                    car[2] = usual if THINGS[q[2]][1] != "qr" else bridges if car is self.rows[4] else 0

    def key(self, key):
        """Returns False when the program shall end"""
        k = key & 0xFF
        if key in (2490368, 65362):
            self.on = (self.on - 1) % len(self.rows)
        elif key in (2621440, 65364):
            self.on = (self.on + 1) % len(self.rows)
        elif key in (2424832, 65361):
            self.change(self.on, -1)
        elif key in (2555904, 65363) or k == 32:
            self.change(self.on, 1)
        elif k == 13 and self.plan()[1]:
            self.done = True
        return k not in (ord("q"), ord("Q"), 27)

    def mouse(self, event, x, y, *_):
        for (x0, y0, x1, y1), row, by in self.spots:
            if x0 <= x < x1 and y0 <= y < y1:
                if row is not None:
                    self.on = row
                if event == cv2.EVENT_LBUTTONDOWN:
                    if row is None:
                        self.done = bool(self.plan()[1])
                    else:
                        self.change(row, by)

    def draw(self):
        out, self.spots = np.full((H, W, 3), PAPER, np.uint8), []
        plan, who = self.plan()
        if self.shown != (self.rows[0][2], plan.empty):
            self.sheet, self.shown = Sheet(plan, 700, 560, 20, 100), (self.rows[0][2], plan.empty)
        self.sheet.plan = plan
        self.sheet.draw(out)
        write(out, "Virtual Car", 24, 18, 34, INK, True)
        write(out, "SIMULATION. Every program connects to it as if it were the real car: same address, same commands, same camera.", 24, 64, 16, SOFT)
        y = 100
        for i, (name, choices, at) in enumerate(self.rows):
            y += 18 if i == 4 else 0
            if i == self.on:
                cv2.rectangle(out, (740, y), (W - 24, y + 52), WHITE, -1)
                cv2.rectangle(out, (740, y), (W - 24, y + 52), BLUE, 2)
            write(out, name, 756, y + 14, 17, SOFT)
            write(out, choices[at], 1080, y + 13, 18, INK, True, middle=True)
            for sign, x, by in (("<", 900, -1), (">", W - 44, 1)):
                write(out, sign, x, y + 10, 22, BLUE, True, middle=True)
            self.spots += [((740, y, 1080, y + 52), i, -1), ((1080, y, W - 24, y + 52), i, 1)]
            y += 58
        cv2.rectangle(out, (740, y + 14), (W - 24, y + 70), BLUE if who else EDGE, -1)
        write(out, "START" if who else "choose a driver", 740 + (W - 764) // 2, y + 25, 24, WHITE, True, middle=True)
        self.spots.append(((740, y + 14, W - 24, y + 70), None, 0))
        hint = "Ghosts drive through each other: that compares programs." if not plan.race else "A race: they start one behind the other, see each other and can crash. A slow car as car 1 has to be overtaken."
        if plan.empty:
            hint = "Every card says where the next one is. A Race Car needs a road, so here QR Bridges drives, or you."
        write(out, hint, 24, 672, 17, INK)
        if any(d.name == PHONE for d in who):
            write(out, "A phone: its window shows a QR code. Scan it, phone and PC in the same WiFi, and drive with your thumbs.", 24, 698, 16, SOFT)
        elif GUEST in who:
            write(out, "Another PC: it joins the hotspot of this PC, then its program starts as at the real car. See README.", 24, 698, 16, SOFT)
        write(out, "Arrow keys and Enter, or the mouse.   Q = quit", 24, H - 34, 15, SOFT)
        return out


def closed():
    return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1


def choose(can):
    """The first page. Returns (plan, drivers), or None = quit"""
    menu = Menu(can)
    cv2.imshow(TITLE, menu.draw())
    cv2.setMouseCallback(TITLE, menu.mouse)
    while True:
        cv2.imshow(TITLE, menu.draw())
        if not menu.key(cv2.waitKeyEx(30)) or closed():
            return None
        if menu.done:
            cv2.setMouseCallback(TITLE, lambda *_: None)
            return menu.plan()


def write_down(plan, who, i, q):
    """One line for every measured run, in results.csv: so versions can be compared later"""
    name = "QR cards" if plan.empty else next((n for n, b in BOARDS if b.get("shape") == plan.shape and b.get("number", plan.number) == plan.number), "%s %d" % (plan.shape, plan.number))
    file = HERE / "results.csv"
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        if new:
            table.writerow(FIELDS)
        table.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, "race" if plan.race else "ghosts", "night" if plan.night else "day", {q: n for n, q in THINGS}[plan.what], i + 1, who[i].name,
                        "%.2f" % q["laps60"], "%.2f" % q["best"] if q["best"] else "", q["outs"], q["hits"], q["obeyed"], q["missed"], q["passed"]])


def play(plan, who, plan_of_keys=None):
    """One game. Returns True = back to the first page. plan_of_keys: [(second, key), ...] for tests"""
    table, sheet = Table(plan, who), Sheet(plan, W - SIDE, H - FOOT - 60, 0, 40)
    trails, noted, note, todo, begun = [deque(maxlen=40) for _ in who], [False] * len(who), "", list(plan_of_keys or ()), time.perf_counter()
    try:
        while True:
            state = table.news()
            if state:
                for i, q in enumerate(state["cars"]):
                    trails[i].append((q["x"], q["y"]))
                    if q["laps60"] is not None and not noted[i]:
                        write_down(plan, who, i, q)
                    noted[i] = q["laps60"] is not None
                if not state["ready"]:
                    note = "The cameras are starting..."
                elif note.startswith("The cameras"):
                    note = "Wait until every program shows its picture. Then " + ("G: they look for the first card." if plan.empty else "W: all cars learn the road.")
                elif all(noted):
                    order = sorted(range(len(who)), key=lambda i: -state["cars"][i]["laps60"])
                    note = "60 seconds: " + "    ".join("%d. %s %.2f laps" % (k + 1, short(who[i].name), state["cars"][i]["laps60"]) for k, i in enumerate(order))
            cv2.imshow(TITLE, show_game(plan, who, sheet, state, trails, note))
            key = cv2.waitKey(40) & 0xFF
            if todo and time.perf_counter() - begun > todo[0][0]:
                key = ord(todo.pop(0)[1])
            if closed() or key in (ord("q"), ord("Q"), 27):
                return False
            if key in (ord("m"), ord("M")):
                return True
            if key in (ord("w"), ord("W"), ord("g"), ord("G")):
                table.tell("run")
                table.press("w" if key in (ord("w"), ord("W")) else "g")
                note = "All cars: warm-up lap." if key in (ord("w"), ord("W")) else "All cars: race."
            elif key == 32:
                table.press(" ")
                note = "All cars: stop."
            elif key in (ord("h"), ord("H")):
                table.press(" ")
                table.tell("home")
                note = "All cars are back at the start."
    finally:
        cv2.imshow(TITLE, show_game(plan, who, sheet, table.state, trails, "The programs save their drives..."))
        cv2.waitKey(1)
        table.close()


def from_words(words, can):
    """The plan of a start without the first page: ghosts or race, night or dark, signs or qr, shape=.., number=.., seed=.., numbers of versions, slow, manual, phone, obeys, bridges, guest"""
    plan, who = game.Plan(), []
    for q in words:
        if q in ("race", "ghosts", "day", "night"):
            plan.race, plan.night = q == "race" or plan.race and q != "ghosts", q == "night" or plan.night and q != "day"
        elif q == "dark":
            plan.night, plan.night_eyes = True, False
        elif q in ("signs", "qr"):
            plan.what = q
        elif "=" in q:
            name, value = q.split("=", 1)
            setattr(plan, name, value if name == "shape" else int(value))
        else:
            name = dict(manual="You, with the arrow keys", phone=PHONE, obeys="Race Car that obeys signs", bridges=BRIDGES, slow=SLOW, guest=GUEST.name).get(q, "Race Car " + q)
            who.append(next((d for d in can if d.name == name), None))
            if who[-1] is None:
                sys.exit("There is no %s. There are: %s" % (name, ", ".join(d.name for d in can)))
    if not 1 <= len(who) <= game.MOST:
        sys.exit("One to %d cars." % game.MOST)
    plan.cars = len(who)
    return plan, who


def main():
    can = drivers()
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(TITLE, np.full((H, W, 3), PAPER, np.uint8))
    cv2.moveWindow(TITLE, 0, 0)
    given = from_words(sys.argv[1:], can) if len(sys.argv) > 1 else None
    while True:
        chosen, given = given or choose(can), None
        if chosen is None or not play(*chosen):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    mp.freeze_support()
    main()
