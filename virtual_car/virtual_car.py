"""Virtual Car: a simulated car on this PC that speaks exactly like the real one. Start: "Virtual Car.bat". SIMULATION: nothing here is a result of the real car.

First page: the board, GHOSTS or RACE, day or night, what stands beside the road, and who drives: any Race Car from 9 on, you with the keyboard, a phone, or a program on another PC.
Then the game in the 3D world of the simulator: the board from above, everybody's laps, how often off the road, hits. One key starts all cars at the same moment.
A click on a car (or 1 to 4): the view from behind it or through its camera, with the instruments of the simulator.

Without the first page, for whoever likes it:
    python virtual_car.py shape=bean number=7 race night signs 27 19 manual hands phone guest    dark = night without the night eyes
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
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import car_view  # noqa: E402
import game  # noqa: E402
import paint  # noqa: E402
import stage  # noqa: E402
import traffic  # noqa: E402
from radio import own_addresses  # noqa: E402

TITLE = "Virtual Car, SIMULATION"
W, H, SIDE, FOOT = paint.W, paint.H, 400, 44            # the window; the table on the right; the line with the keys
COLOURS = (0, 190, 245), (45, 45, 210), (190, 105, 30), (236, 236, 236)             # car 1 to 4, as car_view.LOOKS. The number on every car says the same
FRAME_S = 0.033                                        # one picture: the programs that drive need the PC too
APART = int(os.environ.get("VIRTUAL_APART", "0"))      # only for tests: other addresses and ports, so they run beside an open Virtual Car
KEYS_FROM, NEWS_FROM, OLDEST = 47400 + APART, 47500, 9 # as in join.py and phone_car.py; the first Race Car that can be plugged in like this
KEYS = paint.Strip(((ord("w"), "W", "warm-up"), (ord("g"), "G", "race"), (32, "SPACE", "stop"), (ord("h"), "H", "to the start"), (ord("m"), "M", "menu"), (27, "ESC", "close")))      # under the picture, to click on
PICKS = paint.Strip(((27, "ESC", "close"), (13, "ENTER", "start")))
VIEWS = ("behind", "BEHIND"), ("camera", "CAMERA"), ("above", "ABOVE")      # as in the simulator
PANELS = (0, 0, W - SIDE, 70), (W - SIDE - 6, 0, W, H), (0, H - 104, W, H)     # there the view from above has no road
PANELS_SIGNS = (0, 0, W - SIDE, 142), PANELS[1], (0, H - 176, W, H), (0, 0, 80, H)      # with signs round the road there has to be room for their faces
PREVIEW = (24, 122, 690, 482)                          # the board on the first page
CUT = int(H * PREVIEW[2] / PREVIEW[3])                 # so many columns of the 3D picture are seen there
SMALL_MAP = W - 138, 136, 112                          # middle and radius of the round map of the instruments (simulator/hud.py)
BIG_S = 1.5                                            # the big warning goes away after so long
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
HANDS = "You, with your hands"
OBEYS = "Race Car that obeys signs"
BRIDGES, SLOW = "QR Bridges", "A slow car, to overtake"
LIGHTS = "Day", "Night, with night eyes", "Night, without them"
WAYS = "Clockwise", "Anti-clockwise"
SIGNS = ("No signs", ""), ("STOP and traffic light", "signs"), ("SPEED 50, people, bump, END", "road"), ("All of them", "signs+road")
THINGS = ("Nothing", ""), ("A cone and a person", "objects"), ("QR cards and no road", "qr")
BOARD, WAY, CARS, LIGHT, SIGN, THING, CAR = range(7)    # the rows of the first page; from CAR on the four cars
READY_S, STANDS_S, LATE_S = 1.5, 4.0, 45.0             # a program has seen the road when its camera has run for so long. After the warm-up the race begins when all have stood for so long, or so long after the first one was ready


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
                            (HANDS, HERE.parent / "hand_steering" / "hand_car.py", {}),
                            (PHONE, HERE / "phone_car.py", {}),
                            (OBEYS, HERE.parent / "signs" / "race_with_signs.py", dict(RACE_OTHERS="1", RACE_SMALL="1")),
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


def maps_of_the_simulator():
    """The simulator hands over all its maps when it opens this window: they come before the boards that are only here, and each keeps its world"""
    out = []
    try:
        for name, file, world in json.loads(os.environ.get("VIRTUAL_MAPS", "[]")):
            shape = str(Path(file).with_suffix(""))
            out.append((name, dict(shape=shape)))
            stage.PLACES[shape] = world
    except (ValueError, TypeError):
        pass
    return tuple(out) + (tuple(q for q in BOARDS if "number" in q[1]) if out else BOARDS)      # the boards of the lab are among those of the simulator


def hidden(driver):
    """Does its program need no window? The hands have to see themselves, and the phone needs the QR code"""
    return driver.file is not None and driver.name not in (HANDS, PHONE)


def called(who):
    """What stands beside the number of every car. The version only when two different ones drive against each other"""
    versions = {d.name for d in who if re.fullmatch(r"Race Car \d+", d.name)}
    return [d.name if d.name in versions and len(versions) > 1 else "Race car" if d.name in versions or d.name == OBEYS else "Slow car" if d.name == SLOW else short(d.name) for d in who]


def told(plan, driver, size, place):
    """What a program is told by its surroundings: where its window stands, that there are other cars, that it is dark"""
    out = dict(VIRTUAL_SIZE="%.2f" % size, VIRTUAL_PLACE="%d,%d" % place)
    if plan.race or plan.objects:
        out["RACE_OTHERS"] = "1"
    if plan.objects:
        out["RACE_SMALL"] = "1"
    if plan.night and plan.night_eyes:
        out["VIRTUAL_NIGHT"] = "1"
    if hidden(driver):
        out.update(VIRTUAL_HIDDEN="1", VIRTUAL_GAME=str(os.getpid()))
    return {**out, **driver.env}                       # a driver may bring the same words: the one that obeys signs, in a race


class Table:
    """Everything that runs for one game: the cameras, the game, and the programs that drive"""

    def __init__(self, plan, who, places=None, ports=(game.COMMANDS, game.CAMERA)):
        self.plan, self.who, self.state, self.waiting, self.running, self.logs = plan, who, None, False, [], []
        self.guests = own_addresses() if GUEST in who else []
        homes = [None if d is GUEST else "127.0.0.%d" % (i + 2 + APART) for i, d in enumerate(who)]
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
                if d.name == HANDS and places is None:             # one has to see one's hands in it
                    size, place = 0.6, (max(ctypes.windll.user32.GetSystemMetrics(0) - 864, 0), place[1])
                env = {**os.environ, **told(plan, d, size, place), "VIRTUAL_BOARD": str(HERE / "logs" / "board.json")}
                self.logs.append(open(HERE / "logs" / ("car_%d.txt" % (i + 1)), "w", encoding="utf-8"))
                self.running.append(subprocess.Popen([sys.executable, str(HERE / "join.py"), home, str(i + 1), str(d.file)], env=env, stdout=self.logs[-1], stderr=subprocess.STDOUT, creationflags=0x08000000))
            else:
                self.running.append(None)

    def news(self, look=None):
        """The newest state of the game, without waiting for it. look: the car whose camera picture is wanted with it"""
        try:
            if self.waiting and self.pipe.poll():
                self.state, self.waiting = self.pipe.recv(), False
                for i in self.phones:
                    self.mouth.sendto(json.dumps(for_phone(self.plan, self.state["cars"], i)).encode(), ("127.0.0.1", NEWS_FROM + i + 1))
            if not self.waiting:
                self.pipe.send(("state", look))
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


def wide_of(words, size, bold=True):
    return cv2.getTextSize((W, H), words, (0, 0), paint.SANS, int(size), 700 if bold else 500)[2]


def write(out, words, x, y, size=17, color=paint.TEXT, bold=False, right=False, middle=False, room=None):
    """x, y = its upper left corner; right: x is its right end; middle: x is its middle; room: longer words get smaller. Returns how wide it is"""
    words, base = str(words), y + 1.05 * size
    if room is not None:
        wide = wide_of(words, size, bold)
        size = size if wide <= room else max(int(size * room / wide), 8)
    return paint.text(out, words, x, base, size, color, 700 if bold else 500, "right" if right else "center" if middle else "left")


def label(out, words, u, v, end, size=14):
    """White words on a small dark plate, so they can be read on every ground. It begins at u, v and stays before end"""
    wide = wide_of(words, size) + 14
    u, v = max(min(int(u), end - wide - 4), 4), int(v)
    paint.glass(out, u, v, wide, size + 9, paint.NIGHT, 0.78)
    write(out, words, u + 7, v + 2, size, paint.WHITE, True)


def plate(out, i, x, y, w=36, h=26):
    """The number of car i + 1 on its colour"""
    q = paint.slant(x + 6, x + w, y, y + h, 0.2)
    cv2.fillConvexPoly(out, q, COLOURS[i], cv2.LINE_AA, 4)
    cv2.polylines(out, [q], True, paint.WHITE, 1, cv2.LINE_AA, 4)
    write(out, i + 1, x + w / 2, y + 3, 19, paint.INK if i in (0, 3) else paint.WHITE, True, middle=True)


@lru_cache(2)
def page(name):
    """(the ground of a page with everything on it that never changes, where its head ends). Take a copy to draw on"""
    out = paint.floor().copy()
    return out, head(out, name == "game")


def head(out, playing):
    """The name at the top and the keys at the bottom. Returns where the name ends"""
    size, base = (30, 56) if playing else (42, 66)
    paint.chequers(out, 0, 0, W)
    x = 44 + paint.italic(out, "VIRTUAL CAR", 24, base, size)
    cv2.fillConvexPoly(out, np.array([(x + 9, base - 27), (x + 149, base - 27), (x + 140, base + 3), (x, base + 3)], np.int32), paint.NIGHT, cv2.LINE_AA)
    paint.text(out, "SIMULATION", x + 75, base - 5, 19, paint.WHITE, 700, "center", paint.ITALIC)
    if playing:
        write(out, "CLICK A CAR = ITS VIEW", W - 20, H - FOOT + 13, 17, paint.YELLOW, True, right=True)
    else:
        paint.stripe(out, 0, 82, W)
        write(out, "Every program connects to it as if it were the real car: same address, same commands, same camera.", 24, 92, 17, paint.SOFT)
        write(out, "ARROW KEYS and ENTER, or the mouse        Q = quit", W / 2, 686, 17, paint.TEXT, True, middle=True)
    return x + 149


class Sheet:
    """The board from above, as on the maps of the simulator: asphalt with white lines on a bright ground"""

    def __init__(self, plan, w, h, x=0, y=0):
        """It fills the place of w times h pixels at x, y"""
        self.b, self.at = plan.board(), (x, y, w, h)
        self.size = (game.FLOOR, game.FLOOR) if plan.empty else tuple(float(q) for q in self.b.size)
        wide, high = self.size
        self.k = min((w - 40) / wide, (h - 40) / high)
        self.x0, self.y0 = x + (w - self.k * wide) / 2, y + (h + self.k * high) / 2
        self.plan, self.img = plan, None

    def dot(self, x, y):
        return int(round(self.x0 + self.k * x)), int(round(self.y0 - self.k * y))

    def points(self, P):
        """In sixteenths of a pixel, for shift = 4"""
        return np.round(16 * np.stack([self.x0 + self.k * np.asarray(P)[:, 0], self.y0 - self.k * np.asarray(P)[:, 1]], 1)).astype(np.int32)

    def line(self, out, P, color, thick, closed=True):
        cv2.polylines(out, [self.points(P)], closed, color, thick, cv2.LINE_AA, 4)

    def ground(self):
        """Painted once: a bright ground, and on it the road, or the free floor of the QR cards"""
        x, y, w, h = self.at
        img = np.zeros((H, W, 3), np.uint8)
        img[y:y + h, x:x + w] = paint.ground_of(self.plan.shape, w, h)
        if self.plan.empty:
            (x0, y1), (x1, y0) = self.dot(0, 0), self.dot(*self.size)
            paint.sheet(img, x0, y0, x1 - x0, y1 - y0, paint.ASPHALT, 5, paint.WHITE)
        else:
            road, dark = [self.points(q) for q in (self.b.left, self.b.right)], np.zeros((H, W), np.uint8)
            cv2.fillPoly(dark, [q + np.int32([48, 96]) for q in road], 130, cv2.LINE_AA, 4)        # its shadow falls down and a little to the right
            img = cv2.multiply(img, cv2.cvtColor(255 - cv2.GaussianBlur(dark, (0, 0), 6), cv2.COLOR_GRAY2BGR), scale=1 / 255)
            cv2.fillPoly(img, road, paint.ASPHALT, cv2.LINE_AA, 4)
            for P in (self.b.left, self.b.right):
                self.line(img, P, paint.WHITE, max(round(0.9 * self.k), 2))
            for a, b, way, long in self.b.dash:
                d = long / 2 * np.array([math.cos(way), math.sin(way)])
                self.line(img, np.array([(a, b) - d, (a, b) + d]), paint.WHITE, max(round(0.8 * self.k), 1), False)
        return img[y:y + h, x:x + w].copy()

    def draw(self, out):
        if self.img is None:
            self.img = self.ground()
        x, y, w, h = self.at
        paint.sheet(out, x, y, w, h, lift=5)
        out[y:y + h, x:x + w] = self.img
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), paint.WHITE, 2)
        if self.plan.empty:
            return self.draw_cards(out)
        if self.plan.shown:
            for name, i in self.plan.signs():
                a, b, _ = self.plan.spot(name, i)
                u, v = self.dot(a, b)
                cv2.circle(out, (u, v), 8, paint.WHITE, -1, cv2.LINE_AA)
                cv2.circle(out, (u, v), 8, paint.INK, 2, cv2.LINE_AA)
                word = "LIGHT" if name == "light" else traffic.short(name)
                label(out, word, u - wide_of(word, 13) / 2 - 7, v - 34, x + w, 13)

    def draw_cards(self, out):
        """Every QR card on the free floor as a line with its number"""
        for q, x, y, facing in self.plan.cards()[0]:
            side = 10.5 * np.array([-math.sin(facing), math.cos(facing)])
            self.line(out, np.array([(x, y) - side, (x, y) + side]), paint.WHITE, 6, False)
            words, (u, v) = "%d to %d" % (q.number, q.next), self.dot(x, y)
            label(out, words, u + 38 * math.cos(facing) - wide_of(words, 15) / 2 - 7, v - 12 - 24 * math.sin(facing), self.at[0] + self.at[2], 15)

    def car(self, out, q, i, name, trail=(), row=0):
        """A car as a box with its number, and beside it who drives it. row: so many names stand there already"""
        if len(trail) > 1:
            self.line(out, trail, COLOURS[i], 3, False)
        c, s, k = math.cos(q["th"]), math.sin(q["th"]), max(self.k, 4.5) / self.k
        P = np.array([(q["x"] + k * (a * c - b * s), q["y"] + k * (a * s + b * c)) for a, b in ((3.5, 1.1), (2.6, 1.65), (-3.5, 1.65), (-3.5, -1.65), (2.6, -1.65), (3.5, -1.1))])
        box = np.array([self.dot(*p) for p in P], np.int32)
        cv2.fillPoly(out, [box + np.int32([2, 4])], paint.INK, cv2.LINE_AA)
        cv2.fillPoly(out, [box], COLOURS[i], cv2.LINE_AA)
        cv2.polylines(out, [box], True, paint.WHITE, 2, cv2.LINE_AA)
        u, v = self.dot(q["x"], q["y"])
        write(out, i + 1, u, v - 10, 16, paint.INK if i in (0, 3) else paint.WHITE, True, middle=True)
        label(out, "%d  %s" % (i + 1, name), u + 18, v - 36 - 24 * row, self.at[0] + self.at[2])


def short(name):
    return name.replace("Race Car that obeys signs", "Signs").replace(HANDS, "Hands").replace("You, with the arrow keys", "You").replace(PHONE, "Phone").replace(SLOW, "Slow").replace("Race Car ", "RC ")


def counted(q):
    """The laps that count: those after 60 seconds, until then all"""
    return q["laps"] if q["laps60"] is None else q["laps60"]


def place_of(cars, i):
    """(1 = has driven most laps, so many seconds behind the first one at that one's speed)"""
    first = max(cars, key=counted)
    laps, s = counted(first), first["s"] if first["laps60"] is None else game.RACE_S
    return 1 + sum(counted(q) > counted(cars[i]) + 1e-6 for q in cars), (laps - counted(cars[i])) * s / laps if laps > 0 else 0.0


def trouble_of(state):
    """What the visitor has to know when the game cannot go on, or "" """
    if state and state.get("broken"):
        return "!  %s. Press M and start again." % state["broken"][0]
    return "!  An address is taken: %s. Is another Virtual Car open?" % state["trouble"][0] if state and state["trouble"] else ""


def show_game(plan, who, sheet, state, trails, note, world=None):
    """One picture of the game from above. world: the 3D world (stage.Stage) and the cars in it; without it the board is drawn flat"""
    cars = state["cars"] if state else []
    if world:
        out = world[0].above(world[1], trails, state["t"] if state else 0.0)
        paint.glass(out, 0, 0, W - SIDE - 4, 68, paint.RACE, 0.86)
        x = head(out, True)
    else:
        ground, x = page("game")
        out = ground.copy()
    mode = "RACE: they see each other and can crash" if plan.race else "GHOSTS: they drive through each other"
    write(out, mode + ("   night, %s night eyes" % ("with" if plan.night_eyes else "without") if plan.night else ""), x + 18, 36, 17, paint.SOFT, room=W - SIDE - 24 - x)
    if world:
        names = []
        for i, q in enumerate(world[1][:len(cars)]):
            (u, v), _ = world[0].dot(q["x"], q["y"], 3.0)
            words, v = "%d  %s" % (i + 1, called(who)[i]), v - 40
            wide = wide_of(words, 14) + 18
            while any(abs(v - y) < 25 and u < x + more and x < u + wide for x, y, more in names):       # two cars side by side: one name over the other
                v -= 25
            names.append((u, v, wide))
            label(out, words, u + 20, v, W - SIDE)
    else:
        sheet.draw(out)
    for i, q in enumerate(cars if not world else ()):
        sheet.car(out, q, i, called(who)[i], trails[i], sum(math.hypot(c["x"] - q["x"], c["y"] - q["y"]) * sheet.k < 60 for c in cars[:i]))
    x, y, wide = W - SIDE + 8, 26, SIDE - 22
    begun = any(q["laps"] > 0.02 for q in cars)
    for i, q in enumerate(cars):
        if world:
            paint.glass(out, x, y, wide, 148, paint.PAPER, 0.84)
        else:
            paint.sheet(out, x, y, wide, 148, paint.PAPER, 4, paint.EDGE)
        plate(out, i, x + 12, y + 12)
        if who[i] is GUEST and not state["watched"][i]:
            word = "waits for the other PC"
        elif not state["watched"][i]:
            word = "the program is starting"
        else:
            word = "! OFF THE ROAD" if q["out"] else "drives" if q["moving"] and abs(q["v"]) > 1 else "stands"
        used = write(out, word, x + wide - 14, y + 17, 15, paint.ALERT if q["out"] else paint.SOFT, q["out"], right=True)
        write(out, called(who)[i], x + 58, y + 14, 19, paint.TEXT, True, room=wide - 84 - used)
        if begun and len(cars) > 1:
            place, behind = place_of(cars, i)
            paint.italic(out, "%d." % place, x + wide - 14, y + 74, 38, paint.YELLOW, "right")
            if place > 1:
                write(out, "+%.1f s" % behind, x + wide - 14, y + 79, 15, paint.TEXT, True, right=True)
        used, unit = write(out, "%d" % round(4 * counted(q)) if plan.empty else "%.2f" % counted(q), x + 14, y + 45, 40, paint.TEXT, True), "cards" if plan.empty else "laps"
        write(out, unit + " in 60 s" if q["laps60"] is not None else "%s in %.0f s" % (unit, q["s"]), x + 24 + used, y + 48, 17, paint.SOFT)
        write(out, "best %s %s" % ("round" if plan.empty else "lap", "%.2f s" % q["best"] if q["best"] else "-"), x + 24 + used, y + 70, 17, paint.TEXT, True)
        cv2.rectangle(out, (x + 14, y + 101), (x + wide - 14, y + 109), paint.NIGHT, -1)
        cv2.rectangle(out, (x + 14, y + 101), (x + 14 + int((wide - 28) * min(q["s"] / game.RACE_S, 1.0)), y + 109), paint.BLUE, -1)
        text = ("" if plan.empty else "off the road %d" % q["outs"]) + ("   hits %d   overtook %d" % (q["hits"], q["passed"]) if plan.race else "") + ("   %s %d of %d" % ("signs" if not plan.objects else "right" if plan.signed else "not touched", q["obeyed"], q["obeyed"] + q["missed"]) if plan.shown else "")
        write(out, text.strip(), x + 14, y + 119, 17, paint.TEXT, room=wide - 28)
        y += 158
    room = W - SIDE - 28
    wrong = trouble_of(state)
    if wrong:
        paint.glass(out, 20, 84, room, 36, paint.NIGHT, 0.85)
        write(out, wrong, 32, 92, 18, paint.ALERT, True, room=room - 24)
    if note:
        paint.glass(out, 20, H - FOOT - 44, room, 36, paint.NIGHT, 0.62)
        write(out, note, 32, H - FOOT - 36, 18, paint.TEXT, True, room=room - 24)
    return out


def values(plan, who, cars, i, mode, off_s):
    """What the instruments of the simulator show for car i. mode: what was started for all; off_s: so long it has been off the road"""
    q, hand = cars[i], who[i].name in (HANDS, PHONE, "You, with the arrow keys")
    out = dict(word="OFF THE ROAD" if q["out"] else "READY" if not q["moving"] else "YOU DRIVE" if hand else mode, laps=max(float(counted(q)), 0.0), last=q["last"], best=q["best"], time=q["s"], left=None)
    if q["moving"] and (mode == "RACE" or hand):
        left = max(game.RACE_S - q["s"], 0.0)
        lap = q["best"] or plan.board().lap / 45.0
        out.update(left=left, goal=out["laps"] + left / lap, share=1.0 - left / game.RACE_S)
    if q["out"] and off_s < BIG_S:
        out["warning"] = "OFF THE ROAD"
    return out


class Look:
    """Which car the window shows, and from where. Buttons, clicks and keys"""

    def __init__(self, n, world):
        self.n, self.world, self.view, self.me, self.at, self.spots = n, world, "above", 0, (-1, -1), []
        self.b_view = [paint.Button(words, 330 + 98 * i, 680, 92, 28, paint.BLUE, 15) for i, (_, words) in enumerate(VIEWS)]
        self.b_car = [paint.Button(str(i + 1), 636 + 50 * i, 680, 44, 28, paint.BLUE, 16) for i in range(n)]
        self.b_world = paint.Button("WORLD", 850, 680, 100, 28, size=15)

    def go(self, me=None, view=None):
        """To this car; from above first to the view from behind"""
        if self.world is None or me is not None and me >= self.n:
            return
        self.view = view or ("behind" if self.view == "above" else self.view)
        self.me = self.me if me is None else me

    def key(self, k):
        if ord("1") <= k <= ord("4"):
            self.go(k - ord("1"))
        elif k == ord("0"):
            names = [q for q, _ in VIEWS]
            self.go(view=names[(names.index(self.view) + 1) % 3])
        elif k in (ord("v"), ord("V")) and self.world:
            self.world.other_place()

    def mouse(self, event, x, y, *_):
        self.at = x, y
        if self.view == "above":
            if event == cv2.EVENT_LBUTTONDOWN:
                for i, (x0, y0, x1, y1) in self.spots:
                    if x0 <= x < x1 and y0 <= y < y1:
                        return self.go(i)
            return
        if event == cv2.EVENT_LBUTTONDOWN and math.hypot(x - SMALL_MAP[0], y - SMALL_MAP[1]) < SMALL_MAP[2]:      # the small round map opens the whole one
            self.view = "above"
            return
        for i, b in enumerate(self.b_view):
            if b.hit(event, x, y):
                return self.go(view=VIEWS[i][0])
        for i, b in enumerate(self.b_car):
            if b.hit(event, x, y):
                return self.go(i)
        if self.b_world.hit(event, x, y):
            self.world.other_place()

    def find_spots(self, cars):
        """Where a click means a car in the view from above: the car itself, the nearest one to the front, or its table"""
        dots = [self.world.dot(q["x"], q["y"], 1.5)[0] for q in cars] if self.world and self.world.scene is not None else []
        self.spots = [(i, (u - 34, v - 34, u + 34, v + 34)) for i, (u, v) in enumerate(dots)] + [(i, (W - SIDE + 8, 26 + 158 * i, W - 14, 174 + 158 * i)) for i in range(self.n)]

    def draw(self, plan, who, state, cars, trails, note, mode, off_s):
        """Car me from behind or through its camera, with everything the simulator shows"""
        i, now = self.me, state["cars"]
        out = self.world.follow(self.view, i, cars, trails, state["t"], state.get("seen"), values(plan, who, [dict(q, x=c["x"], y=c["y"], th=c["th"]) for q, c in zip(now, cars)], i, mode, off_s))
        paint.glass(out, 330, 638, 620, 34, paint.NIGHT, 0.75)
        plate(out, i, 338, 642)
        used = 0
        if len(now) > 1 and any(q["laps"] > 0.02 for q in now):
            place, behind = place_of(now, i)
            used = 14 + write(out, "%d. of %d%s" % (place, len(now), "   +%.1f s" % behind if place > 1 else ""), 940, 646, 17, paint.YELLOW, True, right=True)
        write(out, called(who)[i], 384, 646, 17, paint.TEXT, True, room=540 - used)
        for (name, _), b in zip(VIEWS, self.b_view):
            b.draw(out, self.at, name == self.view)
        for k, b in enumerate(self.b_car):
            b.draw(out, self.at, k == i)
        self.b_world.draw(out, self.at)
        if note:
            paint.glass(out, 330, 598, 620, 34, paint.NIGHT, 0.75)
            write(out, note, 640, 606, 17, paint.TEXT, True, middle=True, room=600)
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
        self.rows = [["Board", [q for q, _ in BOARDS], 0], ["Way round", list(WAYS), 0], ["Cars", ["Ghosts", "Race"], 0], ["Light", list(LIGHTS), 0], ["Signs", [q for q, _ in SIGNS], 0], ["On the road", [q for q, _ in THINGS], 0],
                     *(["Car %d" % (i + 1), [q.name for q in self.can], self.first[i]] for i in range(game.MOST))]
        self.on, self.done, self.spots, self.sheet, self.shown, self.at = 0, None, [], None, None, (-1, -1)
        self.go = paint.Button("START", 738, 546, 518, 58, paint.YELLOW, 32)
        self.b_world, self.stage, self.stages = paint.Button("", 40, 562, 250, 32, size=16), None, {}

    def preset(self, words):
        """The simulator has a button for each of these: the first page opens with that choice made. race, night, the words of THINGS, slow, guest, phone"""
        rows = {"race": (CARS, 1), "night": (LIGHT, 1)} | {q: (SIGN, i) for i, (_, q) in enumerate(SIGNS) if q} | {q: (THING, i) for i, (_, q) in enumerate(THINGS) if q}
        names = [q.name for q in self.can]
        for q in words:
            if q in rows:
                row, at = rows[q]
                self.change(row, at - self.rows[row][2])
                self.on = row
                if row in (SIGN, THING) and "race" not in words:       # one car
                    self.rows[CAR + 1][2] = 0
            else:
                name = dict(slow=SLOW, guest=GUEST.name, phone=PHONE)[q]
                if name not in names:
                    continue
                if q == "slow":                        # it starts in front, the usual driver comes from behind
                    self.rows[CAR + 1][2], self.rows[CAR][2], self.on = self.rows[CAR][2], names.index(name), CAR
                else:
                    self.rows[CAR + 1][2], self.on = names.index(name), CAR + 1
        return self

    def take(self, plan, who):
        """The page shows this choice: that of the last game"""
        at = [i for i, (_, q) in enumerate(BOARDS) if q["shape"] == plan.shape and q.get("number", plan.number) == plan.number]
        kinds = plan.what.split("+")
        signs = "+".join(q for q in ("signs", "road") if q in kinds)
        for row, i in ((BOARD, at[0] if at else 0), (WAY, int(plan.reverse)), (CARS, int(plan.race)), (LIGHT, plan.night * (1 if plan.night_eyes else 2)), (SIGN, [q for _, q in SIGNS].index(signs)),
                       (THING, next((i for i, (_, q) in enumerate(THINGS) if q and q in kinds), 0))):
            self.rows[row][2] = i
        for i, row in enumerate(self.rows[CAR:]):
            row[2] = next((k for k, d in enumerate(self.can) if i < len(who) and d.name == who[i].name), 0)
        return self

    def plan(self):
        b, way, race, night, signs, thing = (q[2] for q in self.rows[:CAR])
        what = THINGS[thing][1] if THINGS[thing][1] == "qr" else "+".join(q for q in (SIGNS[signs][1], THINGS[thing][1]) if q)
        who = [self.can[q[2]] for q in self.rows[CAR:] if q[2] > 0]
        return game.Plan(**BOARDS[b][1], reverse=way == 1, race=race == 1, night=night > 0, night_eyes=night != 2, what=what, cars=max(len(who), 1)), who

    def look(self):
        """The 3D world of the board that is chosen now, or None while it is not ready yet"""
        plan, who = self.plan()
        if plan.empty or not stage.ready() or not stage.world3d.prepare() or "broken" in stage.world3d._state:
            return None
        key = plan.shape, plan.number, plan.reverse, plan.night, plan.what if plan.shown else ""
        if key not in self.stages:
            side, free = (W - CUT) // 2, 76 if plan.shown else 0
            while len(self.stages) > 3:
                self.stages.pop(next(iter(self.stages)))
            self.stages[key] = stage.Stage(plan, panels=((0, 0, side + free, H), (W - side - free, 0, W, H), (0, 0, W, 20 + free), (side, H - 80 - free, side + 440, H), (0, H - free - 1, W, H)))
        self.stage = self.stages[key]
        self.stage.plan, self.stage.things = plan, plan.things()
        return self.stage

    def change(self, row, by):
        q, was, signs = self.rows[row], self.rows[THING][2], self.rows[SIGN][2]
        q[2] = (q[2] + by) % len(q[1])
        names = [d.name for d in self.can]
        if row == SIGN and OBEYS in names and bool(signs) != bool(q[2]):       # signs need a driver that knows them
            for car in self.rows[CAR:]:
                if q[2] and re.fullmatch(r"Race Car \d+", names[car[2]]):
                    car[2] = names.index(OBEYS)
                elif not q[2] and names[car[2]] == OBEYS:
                    car[2] = self.first[0]
        if row == THING:                               # Race Cars need a road, QR Bridges needs cards: the drivers change with it
            bridges = next((i for i, d in enumerate(self.can) if d.name == BRIDGES), 0)
            if THINGS[q[2]][1] == "qr" or THINGS[was][1] == "qr":
                for car, usual in zip(self.rows[CAR:], self.first):
                    car[2] = usual if THINGS[q[2]][1] != "qr" else bridges if car is self.rows[CAR] else 0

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
        elif k in (ord("v"), ord("V")) and self.stage:
            self.stage.other_place()
        return k not in (ord("q"), ord("Q"), 27)

    def mouse(self, event, x, y, *_):
        self.at = x, y
        if self.stage and self.b_world.hit(event, x, y):
            self.stage.other_place()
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
        out, self.spots = page("menu")[0].copy(), []
        plan, who = self.plan()
        if self.shown != (self.rows[BOARD][2], plan.reverse, plan.empty):
            self.sheet, self.shown = Sheet(plan, 690, 482, 24, 122), (self.rows[BOARD][2], plan.reverse, plan.empty)
        self.sheet.plan, self.stage = plan, None
        world = self.look()
        if world:
            x, y, w, h = PREVIEW
            img = world.above(world.grid(max(len(who), 1)), None, time.perf_counter())
            paint.sheet(out, x, y, w, h, lift=5)
            out[y:y + h, x:x + w] = cv2.resize(img[:, (W - CUT) // 2:(W + CUT) // 2], (w, h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), paint.WHITE, 2)
            self.b_world.words = "WORLD: " + world.name
            self.b_world.draw(out, self.at)
        else:
            self.sheet.draw(out)
        x, y, end = 738, 122, W - 24
        for i, (name, choices, at) in enumerate(self.rows):
            y += 8 if i == CAR else 0
            here, car, nobody = i == self.on, i >= CAR, i >= CAR and at == 0
            paint.sheet(out, x, y, end - x, 37, paint.EDGE if here else paint.PAPER, 3)
            if here:                                   # a thick frame, not only another colour
                cv2.rectangle(out, (x, y), (end - 1, y + 36), paint.BLUE, 3)
            if car:
                plate(out, i - CAR, x + 18, y + 5)
            write(out, "drives" if car else name, x + (66 if car else 18), y + 9, 17, paint.PALE if nobody else paint.SOFT, True, room=160)
            write(out, choices[at], 1087, y + 7, 20, paint.PALE if nobody else paint.TEXT, True, middle=True, room=276)
            for u, by in ((932, -1), (end - 18, 1)):
                cv2.fillConvexPoly(out, np.int32([(u + 6 * by, y + 18), (u - 6 * by, y + 9), (u - 6 * by, y + 27)]), paint.BLUE, cv2.LINE_AA)
            self.spots += [((x, y, 1087, y + 37), i, -1), ((1087, y, end, y + 37), i, 1)]
            y += 41
        b = self.go
        b.on, b.words = bool(who), "START" if who else "CHOOSE A DRIVER"
        b.draw(out, self.at)
        self.spots.append(((b.x, b.y, b.x + b.w, b.y + b.h), None, 0))
        hint = "Ghosts drive through each other: that compares programs." if not plan.race else "A race: they start one behind the other, see each other and can crash. A slow car as car 1 has to be overtaken."
        if plan.empty:
            hint = "Every card says where the next one is. A Race Car needs a road, so here QR Bridges drives, or you."
        if plan.objects:
            hint = "A cone stands on the road, and a person walks across it. The car drives past the cone and stands for the person (Race Car 26 or newer)."
        paint.glass(out, 24, 616, W - 48, 58, paint.NIGHT, 0.55)
        write(out, hint, 40, 621, 18, paint.TEXT, room=W - 80)
        if any(d.name == PHONE for d in who):
            write(out, "A phone: its window shows a QR code. Scan it, phone and PC in the same WiFi, and drive with your thumbs.", 40, 646, 17, paint.SOFT, room=W - 80)
        elif any(d.name == HANDS for d in who):
            write(out, "Your hands: click on its window and press C, this PC's camera goes on. Hold both hands still for 2 seconds, then drive.", 40, 646, 17, paint.SOFT, room=W - 80)
        elif GUEST in who:
            write(out, "Another PC: it joins the hotspot of this PC, then its program starts as at the real car. See README.", 40, 646, 17, paint.SOFT, room=W - 80)
        return out


class Window:
    """The window of this program: a picture, and under it the keys as buttons"""
    strip, at, clicked, do = None, (-1, -1), None, None

    @classmethod
    def use(cls, strip, do):
        """do(event, x, y) gets the mouse over the picture"""
        cls.strip, cls.do, cls.clicked = strip, staticmethod(do), None
        cv2.setMouseCallback(TITLE, cls.mouse)

    @classmethod
    def mouse(cls, event, x, y, *_):
        cls.at, k = (x, y), cls.strip.hit(event, x, y)
        cls.clicked = cls.clicked if k is None else k
        if y < H:
            cls.do(event, x, y)

    @classmethod
    def show(cls, img):
        cv2.imshow(TITLE, cls.strip.under(img, cls.at))

    @classmethod
    def key(cls, ms):
        """The key that was pressed or clicked, or -1"""
        k = cv2.waitKeyEx(ms)
        if k == -1 and cls.clicked is not None:
            k = cls.clicked
        cls.clicked = None
        return k


def closed():
    return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1


def choose(can, words=(), last=None):
    """The first page. words: what is already chosen on it. last: (plan, drivers) of the game before. Returns (plan, drivers, the world around the board), or None = quit"""
    menu = Menu(can).take(*last) if last else Menu(can).preset(words)
    Window.use(PICKS, menu.mouse)
    while True:
        Window.show(menu.draw())
        if not menu.key(Window.key(30)) or closed():
            return None
        if menu.done:
            return (*menu.plan(), menu.stage.name if menu.stage else None)


def write_down(plan, who, i, q):
    """One line for every measured run, in results.csv: so versions can be compared later"""
    name = "QR cards" if plan.empty else next((n for n, b in BOARDS if b.get("shape") == plan.shape and b.get("number", plan.number) == plan.number), "%s %d" % (Path(plan.shape).name, plan.number)) + (", other way" if plan.reverse else "")
    file = HERE / "results.csv"
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        table = csv.writer(f)
        if new:
            table.writerow(FIELDS)
        table.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, "race" if plan.race else "ghosts", "night" if plan.night else "day", " and ".join(n for kind in plan.what.split("+") for n, q in (*SIGNS[1:3], *THINGS[1:]) if q == kind) or "Nothing", i + 1, who[i].name,
                        "%.2f" % q["laps60"], "%.2f" % q["best"] if q["best"] else "", q["outs"], q["hits"], q["obeyed"], q["missed"], q["passed"]])


def world_of(plan, place=None):
    """The 3D world for the game, or None: then the board is flat"""
    if not stage.ready():
        return None
    try:
        return stage.Stage(plan, place, PANELS_SIGNS if plan.shown else PANELS)
    except Exception as e:                             # a race on a flat board is better than no race
        print("No 3D world: %r" % e, file=sys.stderr)
        return None


class Starter:
    """W and G reach the programs only when every one of them has a picture: before that they do not listen, and one had to press twice.
    whole: the simulator's START was pressed, so the warm-up begins by itself, and the race after it"""

    def __init__(self, who, whole=False):
        self.cars, self.wish, self.race, self.since, self.stood, self.done = [i for i, d in enumerate(who) if hidden(d)], "w" if whole else "", whole, None, {}, None

    def ask(self, key):
        self.wish, self.race = key, False

    def stop(self):
        self.wish, self.race = "", False

    def go(self, state, now):
        """The key that goes to the programs now, or "" """
        there = bool(state) and state["ready"] and all(state["watched"][i] for i in self.cars)
        self.since = (now if self.since is None else self.since) if there else None
        if self.wish and there and now - self.since > READY_S:
            key, self.wish = self.wish, ""
            return key
        if self.race and not self.wish and state and self.cars:                       # the warm-up is on
            for i in self.cars:
                q = state["cars"][i]
                self.stood[i] = (now if self.stood.get(i) is None else self.stood[i]) if q["laps"] > 0.9 and not q["moving"] else None
            ready = [i for i in self.cars if self.stood[i] is not None and now - self.stood[i] > STANDS_S]
            self.done = now if self.done is None and ready else self.done
            if ready and (len(ready) == len(self.cars) or now - self.done > LATE_S):
                self.race = False
                return "g"
        return ""


def play(plan, who, place=None, plan_of_keys=None, whole=False):
    """One game. Returns True = back to the first page. place: the world around the board. plan_of_keys: [(second, key), ...] for tests. whole: warm-up and race begin by themselves"""
    world, smooth, mode, off = world_of(plan, place), stage.Smooth(), "READY", [None] * len(who)
    look, starter = Look(len(who), world), Starter(who, whole)
    if whole:
        look.go(next((i for i, d in enumerate(who) if d.name != SLOW), 0))
    Window.use(KEYS, look.mouse)
    table, sheet = Table(plan, who), Sheet(plan, W - SIDE - 28, H - FOOT - 124, 20, 72)
    trails, noted, note, todo, begun = [deque(maxlen=40) for _ in who], [False] * len(who), "", list(plan_of_keys or ()), time.perf_counter()
    try:
        while True:
            begin = time.perf_counter()
            state = table.news(look.me if look.view == "camera" else None)
            if state:
                smooth.add(state, begin)
                for i, q in enumerate(state["cars"]):
                    off[i] = None if not q["out"] else off[i] or begin
                    if not trails[i] or math.hypot(q["x"] - trails[i][-1][0], q["y"] - trails[i][-1][1]) > 12:
                        trails[i].clear()
                    if not trails[i] or math.hypot(q["x"] - trails[i][-1][0], q["y"] - trails[i][-1][1]) > 0.7:
                        trails[i].append((q["x"], q["y"]))
                    if q["laps60"] is not None and not noted[i]:
                        write_down(plan, who, i, q)
                    noted[i] = q["laps60"] is not None
                if state["broken"] or state["trouble"]:
                    note = trouble_of(state)
                elif not state["ready"]:
                    note = "The cameras are starting..."
                elif note.startswith("The cameras"):
                    note = "Press G: they look for the first card." if plan.empty else "The cars are ready. W: all learn the road. G: race."
                elif all(noted):
                    order = sorted(range(len(who)), key=lambda i: -state["cars"][i]["laps60"])
                    note = "60 seconds: " + "    ".join("%d. %s %.2f laps" % (k + 1, "car %d" % (i + 1), state["cars"][i]["laps60"]) for k, i in enumerate(order))
            cars = smooth.cars(begin) if state else []
            flat = not cars or world is None or world.scene is None or "broken" in stage.world3d._state
            if cars and world and look.view != "above":
                img = look.draw(plan, who, state, cars, trails, note, mode, begin - (off[look.me] or begin))
            else:
                img = show_game(plan, who, sheet, state, trails, note, None if flat else (world, cars))
                look.find_spots(cars)
            Window.show(img)
            key = Window.key(max(int(1000 * (FRAME_S - time.perf_counter() + begin)), 1)) & 0xFF
            if todo and time.perf_counter() - begun > todo[0][0]:
                key = ord(todo.pop(0)[1])
            if closed() or key in (ord("q"), ord("Q"), 27):
                return False
            if key in (ord("m"), ord("M")):
                return True
            if key in (ord("w"), ord("W"), ord("g"), ord("G")):
                starter.ask(chr(key).lower())
                note = "The programs are starting. The cars go by themselves in a moment."
            begins = starter.go(state, begin)
            key = ord(begins) if begins else key
            if key in (ord("w"), ord("g")) and not starter.wish:
                table.tell("run")
                table.press("w" if key in (ord("w"), ord("W")) else "g")
                mode = "WARM-UP" if key in (ord("w"), ord("W")) else "RACE"
                note = "All cars: warm-up lap%s." % (", then the race" if starter.race else "") if key == ord("w") else "All cars: race."
            elif key == 32:
                starter.stop()
                table.press(" ")
                mode, note = "READY", "All cars: stop."
            elif key in (ord("h"), ord("H")):
                starter.stop()
                table.press(" ")
                table.tell("home")
                note = "All cars are back at the start."
            else:
                look.key(key)
    finally:
        if not closed():                               # its X was pressed: a window that is gone has no mouse, and OpenCV would end the program with a mistake
            Window.use(KEYS, lambda *_: None)
            Window.show(show_game(plan, who, sheet, table.state, trails, "The programs save their drives..."))
            cv2.waitKey(1)
        table.close()


def from_words(words, can):
    """The plan of a start without the first page: ghosts or race, night or dark, signs or road or objects or qr, shape=.., number=.., seed=.., numbers of versions, slow, manual, hands, phone, obeys, bridges, guest"""
    plan, who = game.Plan(), []
    for q in words:
        if q in ("race", "ghosts", "day", "night"):
            plan.race, plan.night = q == "race" or plan.race and q != "ghosts", q == "night" or plan.night and q != "day"
        elif q == "dark":
            plan.night, plan.night_eyes = True, False
        elif q in ("signs", "road", "objects", "qr"):
            plan.what = q if q == "qr" or not plan.what else plan.what + "+" + q
        elif q == "reverse":
            plan.reverse = True
        elif q == "car":                               # the newest one
            who.append(can[0])
        elif "=" in q:
            name, value = q.split("=", 1)
            setattr(plan, name, value if name == "shape" else int(value))
        else:
            name = dict(manual="You, with the arrow keys", hands=HANDS, phone=PHONE, obeys="Race Car that obeys signs", bridges=BRIDGES, slow=SLOW, guest=GUEST.name).get(q, "Race Car " + q)
            who.append(next((d for d in can if d.name == name), None))
            if who[-1] is None:
                sys.exit("There is no %s. There are: %s" % (name, ", ".join(d.name for d in can)))
    if not 1 <= len(who) <= game.MOST:
        sys.exit("One to %d cars." % game.MOST)
    plan.cars = len(who)
    return plan, who


def main():
    ctypes.windll.winmm.timeBeginPeriod(1)             # Windows else waits in steps of 16 ms, and the picture is not smooth
    global BOARDS
    BOARDS, can = maps_of_the_simulator(), drivers()
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    Window.strip = PICKS
    Window.show(page("menu")[0])
    cv2.moveWindow(TITLE, 0, 0)
    if stage.ready():
        stage.world3d.begin()                          # the 3D world is read while the first page is already there
    words = sys.argv[1:]
    whole, words = "whole" in words, [q for q in words if q != "whole"]
    place = next((q[6:] for q in words if q.startswith("world=")), None)
    menu, words = words[:1] == ["menu"], [q for q in words if q != "menu" and not q.startswith("world=")]
    last = from_words(words, can) if any("=" in q for q in words) and menu else None      # the simulator's page before the start: its whole choice
    given = (*from_words(words, can), place) if words and not menu else None
    words = words if menu and not last else ()
    while True:
        chosen = given or choose(can, words, last)
        if chosen is None or not play(*chosen, whole=whole and given is not None):
            break
        last, given, words = chosen[:2], None, ()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    mp.freeze_support()
    main()
