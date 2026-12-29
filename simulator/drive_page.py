"""One map is driven in the simulator: choose who drives and which way round, then the warm-up lap, 60 seconds of race, and the result"""
import ctypes
import math
import os
import sys
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np

import boards
import detection
import direction
import options
import world3d
import ui
import virtual_page
import wheels
from worlds import WORLDS
from engine import RACE_S, Engine, standing

try:
    import winsound
except ImportError:                                                 # only Windows has it: then the start light is silent
    winsound = None

HERE = Path(__file__).resolve().parent
VIEWS = [("behind", "BEHIND"), ("camera", "CAMERA"), ("above", "ABOVE")]
SPEEDS = 1, 2, 4                                                    # times real time
WORDS = {"LEARN": "WARM-UP", "FIND": "FINDS ITS PLACE", "HOLD": "FROM MEMORY", "STOP": "READY"}      # the words of the program, for visitors
WARNINGS = {"NO LINE": "LOST", "WRONG WAY": "WRONG WAY", "BACK": "PULLS BACK"}      # one word when something happens
COUNT_S, GO_S = 0.8, 1.2                                            # the start light: so long each of the three red lamps, and so long GO
HAND_FILES = HERE.parent / "hand_steering"                          # driving with the hands in front of the laptop's camera; without this folder there are only two drivers
BIG_S = 1.5                                                         # the big warning goes away after so long: one has to see the way back to the road
TRAIL_CM = 500.0                                                    # so much of the driven way is shown
ONE = threading.Lock()
made = []                                                           # the instruments: they are drawn once, that takes a second
SKY, MISTY = 392, 70                                                # so many rows of the big camera picture are above the floor; over so many rows the floor goes over into the wall


def instruments():
    """The instruments, always the same ones. The list of maps lets them be made in the background, then no page has to wait"""
    with ONE:
        if not made:
            made.append(direction.WayHud())
            world3d.Scene(boards.all_maps()[0].board())             # the simple sky and the simple car are made with the first board
    return made[0]


def program_name():
    """The program that drives by itself. Its version stands in its file, not on the screen"""
    return "RACE CAR"


def camera_colors(paper):
    """The simulated camera sees grey only. For the screen: a table that gives its greys the colour of the paper,
    and how much of the room lies over the first rows of the floor"""
    grey = np.arange(256)[:, None] / 170.0
    table = np.clip(grey * (0.35 * np.array(paper) + 0.65 * 200), 0, 255).astype(np.uint8)[None]
    much = np.repeat(np.linspace(1, 0, MISTY, dtype=np.float32)[:, None] ** 1.5, 1280, 1)
    return table, much


class Keys:
    """Which driving keys are held right now. They count only while this window is in front"""

    def __init__(self):
        self.user = ctypes.WinDLL("user32")
        self.user.GetForegroundWindow.restype = ctypes.c_void_p
        self.user.GetWindowThreadProcessId.argtypes = ctypes.c_void_p, ctypes.c_void_p
        test = os.environ.get("RACE_SIM_KEYS")                      # only for testing: a shared memory with 256 bytes, 1 = held
        self.test = shared_memory.SharedMemory(name=test) if test else None

    def held(self):
        """dict for Engine.tell: up, down, left, right. Arrows, W A S D, or both: that is chosen in the settings"""
        whose = ctypes.c_ulong()
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), ctypes.byref(whose))
        on = lambda k: bool(self.test.buf[k]) if self.test else whose.value == os.getpid() and self.user.GetAsyncKeyState(k) & 0x8000 != 0
        which = options.get("keys")
        return {way: which != "letters" and on(arrow) or which != "arrows" and on(letter) for way, arrow, letter in (("up", 0x26, 0x57), ("down", 0x28, 0x53), ("left", 0x25, 0x41), ("right", 0x27, 0x44))}


def beep(high, ms):
    """One beep of the start light, without waiting for it"""
    if winsound and options.get("beeps"):
        threading.Thread(target=lambda: winsound.Beep(high, ms), daemon=True).start()


def hand_view():
    """The file that draws the hands (folder hand_steering)"""
    if str(HAND_FILES) not in sys.path:
        sys.path.append(str(HAND_FILES))
    import hand_view
    return hand_view


def hand_camera():
    """The laptop's camera. It is not opened yet, that does switch()"""
    hand_view()
    import hand_camera
    return hand_camera.HandCamera(os.environ.get("RACE_SIM_HANDS") or 0)      # the other one is only for testing: a film


class Follow:
    """The place of the car on the screen. The news come in bursts; between them it moves on smoothly, a blink behind"""

    def __init__(self, first):
        self.q, self.t, self.real = deque([first], 600), first["t"], time.perf_counter()

    def add(self, news):
        self.q.extend(news)

    def now(self):
        """The news of this very moment, worked out from the two around it"""
        q, real = self.q, time.perf_counter()
        rate, dt, self.real = max(q[-1]["rate"], 0.2), min(real - self.real, 0.1), real
        late = q[-1]["t"] - self.t                                  # so far behind the newest: 0.07 s is good, then no gap is seen
        self.t = q[-1]["t"] - 0.07 * rate if late > 1.0 else min(self.t + dt * rate * max(0.0, min(3.0, late / (0.07 * rate))), q[-1]["t"])
        while len(q) > 2 and q[1]["t"] <= self.t:
            q.popleft()
        a, b = q[0], q[min(1, len(q) - 1)]
        f = min(max((self.t - a["t"]) / max(b["t"] - a["t"], 1e-6), 0.0), 1.0)
        out = dict(b if f > 0.5 else a)
        if math.hypot(b["x"] - a["x"], b["y"] - a["y"]) < 8.0:      # else a hand has moved it
            out.update({k: a[k] + f * (b[k] - a[k]) for k in ("x", "y", "v", "k", "steer", "throttle")}, th=a["th"] + f * math.remainder(b["th"] - a["th"], 2 * math.pi))
        return out

# What can be added to the road: every row is a switch with its choices and the words that the Virtual Car understands (from_words in virtual_car.py). All of them can be on together
MORE = (("OTHER CARS", (("NONE", ()), ("A SLOW CAR", ("slow",)), ("ONE MORE", ("car",)), ("TWO MORE", ("car", "car")), ("THREE MORE", ("car", "car", "car")), ("ANOTHER PC (WIFI)", ("guest",)), ("A PHONE (QR CODE)", ("phone",)))),
        ("THEY", (("RACE", ("race",)), ("ARE GHOSTS", ("ghosts",)))),
        ("SIGNS", (("NONE", ()), ("STOP, LIGHT", ("signs",)), ("SPEED, PEOPLE, BUMP", ("road",)), ("ALL", ("signs", "road")))),
        ("CONE AND PERSON", (("NO", ()), ("YES", ("objects",)))),
        ("LIGHT", (("DAY", ()), ("NIGHT, NIGHT EYES", ("night",)), ("NIGHT, WITHOUT", ("dark",)))))
MORE_KEYS = "67890"
added = [0] * len(MORE)                                             # what is chosen there. It stays while the program is open
SMALL_MAP = 1142, 136, 112                                          # middle and radius of the round map (hud.py)


class Page:
    def __init__(self, app, board, who="program", reverse=False):
        self.app, self.map, self.who, self.reverse = app, boards.find(board), who, reverse
        self.view, self.speed, self.pause, self.keys, self.early = 0, 1, False, Keys(), []
        self.name, self.engine, self.scene, self.step, self.wheel, self.go = program_name(), None, None, "loading", None, 0
        self.look, self.green = detection.Look(), 0.0
        self.word = ""                                                # the word of the instruments while the mirror takes its place
        self.cam, self.free, self.beeps = None, False, 0            # the laptop's camera; do the hands drive (the hand was in N once)?; so many beeps were given
        self.hands, self.who = who == "hands", "you" if who == "hands" else who
        self.drivers = [("program", "BY ITSELF"), ("you", "YOU: KEYS")] + [("hands", "YOU: HANDS")] * (HAND_FILES / "hand_view.py").exists()
        x, y, w = 28, 96, 480
        wide = 441 // len(self.drivers) - 9
        self.b_who = [ui.Button(words, x + 24 + (wide + 9) * i, y + 176, wide, 52, ui.BLUE, 16) for i, (_, words) in enumerate(self.drivers)]
        self.b_way = [ui.Button("CLOCKWISE", x + 24, y + 276, 212, 52, ui.BLUE, 17), ui.Button("ANTI-CLOCKWISE", x + 244, y + 276, 212, 52, ui.BLUE, 17)]
        self.b_more = [ui.Button("", 896, 148 + 46 * i, 332, 38, ui.BLUE, 16) for i in range(len(MORE))] if virtual_page.there() else []
        self.b_all = ui.Button("ALL CHOICES, OTHER VERSIONS", 896, 382, 332, 30, size=14)
        self.b_start = ui.Button("START", x + 24, y + 364, w - 48, 84, ui.YELLOW, 42)
        self.b_world = ui.Button("", x + 24, y + 466, 268, 40, size=17)
        self.b_back = ui.Button("OTHER MAP", x + 300, y + 466, 156, 40, size=17)
        self.b_view = [ui.Button(words, 330 + 98 * i, 680, 92, 28, ui.BLUE, 15) for i, (_, words) in enumerate(VIEWS)]
        self.b_speed = [ui.Button("%dx" % s, 642 + 50 * i, 680, 44, 28, size=15) for i, s in enumerate(SPEEDS)]
        self.b_pause = ui.Button("PAUSE", 808, 680, 80, 28, size=15)
        self.b_out = ui.Button("EXIT", 894, 680, 56, 28, size=15)
        self.b_end = [ui.Button("AGAIN", 330, 560, 200, 64, ui.YELLOW, 28), ui.Button("CHANGE", 540, 560, 200, 64, ui.BLUE, 28), ui.Button("OTHER MAP", 750, 560, 200, 64, ui.BLUE, 28)]

    # ---- the simulator behind the page
    def new_world(self):
        """Everything new for the choice of driver and direction; the simulator gets ready while the visitor still looks around"""
        if self.engine is not None:
            self.engine.close()
        self.board = self.map.board(self.reverse)
        self.scene, self.engine = world3d.Scene(self.board), Engine(self.map, self.reverse, self.who)
        self.tint, self.much = camera_colors(self.board.paper)
        x, y, th = self.board.start
        c, s = math.cos(th), math.sin(th)
        first = standing("loading", x - 1.9 * c, y - 1.9 * s, th)
        self.last, self.follow, self.seen, self.trail = first, Follow(first), None, []
        self.ready, self.pause, self.result, self.go, self.off_t = False, False, None, 0, None
        self.step = "choose"

    def listen(self):
        """What the simulator tells"""
        news = self.engine.news() if self.engine is not None else []
        for q in news:
            if q["phase"] == "ready" and not self.ready:
                self.ready, self.last, self.follow = True, q, Follow(q)
            elif q["phase"] == "drive":
                if q["hand"] or self.trail and math.hypot(q["x"] - self.trail[-1][0], q["y"] - self.trail[-1][1]) > 8.0:
                    self.trail = []
                if not self.trail or math.hypot(q["x"] - self.trail[-1][0], q["y"] - self.trail[-1][1]) > 0.7:
                    self.trail.append((q["x"], q["y"]))
                self.last = q
            elif q["phase"] in ("done", "error"):
                self.finish(q)
                return
        self.follow.add([q for q in news if q["phase"] == "drive"])
        self.trail = self.trail[-int(TRAIL_CM / 0.7):]
        self.seen = self.engine.seen() or self.seen if self.engine is not None else self.seen
        if self.engine is not None and not self.engine.alive():
            self.finish(dict(phase="error", error="its process has ended"))

    def finish(self, q):
        """The race is over, or something went wrong"""
        if self.cam:
            self.cam.on = False                                     # the laptop's camera is on only while it is needed
        self.engine.close()
        self.engine, self.step, self.result = None, "result", q
        if q["phase"] == "done" and q["warm"] is not None:
            t = [0.0] + list(q["lap_t"])
            q["best"] = min((b - a for a, b in zip(t, t[1:])), default=None)
            q["before"] = boards.add_result(self.map.key, q["laps"], q["best"], self.driver_name(), self.reverse)

    def tell(self):
        """The wishes of the visitor for the simulator"""
        if self.engine is None or self.step != "drive":
            return
        held = self.keys.held() if self.who == "you" else {}
        if self.hands:
            return self.tell_hands(held)
        if self.wheel is not None:                                  # the mouse drives: button held = forwards, the place of the mouse = the steering wheel
            held = dict(up=self.wheel[1] > 0, down=self.wheel[1] < 0, left=False, right=False)
        self.engine.tell(go=True, speed=self.speed, pause=self.pause, wheel=self.wheel and self.wheel[0], **held)

    def tell_hands(self, held):
        """The hands drive while both are seen, and only after the stick hand was in N once. A key always wins"""
        order = self.cam.order(time.perf_counter()) if self.cam and not any(held.values()) else None
        self.free = order is not None and (self.free or order[2])
        if self.cam:
            self.cam.locked = not self.free
        wheel = None
        if self.free:
            turn, gear = order[:2]
            wheel, held = -turn, dict(up=gear > 0, down=gear < 0, left=False, right=False)
            if gear:
                self.engine.tell(gear=max(gear, 1))                 # R goes back with the slowest gear
        self.engine.tell(go=True, speed=1, pause=self.pause, wheel=wheel, **held)

    # ---- the picture
    def draw(self):
        if self.step == "loading":                                  # first a picture, then the work
            self.step = "build"
            img = ui.floor().copy()
            ui.italic(img, self.map.name.upper(), 640, 350, 54, align="center")
            ui.text(img, "THE ROAD IS BEING BUILT", 640, 400, 22, ui.SOFT, 500, "center")
            ui.tag(img, "SIMULATION")
            return img
        if self.step == "build":
            self.hud = instruments()
            self.new_world()
            for k in self.early:                                    # keys pressed meanwhile
                self.key(k)
        self.listen()
        self.tell()
        q = self.follow.now()
        img = self.hud.draw(self.world(q), self.values(q)) if self.step in ("count", "drive") else cv2.resize(self.world(q), (1280, 720))
        {"choose": self.draw_choice, "learn": self.draw_learn, "count": self.draw_count, "drive": self.draw_drive, "result": self.draw_result}[self.step](img)
        return img

    def world(self, q):
        """The board and the car, from behind, from above, or what the car's own camera sees"""
        view = VIEWS[self.view][0] if self.step == "drive" else "behind"
        if view == "camera" and self.seen is not None:
            img = cv2.LUT(cv2.resize(self.seen["img"], (1280, 720), interpolation=cv2.INTER_LINEAR), self.tint)
            room = self.scene.sky(q["x"], q["y"], q["th"], SKY + MISTY)      # the simulated camera sees no walls: up there comes the room of the view from behind
            img[:SKY] = room[:SKY]
            far = img[SKY:SKY + MISTY]
            far[:] = cv2.blendLinear(np.ascontiguousarray(room[SKY:]), np.ascontiguousarray(far), self.much, 1 - self.much)
            return wheels.draw(self.look.draw(img, self.seen), q.get("k"), q.get("steer"))      # what the program has found in it, its path, and the front wheels as they stand just now
        seen = self.seen or {}
        plan = seen["whole"] if view == "above" and seen.get("whole") is not None else seen.get("plan")
        if plan is not None:
            plan = np.vstack([plan, plan[:1]])[:, :2] if seen["closed"] else plan[:, :2]
        car = dict(x=q["x"], y=q["y"], th=q["th"], steer=q["steer"], v=q["v"], back=q["v"] < -0.5 or q["throttle"] < -0.05)
        return self.scene.draw(car, "above" if view == "above" else "behind", np.array(self.trail) if len(self.trail) > 1 else None, plan, q["start"] or self.board.start)

    def values(self, q):
        """Everything for the instruments over the picture"""
        t, s = [0.0] + list(q["lap_t"]), self.seen or {}
        laps = [b - a for a, b in zip(t, t[1:])]
        c, d = math.cos(q["th"]), math.sin(q["th"])
        i = dict(
            word=WORDS.get(q["word"], q["word"]) if self.step == "drive" else "READY", v=abs(q["v"]), throttle=q["throttle"], steer=q["steer"], gear=q["gear"] or None,
            laps=max(q["laps"], 0.0), last=laps[-1] if laps else None, best=min(laps, default=None),
            time=q["t"], left=RACE_S if self.who == "you" and q["left"] is None else q["left"],
            car=(q["x"] + 1.9 * c, q["y"] + 1.9 * d, q["th"]), start=q["start"] or self.board.start, trail=np.array(self.trail) if len(self.trail) > 1 else None,
            source="SIMULATION", flag=VIEWS[self.view][0] == "camera")                   # in the other views the board has its own flag
        if q["left"] is not None:                                      # the bar at the top: the laps so far and those that fit into the time left, with the lap time that the program has calculated
            lap = s.get("plan_s") if self.who == "program" else min(laps, default=None)
            lap = lap if lap and math.isfinite(lap) and lap > 1.0 else self.board.lap / 45.0
            i.update(goal=max(q["laps"], 0.0) + q["left"] / lap, share=1.0 - q["left"] / RACE_S)
        if self.step == "drive" and self.last["rate"] < 0.85 * self.speed and self.last["t"] > 2 and not self.pause:
            i["note"] = "this laptop manages %.1fx" % self.last["rate"] if self.speed > 1 else "the laptop is busy: simulated time runs at %.1fx" % self.last["rate"]
        if self.who == "you":
            i.update(mid=self.board.mid, edges=[self.board.left, self.board.right], closed=True)
        else:
            i.update(mid=s.get("mid"), edges=s.get("edges") or [], closed=s.get("closed", False), plan=None if s.get("plan") is None else s["plan"][:, :2])
        if self.hands and self.cam and self.cam.on and self.step == "drive":      # the big wheel and the boxes of the gears show these
            for k in ("v", "throttle", "steer", "gear"):
                i.pop(k)
        wrong = None
        if self.step == "drive" and not self.pause:
            wrong = "PUT BACK" if q["hand"] else "OFF THE ROAD" if q["off"] else WARNINGS.get(q["word"])
            i["word"] = wrong or i["word"]
        self.off_t = None if wrong is None else q["t"] if self.off_t is None else self.off_t
        if wrong and q["t"] - self.off_t < BIG_S:
            i["warning"] = wrong
        self.word = ""
        if self.hands and self.cam and self.step == "drive" and hand_view().mirrored(self.cam):      # the mirror lies where the word and the note are: hand_view writes one of them below the mirror
            note, word = i.pop("note", None), i["word"]
            self.word, i["word"] = "" if "warning" in i else wrong or note or word, ""      # a big warning stands there already
        return i

    def draw_choice(self, img):
        ui.tag(img, "SIMULATION")
        ui.sheet(img, 28, 96, 480, 528, lift=7)
        ui.stripe(img, 28, 99, 479)
        ui.italic(img, self.map.name.upper(), 52, 152, 38 if len(self.map.name) < 15 else 26)
        best = boards.results().get(self.map.key)
        ui.text(img, "one lap %.1f m" % (self.board.lap / 100), 54, 186, 17, ui.SOFT, 500)
        if best:
            ui.text(img, "best here %.2f laps, %s" % (best["laps"], best["who"]), 54, 209, 17, ui.SOFT, 500)
        if self.map.key in boards.TOO_TIGHT:
            ui.text(img, "!  Some bends are too tight. Can you do it?", 54, 233, 17, ui.ALERT, 650)
        ui.text(img, "WHO DRIVES?   " + "  ".join(str(k + 1) for k in range(len(self.drivers))), 54, 260, 17, ui.BLUE, 650)
        ui.text(img, "WHICH WAY ROUND?   4", 54, 360, 17, ui.BLUE, 650)
        for i, b in enumerate(self.b_who):
            b.draw(img, self.app.at, self.drivers[i][0] == self.driver())
        for i, b in enumerate(self.b_way):
            b.draw(img, self.app.at, self.reverse == bool(i))
        if self.reverse and self.who == "program":
            ui.text(img, "!  This way is harder: the real car pulls to the right.", 54, 447, 16, ui.ALERT, 600)
        self.b_start.draw(img, self.app.at)
        self.b_world.words = "5  WORLD: %s" % WORLDS[self.map.world]["name"]
        self.b_world.draw(img, self.app.at)
        self.b_back.draw(img, self.app.at)
        if self.b_more:
            ui.sheet(img, 872, 96, 380, 346, lift=7)
            ui.stripe(img, 872, 99, 379)
            ui.text(img, "ADD TO THE ROAD   " + "  ".join(MORE_KEYS), 896, 134, 17, ui.BLUE, 650)
            for (what, choices), i, b in zip(MORE, added, self.b_more):
                b.words = "%s:  %s" % (what, choices[i][0])
                b.draw(img, self.app.at, i > 0)
            self.b_all.draw(img, self.app.at)
            ui.text(img, "START: all of it together, on this map." if self.more() else "Click to change. All of it can be on together.", 1062, 431, 14, ui.SOFT, 500, "center")
        ui.sheet(img, 28, 636, 480, 36, lift=3)
        ui.text(img, "ENTER = start     ESC = other map" if self.who == "program" else "START = the laptop's camera goes on. Nothing is saved." if self.hands else "ENTER = start.   Drive with %s or the mouse" % self.key_words(), 268, 660, 14, ui.SOFT, 500, "center")

    def driver(self):
        return "hands" if self.hands else self.who

    def driver_name(self):
        return self.name if self.who == "program" else "YOUR HANDS" if self.hands else "YOU"

    def key_words(self):
        return {"both": "arrow keys, W A S D", "arrows": "the arrow keys", "letters": "W A S D"}[options.get("keys")]

    def draw_learn(self, img):
        """Before the start light: the camera learns the two hands"""
        hand_view().draw(img, self.cam, at_mouse=self.app.at)
        self.b_out.draw(img, self.app.at)
        if self.cam.on and self.cam.eyes.state == "FOLLOW" and time.perf_counter() - self.cam.t_seen < 0.3:
            self.step, self.go, self.beeps = "count", time.perf_counter(), 0

    def draw_light(self, img, n):
        """The start light at the top: one more red lamp each time, then all green. n = 0, 1, 2 or 3 = GO. The numbers and the word say it too, not only the colour"""
        ui.sheet(img, 452, 92, 376, 134, ui.NIGHT, 9)
        ui.chequers(img, 452, 92, 376, 8)
        for k in range(3):
            c, on = (530 + 110 * k, 163), n >= 3 or k <= n
            cv2.circle(img, c, 48, (28, 24, 22), -1, cv2.LINE_AA)
            cv2.circle(img, c, 43, (58, 52, 48) if not on else (90, 215, 60) if n >= 3 else ui.RED, -1, cv2.LINE_AA)
            cv2.circle(img, c, 43, ui.WHITE if on else (90, 84, 80), 3, cv2.LINE_AA)
            ui.italic(img, "GO!"[k] if n >= 3 else str(3 - k), c[0], c[1] + 21, 58, ui.INK if n >= 3 else ui.WHITE if on else (110, 104, 100), "center")

    def draw_count(self, img):
        """The start light: meanwhile the simulator gets ready"""
        n = int((time.perf_counter() - self.go) / COUNT_S)
        while self.beeps <= min(n, 2):
            self.beeps += 1
            beep(620, 180)
        if n >= 3 and self.ready:
            self.step, self.green = "drive", time.perf_counter()
            beep(1240, 500)
        elif n >= 3:
            ui.sheet(img, 430, 290, 420, 100, lift=7)
            ui.italic(img, "GETTING READY ...", 640, 354, 38, align="center")
        self.draw_light(img, 3 if self.step == "drive" else min(n, 2))

    def draw_drive(self, img):
        if self.hands and self.cam:
            hand_view().draw(img, self.cam, self.free, True, self.last["v"], True, self.app.at, word=self.word)
        started = time.perf_counter() - self.green > GO_S
        if not started:
            self.draw_light(img, 3)
        for i, b in enumerate(self.b_view):
            b.draw(img, self.app.at, i == self.view)
        for s, b in zip(SPEEDS, self.b_speed if not self.hands else ()):      # the hands drive in real time
            b.draw(img, self.app.at, s == self.speed)
        self.b_pause.draw(img, self.app.at, self.pause)
        self.b_out.draw(img, self.app.at)
        if self.who == "you" and not self.hands and started and self.last["left"] is None:
            ui.sheet(img, 340, 108, 600, 78, lift=5)
            ui.text(img, "DRIVE WITH " + self.key_words().upper(), 640, 140, 25, ui.TEXT, 700, "center")
            ui.text(img, "or hold the mouse button and steer with the mouse.   1 to 6 = gear", 640, 169, 15, ui.SOFT, 500, "center")
        if self.pause:
            ui.sheet(img, 440, 270, 400, 140, lift=8)
            ui.italic(img, "PAUSE", 640, 352, 76, align="center")
            ui.text(img, "SPACE = go on", 640, 390, 18, ui.SOFT, 500, "center")

    def draw_result(self, img):
        q, x, y, w = self.result, 330, 90, 620
        cv2.addWeighted(img, 0.35, ui.floor(), 0.65, 0, dst=img)
        ui.tag(img, "SIMULATION")
        ui.sheet(img, x, y, w, 440, lift=10)
        ui.chequers(img, x, y, w, 10)
        if q["phase"] == "error" or q["warm"] is None:
            ui.italic(img, "NO RACE THIS TIME", 640, 230, 46, align="center")
            if q["phase"] == "error":
                why, more = "The simulator stopped: %s" % str(q["error"])[:60], "Please try it once more."
            else:
                why = "The program did not learn this road in %d s." % q["tried"]
                more = "Some of its bends are too tight for the car." if self.map.key in boards.TOO_TIGHT else "Try it once more: every drive is a little different."
            ui.text(img, why, 640, 290, 20, ui.TEXT, 500, "center")
            ui.text(img, more, 640, 322, 20, ui.SOFT, 500, "center")
        else:
            before = q["before"]
            ui.text(img, "%s     %s" % (self.map.name.upper(), self.driver_name()), 640, 160, 22, ui.BLUE, 650, "center")
            ui.italic(img, "%.2f LAPS" % max(q["laps"], 0.0), 640, 268, 88, ui.YELLOW, "center")
            ui.text(img, "in %d seconds, in the simulator" % RACE_S, 640, 314, 22, ui.SOFT, 500, "center")
            numbers = ("BEST LAP", "%.2f s" % q["best"] if q["best"] else "-"), ("WARM-UP LAP", "%.0f s" % q["warm"] if self.who == "program" else "-"), ("LEFT THE ROAD", "%d x" % q["outs"])
            for i, (what, value) in enumerate(numbers):
                ui.text(img, what, 440 + 200 * i, 376, 16, ui.SOFT, 600, "center")
                ui.text(img, value, 440 + 200 * i, 412, 31, ui.TEXT, 700, "center")
            if before is None or q["laps"] > before["laps"]:
                ui.italic(img, "NEW BEST ON THIS MAP", 640, 486, 27, ui.BLUE, "center")
            else:
                ui.text(img, "best on this map: %.2f laps, %s" % (before["laps"], before["who"]), 640, 484, 20, ui.SOFT, 500, "center")
        for b in self.b_end:
            b.draw(img, self.app.at)
        ui.text(img, "ENTER = again     ESC = other map", 640, 656, 16, ui.TEXT, 500, "center")

    # ---- what the visitor does
    def choose(self, who=None, reverse=None):
        if who is not None:
            self.hands, who = who == "hands", "you" if who == "hands" else who
            if not self.hands:
                self.no_camera()
        who, reverse = self.who if who is None else who, self.reverse if reverse is None else reverse
        if (who, reverse) != (self.who, self.reverse):
            self.who, self.reverse = who, reverse
            self.new_world()

    def add(self, i):
        """The next choice of this switch"""
        added[i] = (added[i] + 1) % len(MORE[i][1])

    def more(self):
        """Is anything added to the road? Race or ghosts alone is nothing"""
        return bool(self.b_more) and any(added[:1] + added[2:])

    def words(self):
        """The same choice for the Virtual Car: this map, this way round, this world, this driver, and what is added"""
        others, *rest = [choices[i][1] for (_, choices), i in zip(MORE, added)]
        me = "hands" if self.hands else "manual" if self.who == "you" else "obeys" if added[2] else "car"
        cars = [*others, me] if others == ("slow",) else [me, *others]                      # the slow one starts in front
        if added[2]:                                                # with signs every race car obeys them
            cars = ["obeys" if q == "car" else q for q in cars]
        return ["whole", "world=" + WORLDS[self.map.world]["name"], "shape=" + str(self.map.file.resolve().with_suffix("")), *["reverse"] * self.reverse, *(q for more in rest for q in more), *cars]

    def virtual(self, **what):
        self.no_camera()
        self.app.go("virtual", back=("drive", dict(board=self.map.key, who=self.driver(), reverse=self.reverse)), **what)

    def no_camera(self):
        """The laptop's camera is closed"""
        if self.cam:
            self.cam.on = self.cam.alive = False
        self.cam, self.free = None, False

    def place_buttons(self):
        """With the hands the lower edge belongs to the wheel and the gears: then the buttons stand on the left, one above the other"""
        for i, b in enumerate((*self.b_view, self.b_pause, self.b_out)):
            b.x, b.y, b.w = (10, 420 + 36 * i, 92) if self.hands else ((330 + 98 * i, 680, 92) if i < 3 else (808, 680, 80) if i == 3 else (894, 680, 56))

    def other_world(self):
        """The next room for this map; the road and the race stay the same"""
        self.map.world = (self.map.world + 1) % len(WORLDS)
        self.scene.world = WORLDS[self.map.world]

    def begin(self):
        """Off it goes: with the hands the camera learns them first, then the start light"""
        if self.step == "choose" and self.more():
            return self.virtual(start=self.words())
        if self.engine is None:
            self.new_world()
        self.step, self.go, self.wheel, self.beeps, self.green, self.free = "count", time.perf_counter(), None, 0, 0.0, False
        self.place_buttons()
        if self.hands:
            self.cam, self.step, self.speed = self.cam or hand_camera(), "learn", 1
            if not self.cam.on:
                self.cam.switch()

    def key(self, k):
        if k == ui.ESC:
            self.app.go("maps", show=self.map.key)
        elif self.step in ("loading", "build"):
            self.early.append(k)
        elif self.step == "choose":
            if k in (ui.ENTER, ui.SPACE):
                self.begin()
            elif ord("1") <= k < ord("1") + len(self.drivers):
                self.choose(who=self.drivers[k - ord("1")][0])
            elif k == ord("4"):
                self.choose(reverse=not self.reverse)
            elif k == ord("5"):
                self.other_world()
            elif self.b_more and 0 < k < 128 and chr(k) in MORE_KEYS:
                self.add(MORE_KEYS.index(chr(k)))
            elif self.b_more and k in (ord("a"), ord("A")):
                self.virtual(start=["menu", *self.words()[1:]])
            elif k in (ui.LEFT, ui.RIGHT):
                names = [q for q, _ in self.drivers]
                self.choose(who=names[min(max(names.index(self.driver()) + (1 if k == ui.RIGHT else -1), 0), len(names) - 1)])
            elif k in (ui.UP, ui.DOWN):
                self.choose(reverse=k == ui.DOWN)
        elif self.step in ("learn", "drive") and self.hands and k in (ord("c"), ord("C")):
            self.cam.switch()
        elif self.step in ("learn", "drive") and self.hands and k in (ord("l"), ord("L")):
            self.cam.learn_again()
        elif self.step == "drive":
            if k == ui.SPACE:
                self.pause = not self.pause
            elif k == ord("0"):
                self.view = (self.view + 1) % len(VIEWS)
            elif self.who == "you" and ord("1") <= k <= ord("6"):
                self.engine.tell(gear=k - ord("0"))
            elif self.who == "program" and k - ord("0") in SPEEDS:
                self.speed = k - ord("0")
        elif self.step == "result" and k in (ui.ENTER, ui.SPACE):
            self.begin()

    def mouse(self, event, x, y, flags):
        if self.step == "choose":
            for (who, _), b in zip(self.drivers, self.b_who):
                if b.hit(event, x, y):
                    return self.choose(who=who)
            for i, b in enumerate(self.b_more):
                if b.hit(event, x, y):
                    return self.add(i)
            if self.b_more and self.b_all.hit(event, x, y):
                return self.virtual(start=["menu", *self.words()[1:]])
            for i, b in enumerate(self.b_way):
                if b.hit(event, x, y):
                    return self.choose(reverse=bool(i))
            if self.b_start.hit(event, x, y):
                self.begin()
            elif self.b_world.hit(event, x, y):
                self.other_world()
            elif self.b_back.hit(event, x, y):
                self.app.go("maps", show=self.map.key)
        elif self.step in ("learn", "drive") and self.hands and not self.cam.on and self.camera_button(event, x, y):
            self.cam.switch()
        elif self.step == "learn":
            if self.b_out.hit(event, x, y):
                self.app.go("maps", show=self.map.key)
        elif self.step == "drive":
            self.drive_mouse(event, x, y, flags)
        elif self.step == "result":
            if self.b_end[0].hit(event, x, y):
                self.begin()
            elif self.b_end[1].hit(event, x, y):
                self.new_world()
            elif self.b_end[2].hit(event, x, y):
                self.app.go("maps", show=self.map.key)

    def camera_button(self, event, x, y):
        x0, y0, x1, y1 = hand_view().BUTTON
        return event == cv2.EVENT_LBUTTONDOWN and x0 <= x <= x1 and y0 <= y <= y1

    def drive_mouse(self, event, x, y, flags):
        if event == cv2.EVENT_LBUTTONDOWN and math.hypot(x - SMALL_MAP[0], y - SMALL_MAP[1]) < SMALL_MAP[2]:      # the small round map opens the whole one, and closes it again
            self.view = 0 if self.view == 2 else 2
            return
        for i, b in enumerate(self.b_view):
            if b.hit(event, x, y):
                self.view = i
                return
        for s, b in zip(SPEEDS, self.b_speed if not self.hands else ()):
            if b.hit(event, x, y):
                self.speed = s
                return
        if self.b_pause.hit(event, x, y):
            self.pause = not self.pause
        elif self.b_out.hit(event, x, y):
            self.app.go("maps", show=self.map.key)
        elif self.who == "you" and not self.hands:
            press = event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
            if press or self.wheel is not None and event == cv2.EVENT_MOUSEMOVE and flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
                way = (1 if event == cv2.EVENT_LBUTTONDOWN else -1) if press else self.wheel[1]
                self.wheel = max(-1.0, min(1.0, (x - 640) / 380)), way
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) or not flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
                self.wheel = None

    def close(self):
        self.no_camera()
        if self.engine is not None:
            self.engine.close()
            self.engine = None
