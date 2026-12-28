"""One map is driven in the simulator: choose who drives and which way round, then the warm-up lap, 60 seconds of race, and the result"""
import ctypes
import math
import os
import re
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
import world3d
import ui
import wheels
from worlds import WORLDS
from engine import RACE_S, Engine, standing

HERE = Path(__file__).resolve().parent
VIEWS = [("behind", "BEHIND"), ("camera", "CAMERA"), ("above", "ABOVE")]
SPEEDS = 1, 2, 4                                                    # times real time
WORDS = {"LEARN": "WARM-UP", "FIND": "FINDS ITS PLACE", "HOLD": "FROM MEMORY", "STOP": "READY"}      # the words of the program, for visitors
WARNINGS = {"NO LINE": "LOST", "WRONG WAY": "WRONG WAY", "BACK": "PULLS BACK"}      # one word when something happens
COUNT_S = 0.7                                                       # 3 ... 2 ... 1: so long each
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
    """ "RACE CAR 12": the program in the folder, whatever version it is"""
    try:
        found = re.search(r"Race Car \d+", (HERE / "program" / "race_car.py").read_text(encoding="utf-8"))
        return found.group().upper()
    except (OSError, AttributeError):
        return "THE PROGRAM"


def camera_colors(paper):
    """The simulated camera sees grey only. For the screen: a table that gives its greys the colour of the paper,
    and how much of the room lies over the first rows of the floor"""
    grey = np.arange(256)[:, None] / 170.0
    table = np.clip(grey * (0.35 * np.array(paper) + 0.65 * 200), 0, 255).astype(np.uint8)[None]
    much = np.repeat(np.linspace(1, 0, MISTY, dtype=np.float32)[:, None] ** 1.5, 1280, 1)
    return table, much


class Keys:
    """Which arrow keys are held right now. They count only while this window is in front"""

    def __init__(self):
        self.user = ctypes.WinDLL("user32")
        self.user.GetForegroundWindow.restype = ctypes.c_void_p
        self.user.GetWindowThreadProcessId.argtypes = ctypes.c_void_p, ctypes.c_void_p
        test = os.environ.get("RACE_SIM_KEYS")                      # only for testing: a shared memory with 256 bytes, 1 = held
        self.test = shared_memory.SharedMemory(name=test) if test else None

    def held(self):
        """dict for Engine.tell: up, down, left, right"""
        whose = ctypes.c_ulong()
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), ctypes.byref(whose))
        on = lambda k: bool(self.test.buf[k]) if self.test else whose.value == os.getpid() and self.user.GetAsyncKeyState(k) & 0x8000 != 0
        return dict(up=on(0x26), down=on(0x28), left=on(0x25), right=on(0x27))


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


class Page:
    def __init__(self, app, board, who="program", reverse=False):
        self.app, self.map, self.who, self.reverse = app, boards.find(board), who, reverse
        self.view, self.speed, self.pause, self.keys, self.early = 0, 1, False, Keys(), []
        self.name, self.engine, self.scene, self.step, self.wheel, self.go = program_name(), None, None, "loading", None, 0
        self.look = detection.Look()
        x, y, w = 28, 96, 480
        self.b_who = [ui.Button(self.name, x + 24, y + 176, 212, 52, ui.BLUE, 20), ui.Button("YOU", x + 244, y + 176, 212, 52, ui.BLUE, 20)]
        self.b_way = [ui.Button("CLOCKWISE", x + 24, y + 276, 212, 52, ui.BLUE, 20), ui.Button("THE OTHER WAY", x + 244, y + 276, 212, 52, ui.BLUE, 20)]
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
        self.engine.close()
        self.engine, self.step, self.result = None, "result", q
        if q["phase"] == "done" and q["warm"] is not None:
            t = [0.0] + list(q["lap_t"])
            q["best"] = min((b - a for a, b in zip(t, t[1:])), default=None)
            q["before"] = boards.add_result(self.map.key, q["laps"], q["best"], self.name if self.who == "program" else "YOU", self.reverse)

    def tell(self):
        """The wishes of the visitor for the simulator"""
        if self.engine is None or self.step != "drive":
            return
        held = self.keys.held() if self.who == "you" else {}
        if self.wheel is not None:                                  # the mouse drives: button held = forwards, the place of the mouse = the steering wheel
            held = dict(up=self.wheel[1] > 0, down=self.wheel[1] < 0, left=False, right=False)
        self.engine.tell(go=True, speed=self.speed, pause=self.pause, wheel=self.wheel and self.wheel[0], **held)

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
        {"choose": self.draw_choice, "count": self.draw_count, "drive": self.draw_drive, "result": self.draw_result}[self.step](img)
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
        wrong = None
        if self.step == "drive" and not self.pause:
            wrong = "PUT BACK" if q["hand"] else "OFF THE ROAD" if q["off"] else WARNINGS.get(q["word"])
            i["word"] = wrong or i["word"]
        self.off_t = None if wrong is None else q["t"] if self.off_t is None else self.off_t
        if wrong and q["t"] - self.off_t < BIG_S:
            i["warning"] = wrong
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
        ui.text(img, "WHO DRIVES?   1  2", 54, 260, 17, ui.BLUE, 650)
        ui.text(img, "WHICH WAY ROUND?   3", 54, 360, 17, ui.BLUE, 650)
        for i, b in enumerate(self.b_who):
            b.draw(img, self.app.at, (self.who == "you") == bool(i))
        for i, b in enumerate(self.b_way):
            b.draw(img, self.app.at, self.reverse == bool(i))
        if self.reverse and self.who == "program":
            ui.text(img, "!  This way is harder: the real car pulls to the right.", 54, 447, 16, ui.ALERT, 600)
        self.b_start.draw(img, self.app.at)
        self.b_world.words = "4  WORLD: %s" % WORLDS[self.map.world]["name"]
        self.b_world.draw(img, self.app.at)
        self.b_back.draw(img, self.app.at)
        ui.sheet(img, 28, 636, 480, 36, lift=3)
        ui.text(img, "ENTER = start     ESC = other map" if self.who == "program" else "ENTER = start.   Drive with the arrow keys or the mouse", 268, 660, 14, ui.SOFT, 500, "center")

    def draw_count(self, img):
        """3, 2, 1 on a bright plate: meanwhile the simulator gets ready"""
        n = int((time.perf_counter() - self.go) / COUNT_S)
        if n < 3:
            ui.sheet(img, 540, 170, 200, 210, (ui.RED, ui.YELLOW, (90, 215, 60))[n], lift=9)      # like the lights at the start: the number says it, the colour only helps
            ui.italic(img, str(3 - n), 640, 335, 170, ui.WHITE if n == 0 else ui.INK, "center")
        elif self.ready:
            self.step = "drive"
        else:
            ui.sheet(img, 430, 290, 420, 100, lift=7)
            ui.italic(img, "GETTING READY ...", 640, 354, 38, align="center")

    def draw_drive(self, img):
        for i, b in enumerate(self.b_view):
            b.draw(img, self.app.at, i == self.view)
        for s, b in zip(SPEEDS, self.b_speed):
            b.draw(img, self.app.at, s == self.speed)
        self.b_pause.draw(img, self.app.at, self.pause)
        self.b_out.draw(img, self.app.at)
        if self.who == "you" and self.last["left"] is None:
            ui.sheet(img, 340, 108, 600, 78, lift=5)
            ui.text(img, "DRIVE WITH THE ARROW KEYS", 640, 140, 25, ui.TEXT, 700, "center")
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
            ui.text(img, "%s     %s" % (self.map.name.upper(), self.name if self.who == "program" else "YOU"), 640, 160, 22, ui.BLUE, 650, "center")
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
        who, reverse = self.who if who is None else who, self.reverse if reverse is None else reverse
        if (who, reverse) != (self.who, self.reverse):
            self.who, self.reverse = who, reverse
            self.new_world()

    def other_world(self):
        """The next room for this map; the road and the race stay the same"""
        self.map.world = (self.map.world + 1) % len(WORLDS)
        self.scene.world = WORLDS[self.map.world]

    def begin(self):
        """Off it goes: 3, 2, 1"""
        if self.engine is None:
            self.new_world()
        self.step, self.go, self.wheel = "count", time.perf_counter(), None

    def key(self, k):
        if k == ui.ESC:
            self.app.go("maps", show=self.map.key)
        elif self.step in ("loading", "build"):
            self.early.append(k)
        elif self.step == "choose":
            if k in (ui.ENTER, ui.SPACE):
                self.begin()
            elif k in (ord("1"), ord("2")):
                self.choose(who="program" if k == ord("1") else "you")
            elif k == ord("3"):
                self.choose(reverse=not self.reverse)
            elif k == ord("4"):
                self.other_world()
            elif k in (ui.LEFT, ui.RIGHT):
                self.choose(who="program" if k == ui.LEFT else "you")
            elif k in (ui.UP, ui.DOWN):
                self.choose(reverse=k == ui.DOWN)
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
            for i, (a, b) in enumerate(zip(self.b_who, self.b_way)):
                if a.hit(event, x, y):
                    return self.choose(who=("program", "you")[i])
                if b.hit(event, x, y):
                    return self.choose(reverse=bool(i))
            if self.b_start.hit(event, x, y):
                self.begin()
            elif self.b_world.hit(event, x, y):
                self.other_world()
            elif self.b_back.hit(event, x, y):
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

    def drive_mouse(self, event, x, y, flags):
        for i, b in enumerate(self.b_view):
            if b.hit(event, x, y):
                self.view = i
                return
        for s, b in zip(SPEEDS, self.b_speed):
            if b.hit(event, x, y):
                self.speed = s
                return
        if self.b_pause.hit(event, x, y):
            self.pause = not self.pause
        elif self.b_out.hit(event, x, y):
            self.app.go("maps", show=self.map.key)
        elif self.who == "you":
            press = event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
            if press or self.wheel is not None and event == cv2.EVENT_MOUSEMOVE and flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
                way = (1 if event == cv2.EVENT_LBUTTONDOWN else -1) if press else self.wheel[1]
                self.wheel = max(-1.0, min(1.0, (x - 640) / 380)), way
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) or not flags & (cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_RBUTTON):
                self.wheel = None

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None
