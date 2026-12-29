"""Settings of the extras: choose who drives and which extras run together, then START. When the race window is closed this window comes back.
The choice is kept in settings.json beside this file. settings.py [address of the camera, of the car, port] passes them on, only for testing"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2

import ui

HERE = Path(__file__).resolve().parent
ROOT, FILE, TITLE = HERE.parent, HERE / "settings.json", "Race Car extras"
EXTRAS = (("cars", "TWO CARS", "looks for another car, stays behind it or passes it"),
          ("small", "CONES AND PEOPLE", "drives past small things, stops for a person"),
          ("signs", "OBEY SIGNS", "STOP, lights, speed, no entry, people, bump"),
          ("names", "OUTLINES AND NAMES", "shows cars, objects, signs and their names"),
          ("night", "NIGHT EYES", "for a dark room; in normal light nothing changes"),
          ("look", "RACING LOOK", "the window looks like a racing game"))
DRIVERS = (("program", "BY ITSELF", "", "menu/race_with_extras.py"),
           ("keys", "YOU, WITH KEYS", "arrow keys and gears 1 to 6", "manual_car/manual_car.py"),
           ("hands", "YOU, WITH HANDS", "your hands in front of the webcam", "hand_steering/hand_car.py"),
           ("cards", "QR CARDS", "no road: from card to card", "qr_bridges/bridges.py"))
SECONDS = 60, 120, 180
FIRST = dict(driver="program", on=["look"], seconds=60)


def clean(q):
    """Settings that make sense, whatever is in the file"""
    q = q if isinstance(q, dict) else {}
    on = q.get("on") if isinstance(q.get("on"), list) else FIRST["on"]
    on = [k for k, *_ in EXTRAS if k in on]
    if "names" in on and "look" not in on:
        on.append("look")
    if "small" in on and "cars" not in on:                           # small things are found by the eyes for cars
        on.insert(0, "cars")
    return dict(driver=q.get("driver") if q.get("driver") in [k for k, *_ in DRIVERS] else "program", on=on, seconds=q.get("seconds") if q.get("seconds") in SECONDS else 60)


def load(file=FILE):
    try:
        return clean(json.loads(Path(file).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return clean(dict(FIRST))


def save(q, file=FILE):
    try:
        Path(file).write_text(json.dumps(q), encoding="utf-8")
    except OSError:
        pass                                                         # then it is only forgotten


def command(q, more=()):
    """What START runs: the words of the command, its folder, its environment"""
    file = ROOT / next(f for k, _, _, f in DRIVERS if k == q["driver"])
    env = {k: v for k, v in os.environ.items() if k not in ("RACE_EXTRAS", "RACE_SECONDS", "RACE_OTHERS", "RACE_SMALL", "RACE_LOOK")}
    if q["driver"] == "program":
        env.update(RACE_EXTRAS=",".join(q["on"]), RACE_SECONDS=str(q["seconds"]))
    return [sys.executable, str(file), *more], str(file.parent), env


class Page:
    def __init__(self, choice, say="", leave="QUIT", floor=None):
        """leave: the word on the way out; floor: draws the ground (the simulator has a moving one)"""
        self.q, self.say, self.at, self.done, self.leave, self.floor = choice, say, (0, 0), None, leave, floor or (lambda: ui.floor().copy())
        self.rows = [ui.Button("", 60, 196 + 76 * i, 620, 66) for i in range(len(EXTRAS))]
        self.who = [ui.Button(words, 740, 196 + 60 * i, 480, 48, size=21) for i, (_, words, _, _) in enumerate(DRIVERS)]
        self.time = [ui.Button("%d s" % s, 740 + 163 * i, 492, 154, 44, size=20) for i, s in enumerate(SECONDS)]
        self.start, self.bye = ui.Button("START", 740, 560, 480, 74, ui.YELLOW, 40), ui.Button(leave, 60, 34, 104, 40, size=19)

    def flip(self, i):
        """One extra on or off. The names are painted into the racing look, and small things are found by the eyes for cars: one does not go without the other"""
        k, on = EXTRAS[i][0], self.q["on"]
        if self.q["driver"] != "program":                            # who wants a switch wants the car to drive by itself: a click that does nothing helps nobody
            self.q, on = dict(self.q, driver="program"), [q for q in on if q != k]
        on = [q for q in on if q != k] if k in on else [*on, k]
        if k == "look" and k not in on:
            on = [q for q in on if q != "names"]
        if k == "cars" and k not in on:
            on = [q for q in on if q != "small"]
        self.q = clean(dict(self.q, on=on))

    def draw(self):
        img, mine = self.floor(), self.q["driver"] == "program"
        self.bye.draw(img, self.at)
        ui.italic(img, "RACE THE REAL CAR", 190, 72, 46)
        ui.text(img, "Switch on what the car has to watch for. What is OFF is not even loaded: it cannot confuse the car.", 62, 122, 20, ui.SOFT, 500)
        ui.text(img, "WHAT DOES THE CAR WATCH FOR?   1 to 6", 62, 178, 19, ui.BLUE, 650)
        for i, ((k, words, what), b) in enumerate(zip(EXTRAS, self.rows)):
            on, near = mine and k in self.q["on"], b.inside(*self.at)
            ui.sheet(img, b.x, b.y, b.w, b.h, ui.EDGE if near else ui.PAPER, 4)
            ui.text(img, "%d" % (i + 1), b.x + 24, b.y + 45, 24, ui.BLUE, 700)
            ui.text(img, words, b.x + 58, b.y + 31, 22, ui.TEXT, 700)
            ui.text(img, what, b.x + 58, b.y + 55, 16, ui.SOFT, 500)
            x, y = b.x + b.w - 116, b.y + 17                         # the switch: its place and its word say it, the colour only helps
            ui.sheet(img, x, y, 92, 36, ui.BLUE if on else (70, 60, 52), 1)
            ui.sheet(img, x + (50 if on else 4), y + 4, 38, 28, ui.WHITE, 1)
            ui.text(img, "ON" if on else "OFF", x + (25 if on else 66), y + 25, 17, ui.INK if on else ui.WHITE, 700, "center")
        ui.text(img, "WHO DRIVES?   UP and DOWN", 742, 178, 19, ui.BLUE, 650)
        for (k, *_), b in zip(DRIVERS, self.who):
            b.draw(img, self.at, self.q["driver"] == k)
        what = next(q for k, _, q, _ in DRIVERS if k == self.q["driver"])
        ui.text(img, "HOW LONG IS THE RACE?   LEFT and RIGHT" if mine else what, 742, 472, 19 if mine else 20, ui.BLUE if mine else ui.TEXT, 650)
        for s, b in zip(SECONDS, self.time):
            b.on = mine
            b.draw(img, self.at, mine and self.q["seconds"] == s)
        self.start.draw(img, self.at)
        ui.text(img, "The switches work when the car drives BY ITSELF. Click one: then it does." if not mine else "ENTER = start     ESC = " + self.leave.lower() + "     most laps in 60 s: use the usual race file", 640, 672, 17, ui.TEXT, 600, "center")
        if self.say:
            ui.text(img, self.say[:110], 640, 700, 17, ui.ALERT, 650, "center")
        return img

    def key(self, k):
        who, i, j = [q[0] for q in DRIVERS], [q[0] for q in DRIVERS].index(self.q["driver"]), SECONDS.index(self.q["seconds"])
        if ord("1") <= k <= ord("6"):
            self.flip(k - ord("1"))
        elif k in (ui.UP, ui.DOWN):
            self.q["driver"] = who[(i + (1 if k == ui.DOWN else -1)) % len(who)]
        elif k in (ui.LEFT, ui.RIGHT) and self.q["driver"] == "program":
            self.q["seconds"] = SECONDS[min(max(j + (1 if k == ui.RIGHT else -1), 0), len(SECONDS) - 1)]
        elif k in (ui.ENTER, ui.SPACE):
            self.done = "start"
        elif k in (ui.ESC, ord("q"), ord("Q")):
            self.done = "quit"

    def mouse(self, event, x, y, flags=0, _=None):
        self.at = x, y
        for i, b in enumerate(self.rows):
            if b.hit(event, x, y):
                self.flip(i)
        for (k, *_), b in zip(DRIVERS, self.who):
            if b.hit(event, x, y):
                self.q["driver"] = k
        for s, b in zip(SECONDS, self.time):
            if b.hit(event, x, y):
                self.q["seconds"] = s
        if self.start.hit(event, x, y):
            self.done = "start"
        elif self.bye.hit(event, x, y):
            self.done = "quit"


def ask(choice, say=""):
    """Shows the window until START or QUIT"""
    page = Page(choice, say)
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(TITLE, 1280, 720)
    cv2.imshow(TITLE, page.draw())
    cv2.setMouseCallback(TITLE, page.mouse)
    while page.done is None:
        k = cv2.waitKeyEx(25)
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            page.done = "quit"
        elif k != -1:
            page.key(k)
        if page.done is None:
            cv2.imshow(TITLE, page.draw())
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    save(page.q)
    return page.q, page.done == "start"


def main():
    choice, say = load(), ""
    while True:
        choice, go = ask(choice, say)
        if not go:
            return
        words, folder, env = command(choice, sys.argv[1:])
        code = subprocess.call(words, cwd=folder, env=env)
        say = "" if code == 0 else "It stopped with a mistake (code %d). What went wrong stands in the black window." % code


if __name__ == "__main__":
    main()