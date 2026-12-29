"""Do the tests find mistakes? Puts typical bugs into a copy of the program, one at a time, and runs the test that should find each of them.

Run:  python tools/planted_bugs.py            all bugs of the race program and of manual_car/, more than 10 minutes
      python tools/planted_bugs.py 2 5        only bug 2 and bug 5
      python tools/planted_bugs.py signs      the bugs of an extra: signs, qr_bridges, dark, hand_steering, virtual_car or web (planted_extras.py). signs 2 5 = only two of them

The program in race_car/ is never changed: every bug goes into a copy in a temporary folder. The same tests run first without any bug: a
test that is red there finds nothing. At the end comes a table for docs/TESTING.md. The exit code is 1 when a bug was not caught or could
not be planted. A bug that only a window test can find is only tried when EX4_WINDOW is set (tests/test_whole_program.py). Now there is none.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from planted_extras import EXTRAS

# =====================================================================
# CONSTANTS
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("race_car", "sim", "tests", "tools", "manual_car", "phone", "simulator", "menu", *EXTRAS)                                  # what the tests need
OWN_FOLDER = {"TC-MAN": "manual_car", "TC-SGN": "signs/tests", "TC-QRB": "qr_bridges/tests", "TC-DRK": "dark/tests", "TC-HND": "hand_steering", "TC-VIR": "virtual_car/tests", "TC-WEB": "web/tests"}      # the tests that do not lie in tests/
FEW = 5                              # for so few tests the first run, without a bug, only computes the drives that they ask for: seconds, not ten minutes
LONGEST_S, FIRST_S = 400, 1500      # no test needs longer than this. The first run, without a bug, has all of these tests in it
AT_ONCE, DRIVES = 2, 2              # so many bugs are tried at the same time, each with so many simulated drives: together 4 processes that compute
WINDOW = bool(os.environ.get("EX4_WINDOW"))
WINDOW_TESTS = "TC-E2E"             # the names of the tests that open the window begin like this


class Bug(NamedTuple):
    """One typical mistake."""

    name: str
    file: str                       # the program file that gets it, from race_car/ on (the driving by hand lies beside that folder)
    changes: list[tuple[str, str]]  # (right text, wrong text)
    finder: str                     # the test that must fail


SLOPE = [                           # the throttle of Race Car 8: it looked at how quickly the plan gets slower, not at the speed that the plan wants soon
    ("self.late += (soon - v - self.late)", "self.late += (goal - v - self.late)"),
    ("aim = soon + (self.push * min(MOST_LATE, self.late)", "aim = goal + min(soon - goal, 0.0) / LEAD_S * 0.48 + (self.push * min(12.0, self.late)"),
]

CUT = [("k = np.clip(k, -1.0 / TIGHTEST, 1.0 / TIGHTEST)", "k = np.clip(k, -0.095, 0.095)")]

BUGS = [
    # ---- mistakes that really happened while Race Car 7 was made
    Bug("A second start throws away what was learned about the road, but not the road", "race_driver.py",
        [("        if road:\n            self.parked = None\n            self.care, self.redo", "        if True:\n            self.parked = None\n            self.care, self.redo")], "TC-MEM-7"),
    Bug("The window may open partly beside the screen", "race_car.py",
        [("if x < left or y < top or x + w > left + wide or y + h > top + high:", "if x < left or y < top:")], "TC-WIN-1"),
    Bug("Nobody looks where the window opened", "race_car.py", [("    on_screen()\n    while True:", "    while True:")], "TC-WIN-3"),
    Bug("A constant gets two values", "race_driver.py", [("BACK_GAS, BACK_CM, BACK_S = 0x5C", "BACK_S = 0.6\nBACK_GAS, BACK_CM, BACK_S = 0x5C")], "TC-COD-1"),
    Bug("A function is written twice", "race_driver.py",
        [("    def limits(self):\n", "    def limits(self):\n        return 0.05, 0.08\n\n    def limits(self):\n")], "TC-COD-2"),
    Bug("The road follows the solid lines, not the dashes", "lane.py",
        [("            if i.any():\n                s, D, real = ", "            if False:\n                s, D, real = ")], "TC-MEM-9"),
    Bug("A road that is known is never replaced by another one", "race_driver.py", [("elif self.cm >= self.look_cm and V.far_enough():", "elif self.cm >= self.look_cm and V.far_enough() and lane.track is None:")], "TC-MEM-8"),
    Bug("On another road the car goes on in its high gear", "race_driver.py",
        [("self.set_gear(FIRST - (self.slips > 0) if self.narrow() > 0.8 else 1)", "pass")], "TC-MEM-8"),
    Bug("The strengths of the steering are carried on when the tilt is corrected", "lane.py",
        [("X[5:7], X[7] = STRENGTH, X[7] / scale", "X[7] = X[7] / scale")], "TC-TLT-2"),
    Bug("The tilt of the camera is not measured", "race_driver.py",
        [("if err < TILT_ERR and max(much) > 1", "if False"), ("self.tilted(q[\"tilt\"], q[\"roll\"], yaw=q[\"yaw\"])", "pass")], "TC-TLT-1"),
    Bug("Dark pieces of a pale line are taken for dashes", "eyes.py", [("long = pale.union(walls)", "long = set()")], "TC-EYE-7"),
    # ---- other typical mistakes
    Bug("The checksum forgets one byte", "race_car.py",
        [("p[9], p[10] = steer, gas\n        p[14] = p[9] ^ p[10] ^ p[11]", "p[9], p[10] = steer, gas\n        p[14] = p[9] ^ p[10]")], "TC-LNK-2"),
    Bug("Left and right are swapped", "race_driver.py", [("np.interp(-k, -T, WHEEL))), 0), 255)", "np.interp(k, -T, WHEEL))), 0), 255)")], "TC-DRV-5"),
    Bug("The throttle stays on when no pictures come", "race_driver.py", [("(OLD_BACK if word == \"BACK\" else OLD_S):", "99.0:")], "TC-DRV-2"),
    Bug("A board is stored in the program", "race_driver.py",
        [("class Throttle:", f"BOARD = {[(k, k * k % 97) for k in range(100)]}\n\n\nclass Throttle:")], "TC-DRV-7"),
    Bug("The key N does not forget the road", "race_driver.py",
        [("        if road:\n            self.plans", "        if road and not hasattr(self, \"lane\"):\n            self.plans")], "TC-MEM-5"),
    Bug("Lengths ten times too big: a solid line is taken for a dash", "eyes.py",
        [("length > 6.5", "length > 65"), ("length > 9.0 and", "length > 90 and"), ("0.5 <= length <= 9.0 or a / s ** 2 > 14", "0.5 <= length <= 90 or a / s ** 2 > 140")], "TC-EYE-3"),
    Bug("The planned way ignores the solid lines", "way.py",
        [('return c["edge"] * x * x + c["out"] * y * y + c["middle"] * (n - self.aim[i]) ** 2', 'return c["middle"] * (n - self.aim[i]) ** 2')], "TC-WAY-1"),
    Bug("It begins to brake too late", "way.py", [("** 2 + 2 * brake * STEP", "** 2 + 8 * brake * STEP")], "TC-WAY-5"),
    Bug("The shortest path is taken for the fastest one", "line.py",
        [("((0.02, True), (0.02, False), (0.15, False), (1.0, False))", "((0.02, True), (0.02, True), (0.15, True), (1.0, True))")], "TC-LIN-3"),
    Bug("The throttle is let go when the car is too fast", "race_driver.py",
        [("return 0x80 if v - goal > CUT and self.over > 0.5 * CUT and now > CUT else", "return 0x80 if v - goal > 2.0 else")], "TC-DRV-10"),
    Bug("The car rolls back although it is on the road", "race_driver.py",
        [("OFF, OFF_N = 1.0, 3", "OFF, OFF_N = -4.0, 3"), ("if way.min() > 0.0 or way.max() > out[0] + FURTHER:", "if True:")], "TC-DRV-12"),
    Bug("Nothing pulls the car back on the road", "race_driver.py",
        [("self.back = dict(t=t, turn=-side, at=None, stuck=False)", "self.back = None")], "TC-DRV-13"),
    # ---- mistakes that Race Car 8 had on 26 Dec, found in the films of the real car
    Bug("Before a bend the throttle stays low although the car is already slower than planned (drive 200600)", "race_driver.py",
        SLOPE, "TC-DRV-14"),
    Bug("The same mistake, found without a drive", "race_driver.py", SLOPE, "TC-DRV-17"),
    Bug("A turn that does not fit in one go: the car never backs up before the line", "race_driver.py", [("if self.n_lock >= LOCKED_N and", "if False and")], "TC-DRV-15"),
    Bug("The pictures stay away in the race and the throttle stays on", "race_driver.py", [("(OLD_BACK if word == \"BACK\" else OLD_S):", "99.0:")], "TC-DRV-16"),
    Bug("No other tilt of the camera is tried (drive 210445: the car stood for 12 seconds)", "race_driver.py", [("tilt = OTHERS[self.none % len(OTHERS)]", "tilt = LENS[4]")], "TC-TLT-5"),
    Bug("Somebody carried the car, and the tilt that the search had found stays", "race_driver.py", [("if self.searched and self.even_row(img, TILT):", "if False:")], "TC-TLT-6"),
    # ---- the window
    Bug("SPACE does nothing during a drive", "race_car.py", [('(key == ord(" ") or clock(now) <', "(clock(now) <")], "TC-PLY-5"),
    Bug("The X of the window does not end the drive", "race_car.py", [("or shut or leave.is_set()", "or leave.is_set()")], "TC-PLY-6"),
    # ---- what is new in Race Car 11: every bug takes one change out again
    Bug("After a hole in the WiFi the clock of the pictures begins anew", "beat.py", [("HOLE_S, GONE_S = 0.14, 1.0", "HOLE_S, GONE_S = 0.14, 0.3")], "TC-CLK-8"),
    Bug("The clock does not notice that pictures were lost in the hole", "beat.py", [("self.gone + k, self.n + k", "self.gone, self.n")], "TC-CLK-9"),
    Bug("The long search keeps its last path, not its best one", "line.py", [("if self.total < best[-1]:", "if True:")], "TC-LIN-7"),
    Bug("In a tight bend the car gets more throttle although it is too fast", "race_driver.py", [("bend * min(max(1.0 - self.over / EASE, 0.0), 1.0)", "bend")], "TC-DRV-18"),
    Bug("The car stays fast while the pictures get older", "race_driver.py", [("ease = float(np.interp(t - note[0], EASE_S, (1.0, EASE_MOST)))", "ease = 1.0")], "TC-DRV-19"),
    Bug("The car stays fast although it is not sure of its place", "race_driver.py", [(" * float(np.interp(self.place.sure, DOUBT, (DOUBT_SLOW, 1.0)))", "")], "TC-DRV-20"),
    Bug("After G nobody asks any more if the ink is dark or bright", "race_driver.py",
        [('if self.note is not None and self.note[4] == "NO LINE" and not self.n_see and self.lane.track is None and not self.things:', "if False:")], "TC-DRV-21"),
    Bug("The driver takes the answer to another question", "race_driver.py",
        [("if asked != self.core.job:", "if asked is None:"), ("self.core.answer() if asked == self.core.job else None", "self.core.answer()")], "TC-COR-1"),
    Bug("The answer about the next path is taken for the one about the lap", "race_driver.py", [("if self.asked and self.asked != self.core.job:", "if False:")], "TC-COR-6"),
    Bug("The new question goes out too early, and the old answer is taken for the new one", "core.py",
        [("            if not self.busy:\n", "            if True:\n"), ("self.out = out if job == self.job else None", "self.out = out")], "TC-COR-3"),
    Bug("The other process is gone, and nobody does its work", "core.py", [("            self.bit()\n        if self.out is None or", "            pass\n        if self.out is None or")], "TC-COR-4"),
    Bug("The measured circle is not used", "race_driver.py", [("k + n / (n + 1.0) * (SPARED * mean - k)", "k")], "TC-TRN-3"),
    Bug("The car hangs, and its wheels stay at the stop", "race_driver.py", [("if self.t_move is not None and t - self.t_move > HANGS_S:", "if False:")], "TC-TRN-4"),
    Bug("After the warm-up lap the car stops anywhere, also in a bend", "race_driver.py", [("return bool(most[i % len(bend)] <= max(STRAIGHT, np.quantile(most, 0.1)))", "return True")], "TC-KEY-1"),
    Bug("After W the driver forgets where it stands", "race_driver.py", [("self.flip) if ready else None, 0, (0, 0)", "self.flip) if False else None, 0, (0, 0)")], "TC-KEY-2"),
    Bug("The laps of the warm-up count too", "race_driver.py", [("self.passed, self.left, self.before_trial, self.still, self.t_stop = 0.0, None,", "self.left, self.before_trial, self.still, self.t_stop = None,"),
                                                                ("self.t_touch, self.stands = -9.0, False ", "self.t_touch, self.stands, self.passed = -9.0, False, getattr(self, \"passed\", 0.0) ")], "TC-KEY-2"),
    Bug("After the turning test stop() looks for a road", "race_driver.py",
        [('ready = self.note is not None and not self.circles and self.note[4] == "MAP READY" and', 'ready = self.note is not None and self.note[4] == "MAP READY" and')], "TC-KEY-5"),
    Bug("The way that the car drives without knowing its place does not count", "race_driver.py", [("self.passed += on / S + round((self.cm - self.left[1] - on) / S)", "pass")], "TC-CNT-1"),
    Bug("A mistake in every picture does not stop the car", "race_car.py", [("        nonlocal error\n        halt()\n", "        nonlocal error\n")], "TC-LNK-6"),
    # ---- what is new in Race Car 12: every bug takes one change out again
    Bug("The bend that the dashes show is cut off at 10.5 cm, as until Race Car 11", "lane.py", CUT, "TC-TRN-5"),
    Bug("The same mistake, found by driving round such a turn", "lane.py", CUT, "TC-TRN-6"),
    Bug("Around a turn that is too tight the path gets no more room", "race_driver.py", [("TIGHT_ROOM * tight, np.minimum(q, NEAR + 0.5)", "0.0 * tight, np.minimum(q, NEAR + 0.5)")], "TC-TRN-7"),
    Bug("The path gets more room everywhere, not only around the tight turn", "race_driver.py",
        [("        if tight.any(): ", "        if True: "), ("TIGHT_ROOM * tight, np.minimum(q, NEAR + 0.5)", "TIGHT_ROOM, np.minimum(q, NEAR + 0.5)")], "TC-TRN-8"),
    Bug("In the U-turn only the middle of the car has to stay inside, as until Race Car 11", "race_driver.py", [("OVER, LAST = -1.5, 4.0", "OVER, LAST = 0.0, 4.0")], "TC-TRN-9"),
    Bug("In the U-turn it always backs up, also when everything fits", "race_driver.py", [("if far > over and at is not None and at < abs(v) * BRAKE_S + last:", "if True:")], "TC-TRN-9"),
    Bug("Nobody sees that a piece of the road is missing", "road.py", [("    return longest", "    return 0.0, 0.0")], "TC-HOL-1"),
    Bug("Every gap between two dashes is a hole: no road is ever good enough", "race_driver.py", [("if hole > max(HOLE_CM, HOLE_GAPS * q[\"road\"][\"gap\"]) and", "if")], "TC-HOL-2"),
    Bug("A road with a piece that nobody has seen is believed, as until Race Car 11", "race_driver.py", [("if hole > max(HOLE_CM, HOLE_GAPS * q[\"road\"][\"gap\"]) and", "if False and")], "TC-HOL-3"),
    Bug("It looks at the road again before it was at the missing piece", "race_driver.py", [("self.look_cm = self.cm + (end - here) % S + HOLE_MORE", "self.look_cm = self.cm")], "TC-HOL-3"),
    Bug("A road that was refused once is always refused", "race_driver.py",
        [("if hole > max(HOLE_CM, HOLE_GAPS * q[\"road\"][\"gap\"]) and", "self.refused = getattr(self, \"refused\", 0) + 1\n        if V.gone > 1.5 * q[\"road\"][\"S\"] or hole > HOLE_CM and")], "TC-HOL-4"),
    Bug("A piece that is never seen: the warm-up goes on for ever", "race_driver.py", [(" and V.gone < HOLE_LAPS * q[\"road\"][\"S\"]:", ":")], "TC-HOL-5"),
    Bug("The road is learned anew in the race, and the clock begins again", "race_car.py", [("if raced < SAME or race is None: ", "if True: ")], "TC-PLY-1"),
    Bug("The same moment: the laps before it are gone", "race_driver.py", [("self.passed = self.laps  ", "self.passed = 0.0  ")], "TC-CNT-2"),
    Bug("The result of the race is not shown", "race_car.py", [("*((result, GREEN, (ready,)) if result else", "*((result, GREEN, (ready,)) if False else")], "TC-PLY-3"),
    Bug("The old result comes back after the next warm-up lap", "race_car.py",
        [("rec.t0, start, note, result, laps, laps0, raced, problem, closing, done, whole = now, now, \"\", \"\", 0.0,", "rec.t0, start, note, laps, laps0, raced, problem, closing, done, whole = now, now, \"\", 0.0,"),
         ("if race and not test else \"\"\n", "if race and not test else result\n")], "TC-PLY-3"),
    Bug("It asks Windows about the WiFi in every picture, also during a race", "race_car.py", [("                if start is None:\n                    ok = t", "                wifi.words()\n                if start is None:\n                    ok = t")], "TC-PLY-4"),
    Bug("The time of the connection is read as the time on the wall", "wifi.py", [(".replace(tzinfo=datetime.timezone.utc)", "")], "TC-WIF-1"),
    Bug("Every network counts, not only that of a car", "wifi.py", [("if NAME in event and when:", "if when:")], "TC-WIF-2"),
    Bug("It warns although it knows no connection", "wifi.py", [("if self.since else 0.0", "if self.since else 180.0")], "TC-WIF-3"),
    Bug("It warns only when the pictures stop now, not when they will stop during the race", "wifi.py", [("old < b and old + RACE > a", "a < old < b")], "TC-WIF-4"),
    Bug("It asks Windows in every picture", "wifi.py", [("if time.perf_counter() - self.asked > 5.0:", "if True:")], "TC-WIF-5"),
    Bug("The title of the program was forgotten in the new version", "race_car.py", [("60.0, 120.0, \"Race Car ", "60.0, 120.0, \"Old Race Car ")], "TC-COD-5"),
    Bug("The simulator takes the turn that a hand made for one that the car drove", "../sim/sim.py", [("self.walls.last = [], None, None, None", "_ = [], None, None, None")], "TC-SIM-1"),
    # ---- what is new in Race Car 13: every bug takes one change out again
    Bug("Nobody learns how much half-turned wheels hold the car", "lane.py", [("STICKS_MOST, STICKS_RATE, WEAK = 2.0, 0.04, 40.0", "STICKS_MOST, STICKS_RATE, WEAK = 2.0, 0.0, 40.0")], "TC-THR-1"),
    Bug("What was learned about the wheels goes on into the next drive", "lane.py", [("self.stick = 1.0 ", "self.stick = getattr(self, \"stick\", 1.0) ")], "TC-THR-2"),
    Bug("Every car is taken for one with a weak battery", "lane.py", [("v = (v / self.power + self.held(bend)) / self.left(bend)", "v = (v / 0.7 + self.held(bend)) / self.left(bend)")], "TC-THR-3"),
    Bug("The throttle ends at 0xB4 also for a weak car, as until Race Car 12", "lane.py", [("ABOVE_MOST, ABOVE_RATE = 0xC8, 0.4,", "ABOVE_MOST, ABOVE_RATE = 0xB4, 0.4,")], "TC-THR-4"),
    Bug("The throttle has no limit", "race_driver.py", [("else min(max(gas, 0x80), MOST_GAS)", "else max(gas, 0x80)")], "TC-THR-5"),
    Bug("Nobody learns what a step over the table gives", "lane.py", [("ABOVE_MOST, ABOVE_RATE = 0xC8, 0.4, 2.0, 0.04", "ABOVE_MOST, ABOVE_RATE = 0xC8, 0.4, 2.0, 0.0")], "TC-THR-6"),
    Bug("What a step over the table gives goes on into the next drive", "lane.py", [("self.above = ABOVE ", "self.above = getattr(self, \"above\", ABOVE) ")], "TC-THR-7"),
    Bug("The first lap is as slow as in Race Car 12", "race_driver.py", [("WARM = 38.0, 60.0 ", "WARM = 22.0, 32.0 ")], "TC-DRV-22"),
    Bug("The car was off the road, and the first lap goes on just as fast", "race_driver.py", [("(WARM if lane.track is None and not self.slips and", "(WARM if lane.track is None and")], "TC-DRV-23"),
    Bug("The road is learned once more in the race, as fast as a first lap", "race_driver.py", [("(WARM if lane.track is None and not self.slips and", "(WARM if not self.slips and")], "TC-DRV-23"),
    Bug("A hand before the camera, and the place is forgotten, as until Race Car 12", "race_driver.py",
        [("(self.stood[0] + here, self.stood[1] + 1)\n", "(self.stood[0] + here, self.stood[1] + 1)\n            self.parked = self.parked if self.moved_n <= MOVED_N else None\n")], "TC-KEY-7"),
    Bug("Somebody pushed the car after W, and it does not notice", "race_driver.py",
        [("return bool(ground >= FEW and (a >= ROOM[2] and b >= GROUND[2] if room >= FEW else b >= ALONE))", "return True")], "TC-KEY-8"),
    Bug("Another board lies there and nobody pressed N: the clock runs from the key on, as in Race Car 12", "race_car.py", [("if raced < SAME or race is None: ", "if race is None: ")], "TC-PLY-2"),
    # ---- driving by hand (manual_car/)
    Bug("driving by hand: the key was let go, the throttle stays", "../manual_car/manual_car.py", [("self.gas = BACK[self.gear - 1] if go < 0 else 0x80", "self.gas = BACK[self.gear - 1] if go < 0 else self.gas")], "TC-MAN-2"),
    Bug("driving by hand: a short tap turns the wheels all the way", "../manual_car/manual_car.py", [("OUT_S, IN_S = 0.30, 0.12", "OUT_S, IN_S = 0.001, 0.12")], "TC-MAN-3"),
    Bug("driving by hand: after SPACE the car drives on, the other key is still held", "../manual_car/manual_car.py", [("self.wait = space or self.wait and (up or down)", "self.wait = space")], "TC-MAN-4"),
    Bug("driving by hand: the keys also count in another window", "../manual_car/manual_car.py", [("self.front = self.keys.front()", "self.front = True")], "TC-MAN-5"),
    Bug("driving by hand: a car that does not move gets no more throttle", "../manual_car/manual_car.py", [("self.kick = min(self.kick + 1.5, KICK)", "self.kick = min(self.kick + 0.0, KICK)")], "TC-MAN-7"),
    Bug("driving by hand: a car that pulls to one side is not noticed", "../manual_car/manual_car.py", [("MIDDLE, MIDDLE_MOST = 0.06, 0.035", "MIDDLE, MIDDLE_MOST = 0.0, 0.035")], "TC-MAN-8"),
    Bug("driving by hand: a fast car turns as sharply as a slow one", "../manual_car/manual_car.py", [("aim = turn * most", "aim = turn")], "TC-MAN-9"),
    Bug("driving by hand: a mistake in the program, and the car keeps its last throttle", "../manual_car/manual_car.py", [("        self.steer = self.gas = 0x80\n        self.stop()\n", "        self.steer = self.gas = 0x80\n")], "TC-MAN-10"),
    # ---- what is new in Race Car 14: the bug takes the change out again
    Bug("In a turn that is tighter than the car can it creeps, as until Race Car 13", "line.py", [("crawl=26.0", "crawl=20.0")], "TC-TRN-10"),
    Bug("A report of some tests looks like the report of a whole run", "../tools/test_report.py", [("if wanted else []), NOTE,", "if False else []), NOTE,")], "TC-COD-6"),
    # ---- what is new in Race Car 15
    Bug("The light of the lamps counts as floor again", "moved.py", [("/ 40, -1.5, 0.0) * self.there", "/ 40, -1.5, 1.0) * self.there")], "TC-MOV-1"),
    Bug("On a smeared floor the answer rolls on to any way that fits a hair better", "moved.py", [("< q[i] - FLAT:", "< q[i]:")], "TC-MOV-2"),
    # ---- what is new in Race Car 16
    Bug("In the middle of a tight turn three dashes are enough to send the wheels to the other side", "race_driver.py", [("STAY_SEES, STAY_KNOWN, STAY_CM = 4,", "STAY_SEES, STAY_KNOWN, STAY_CM = 0,")], "TC-TRN-11"),
    # ---- what is new in Race Car 17
    Bug("Past the last dash the guess keeps the whole bend of a tight turn", "lane.py", [("FLAT = 0.04 ", "FLAT = 0.4 ")], "TC-LAN-1"),
    Bug("The line of the other side, followed the wrong way round, stays the line of this side", "lane.py", [("if self.backwards(T, u, v, S, P):", "if False:")], "TC-LAN-2"),
    Bug("A place that lies a few cm aside never finds back", "place.py", [("if self.found and self.quality < LOOK and len(Q) >= 4:", "if False:")], "TC-MEM-11"),
    Bug("Beside its planned way the car does not look at the lines", "race_driver.py", [("if bad > 0.0:", "if False:")], "TC-INS-1"),
    Bug("In the first lap the guess of the road may lead across a solid line that the camera sees", "race_driver.py", [("self.rails(road, t, x, y, th, v, self.keeps(k))", "self.keeps(k)")], "TC-INS-2"),
    Bug("One picture of a line is enough to turn away from it", "race_driver.py", [("if n < RAIL_SEEN:", "if False:")], "TC-INS-3"),
    Bug("The car turns away from the line of another lane", "race_driver.py", [(" or not self.own_line(road, T, sign):", ":")], "TC-INS-3"),
    Bug("The path of the race goes as near to the lines as until Race Car 16", "line.py", [("SPARE, NEAR = 2.3, 3.5", "SPARE, NEAR = 1.7, 2.8")], "TC-LIN-8"),
    Bug("In the middle of a tight turn, without dashes, the wheels go back to what the guessed road wants", "race_driver.py", [("return side * max(k * side, self.tightest()[side < 0])", "return side * max(k * side, 0.0)")], "TC-TRN-12"),
    Bug("And there the car gets faster, as until Race Car 16", "race_driver.py", [("if self.keep is not None and road[\"ring\"] is None:", "if False:")], "TC-TRN-12"),
    Bug("The first proof that it stands the wrong way round is enough to stop", "race_driver.py", [("self.wrong = p if self.n_wrong > 1 else None", "self.wrong = p")], "TC-KEY-9"),
    Bug("When the car steers away from the inner line, it takes that for a turn that is too tight", "race_driver.py", [("turn = 1 if self.k_way > 0 else -1", "turn = 1 if self.k_now > 0 else -1"), ("abs(self.k_way) > 0.8 * self.tightest()[turn < 0]", "abs(self.k_now) > 0.8 * self.tightest()[turn < 0]")], "TC-INS-4"),
    Bug("The quick look sees room to the lines where there is none", "race_driver.py", [("GUARD_LOOK = 10.0, 0.7", "GUARD_LOOK = 0.0, -1.0")], "TC-INS-5"),
    Bug("Without the quick look: the long calculation at every place", "race_driver.py", [("or self.far_inside(road, s * scale / STEP, x, y, th):", "or False:")], "TC-INS-5"),
    Bug("In a bend that fits it stops only when its middle is over the line, as until Race Car 16", "race_driver.py", [("SAVE, SAVE_LAST, SAVE_AGAIN = -1.2, 6.0, 0.35", "SAVE, SAVE_LAST, SAVE_AGAIN = 99.0, 6.0, 0.35")], "TC-INS-6"),
    Bug("It rolls backwards over the line behind it", "race_driver.py", [("(here < 0.0 or here > now + 0.05)", "here < 0.0")], "TC-INS-7"),
    Bug("In the first lap it stops before the line only while it is sure of its road, as until Race Car 16", "race_driver.py", [("self.cm - self.cm_firm < SURE_CM", "self.lane.quality > FIRM")], "TC-INS-8"),
    Bug("Pulled back it goes forward again when only the little road that it still knows fits", "race_driver.py", [("it, known = b[\"seen\"] if", "it, known = (it, known) if"), ("known = max(known, LOOKS_CM)", "pass")], "TC-INS-8"),
    Bug("In the first lap it stops only when its middle would come over the line, not when it would come near it", "race_driver.py", [("self.swing(road, x, y, th, turn, known, CROSSES)", "self.swing(road, x, y, th, turn, known)")], "TC-INS-9"),
    Bug("In the first lap a turn that is too tight is planned like any other, as until Race Car 16", "race_driver.py", [("self.wide_way(bend, *self.half(n, s0))", "self.half(n, s0)")], "TC-INS-10"),
    Bug("In the first lap it drives rather wide in gentle bends, too", "race_driver.py", [("INNER = 0.8, 1.0, 0.9 ", "INNER = 0.8, 1.0, 0.0 ")], "TC-INS-10"),
    Bug("In the race it stops before the line only while it is sure of its place", "race_driver.py", [("LATE_CM = 20.0 ", "LATE_CM = 0.0 ")], "TC-INS-11"),
    Bug("It backs up for a line although it has lost its place", "race_driver.py", [(" and not self.place.lost) and t - self.t_back > SAVE_AGAIN", ") and t - self.t_back > SAVE_AGAIN")], "TC-INS-11"),
    Bug("It rolls backwards for half a second without a picture, as until Race Car 16", "race_driver.py", [("(OLD_BACK if word == \"BACK\" else OLD_S):", "OLD_S:")], "TC-INS-12"),
    Bug("The place is looked for all around, but turned by 17 degrees at most", "place.py", [("0.01, (9.0, 7.0, 0.6)", "0.01, (9.0, 7.0, 0.3)")], "TC-MEM-11"),
    # ---- what is new in Race Car 18
    Bug("Put down right before a tight turn the car stands for ever, as until Race Car 17", "race_driver.py", [("(STOP_S if self.n_see else CREEP_S if self.sides is not None else NEVER_S)", "(STOP_S if self.n_see else NEVER_S)")], "TC-DRV-24"),
    Bug("Creeping along the lines it changes its side from picture to picture", "race_driver.py", [(" - 80.0 * abs(k - self.k_free)", "")], "TC-DRV-25"),
    Bug("After a stop before the line the first lap goes on slowly, as until Race Car 17", "race_driver.py", [("lane.track is None and not self.slips and", "lane.track is None and not self.backs and")], "TC-DRV-26"),
    Bug("Backwards it gets faster and faster, as until Race Car 17", "race_driver.py", [("BACK_GAS if v > -BACK_V else BACK_HOLD", "BACK_GAS")], "TC-INS-14"),
    Bug("For a turn that does not fit it goes back 14 cm, as until Race Car 17", "race_driver.py", [("(BACK_MOST if \"tight\" in b else BACK_CM[1])", "BACK_CM[1]")], "TC-INS-15"),
    Bug("Right after the first lap no rule stops the car before a line, as until Race Car 17", "race_driver.py", [(' or note[4] == "FIND" and road is self.track)', ")")], "TC-INS-16"),
    Bug("How wide it turns does not depend on its speed, as until Race Car 17", "race_driver.py", [("q = k * min(grip(math.sqrt(max(v * v - 2 * GENTLY * i * STEP, 0.0))), 1.0)", "q = k")], "TC-TRN-15"),
    Bug("The first lap has the speeds of Race Car 17", "race_driver.py", [("WARM = 38.0, 60.0", "WARM = 34.0, 54.0")], "TC-DRV-27"),
    Bug("Before a turn that does not fit the path presses itself against the line, as until Race Car 17", "race_driver.py", [("least=TIGHT_LEAST if (way.out > OUT).any() else 0.0", "least=0.0")], "TC-TRN-13"),
    Bug("In a turn that does not fit it stops already 2.5 cm before the line, as from Race Car 18 to 22", "race_driver.py", [("TIGHT_LEAST, TIGHT_OVER = 3.5, -1.5", "TIGHT_LEAST, TIGHT_OVER = 3.5, -2.5")], "TC-TRN-14"),
    Bug("In a turn that does not fit it stops only when it will be over the line", "race_driver.py", [("TIGHT_LEAST, TIGHT_OVER = 3.5, -1.5", "TIGHT_LEAST, TIGHT_OVER = 3.5, 0.0")], "TC-TRN-14"),
    Bug("The first four dashes stay what they are, as until Race Car 17", "lane.py", [("while tail > 2 and self.sure[tail - 1] < 3:", "while tail > 4 and self.sure[tail - 1] < 3:")], "TC-LAN-3"),
    Bug("A solid line that ends near says that the road goes on straight, as until Race Car 17", "lane.py", [("ENDS = 20.0 ", "ENDS = 0.0 ")], "TC-LAN-4"),
    Bug("Without dashes of its road it takes any other row, as until Race Car 17", "lane.py", [("t - self.t_near < BLIND_S and self.quality > TRUST)", "False)")], "TC-LAN-5"),
    Bug("The map from above does not turn with the car", "scan.py", [("self.th + bent, self.gone + abs(gone)", "self.th, self.gone + abs(gone)")], "TC-MAP-1"),
    Bug("The map gives back a road that the car has left", "scan.py", [("if r[i] > ON_IT:", "if False:")], "TC-MAP-2"),
    Bug("A road may cross a solid line", "scan.py", [(" + 4.0 * (d < 1.0)).sum())", ").sum())"), ("0.20 * np.maximum(half - 1.7 - d, 0.0) ** 2", "0.0")], "TC-MAP-3"),
    Bug("The first lap believes the last picture, whatever it has seen before, as until Race Car 17", "race_driver.py", [("if found is not None and lane.mend(*found[0][:2], found[1]):", "if False:")], "TC-LAN-6"),
    Bug("The laps from the key on leave out the warm-up lap", "race_car.py", [("                    whole = way\n", "                    whole = laps\n")], "TC-PLY-7"),
    Bug("The new look does not know the word RACE", "look.py", [('text, after = WARN.get(word, ("", 0.0))', "text, after = WARN[word]")], "TC-LOK-1"),
    Bug("The new look comes with the start file of the race, too", "race_car.py", [('if os.environ.get("RACE_LOOK"):', "if True:")], "TC-LOK-3"),
    Bug("A fault in the new look ends the window", "race_car.py", [("                return self.look.draw(img, *words, live=live, laptop=laptop())\n            except Exception as e:", "                return self.look.draw(img, *words, live=live, laptop=laptop())\n            except KeyError as e:")], "TC-LOK-4"),
    Bug("The film of the new look has the shape of the plain window", "race_car.py", [("self.size, self.dir = size, HERE", "self.size, self.dir = (WIDE // 2, HIGH // 2), HERE"), ('"overlay.mp4"), code, 25, size)', '"overlay.mp4"), code, 25, self.size)')], "TC-LOK-5"),
    Bug("A car that stands is stopped again and again, as in Race Car 18", "race_driver.py", [("MOVES_S = 0.1 ", "MOVES_S = 9.0 ")], "TC-TRN-16"),
    Bug("Backwards the wheels stay at the stop when a line holds them, as until Race Car 18", "race_driver.py", [('held = back["stuck"] or self.t_move is not None and t - self.t_move > HANGS_S', 'held = back["stuck"]')], "TC-INS-17"),
    Bug("A corrected tilt wipes the road ahead that the lines have shown, as until Race Car 19", "lane.py", [("        self.keep_fore(move, *before)\n", "        self.fore[:] = 0.0\n")], "TC-TLT-8"),
    Bug("The first lap is fast, however little of the road is known, as until Race Car 19", "race_driver.py", [("SEEN = (3.0, 6.0, 26.0) ", "SEEN = (3.0, 6.0, 90.0) ")], "TC-DRV-28"),
    Bug("A line further away is never followed, as until Race Car 19", "lane.py", [("WIDER = True ", "WIDER = False")], "TC-LAN-7"),
    Bug("A second row of dashes is not known", "lane.py", [("ROWS = True ", "ROWS = False")], "TC-LAN-8"),
    Bug("What another car covers counts as floor", "moved.py", [("if free is not None:", "if False:")], "TC-MOV-3"),
    Bug("Another car is taken for free road", "rival.py", [("        return bool(self.things) or self.z is not None\n", "        return False\n")], "TC-RIV-2"),
    Bug("The habits of the car in front are not used", "foresee.py", [("        return self.ring is not None and self.cm > ENOUGH * self.ring and self.net is not None\n", "        return False\n")], "TC-FOR-1"),
    Bug("What stands beside the road counts, too", "other.py", [("(beside < L + more) & (beside > -R - more)", "(beside < 99.0) & (beside > -99.0)")], "TC-OTH-2"),
    Bug("The eyes for other cars are always on", "race_driver.py", [('Others() if Others is not None and os.environ.get("RACE_OTHERS") == "1" else None', "Others() if Others is not None else None")], "TC-OTH-4"),
    Bug("The window does not say that it passes another car", "race_car.py", [('if info.get("car") and word in', 'if False and word in')], "TC-PLY-8"),
    Bug("However fast it is, it stops before the line and backs up, as until Race Car 20", "race_driver.py", [('if v > SLIDES[bool(road["hard"][j])]:', "if False:")], "TC-TRN-17"),
    Bug("It goes into every gear on a road with a turn that is too tight, as until Race Car 20", "race_driver.py", [("HARD_TOP = 4 ", "HARD_TOP = 6 ")], "TC-TRN-18"),
    Bug("It takes gear 6 with as little room as gear 5", "race_driver.py", [("EASY_FIRST, EASY_TOP, EASY_ROOM = 4, 6, 1.4 ", "EASY_FIRST, EASY_TOP, EASY_ROOM = 4, 6, 0.8 ")], "TC-TRN-19"),
    Bug("In the first lap it pushes hard although it hardly sees its road, as until Race Car 22", "race_driver.py", [("and self.few >= NO_PUSH[2]", "and self.few >= 99")], "TC-DRV-29"),
    Bug("After it backed up it creeps for 45 cm, as until Race Car 22", "race_driver.py", [("SLOW_CM, SLOW = 25.0, 0.72", "SLOW_CM, SLOW = 45.0, 0.72")], "TC-DRV-30"),
    Bug("Beside its planned way it gets slower, however far the lines are, as until Race Car 23", "race_driver.py", [("return float(np.interp(min(left - max(side, soon), right + min(side, soon)), FREE_CM, (1.0, 0.0)))", "return 1.0")], "TC-DRV-31"),
    Bug("Beside its planned way it never gets slower, not even near a line", "race_driver.py", [("return float(np.interp(min(left - max(side, soon), right + min(side, soon)), FREE_CM, (1.0, 0.0)))", "return 0.0")], "TC-DRV-31"),
    Bug("Two looks at something stop the first lap, as in Race Car 23", "rival.py", [("FIRST_SIGHT = 4, 9.0, 0.13", "FIRST_SIGHT = 0, 9.0, 0.13")], "TC-RIV-7"),
    Bug("A car that stands beside us drives off, and the program ends with an error, as in Race Car 22 and 23", "rival.py", [("self.side, self.bad, self.out = 1 if side > q.d else -1, 0, W[\"i0\"] + W[\"c\"]      # out: when", "self.side, self.bad = 1 if side > q.d else -1, 0      # out: when")], "TC-RIV-8"),
    Bug("Before the start the panel with the keys covers the road", "look.py", [("SIDE, SOFT = (24, 92, 330)", "SIDE, SOFT = (424, 92, 330)")], "TC-LOK-6"),
    Bug("Past another car it plans only 0.8 cm of room to the line, as until Race Car 22", "rival.py", [("APART, LINE = 0.6, 2.1", "APART, LINE = 0.6, 0.8")], "TC-RIV-6"),
    Bug("It stays in gear 6 after a lap that came too near to a line", "race_driver.py", [('leg["least"] <= CLEAN and not self.down:', 'leg["least"] <= -9.0 and not self.down:')], "TC-TRN-20"),
    Bug("It stays in gear 6 although it came over a line", "race_driver.py", [("if self.auto and self.gear > self.top and not self.down:", "if self.auto and self.gear > 9 and not self.down:")], "TC-TRN-20"),
    Bug("Gear 6 takes the bends faster than the tyres hold, as until Race Car 26", "race_driver.py", [('dict(name="flat out", learn=(22.0, 32.0), race=(47.0, 90.0))', 'dict(name="flat out", learn=(22.0, 32.0), race=(53.0, 90.0))')], "TC-TRN-21"),
    Bug("A car that creeps along is remembered for the next lap, as in Race Car 24", "rival.py", [("and q.usual < STOOD_V and", "and")], "TC-RIV-9"),
    Bug("No lap counts for the gear while another car may be near, as until Race Car 25", "rival.py", [("dict(road, v=self.slower[1], same=True)", "dict(road, v=self.slower[1])")], "TC-RIV-10"),
    Bug("It stays slow for 30 s after another car, as until Race Car 25", "rival.py", [("MET_LAPS = 2.0 ", "MET_LAPS = 99.0 ")], "TC-RIV-11"),
    Bug("It stops 1 cm before a person", "rival.py", [("STOPS_FOR, PERSON_V = 11.0, 52.0", "STOPS_FOR, PERSON_V = 1.0, 52.0")], "TC-RIV-12"),
    Bug("It forgets how broad a cone is", "rival.py", [('half = min(max(h, CONE[0]) + CONE[1], CONE[2]) if q["kind"] == "object"', 'half = -2.0 if q["kind"] == "object"')], "TC-RIV-13"),
    Bug("Where no road is known it ends with an error, as until Race Car 25", "lane.py", [("if len(S) > 1 else self.at, 1.0)", "if len(S) > 1 else 0.0, 1.0)")], "TC-LAN-9"),
    Bug("A cone is too slim to be seen, as until Race Car 25", "small.py", [("SMALL = 0.8, 3.4", "SMALL = 2.0, 3.4")], "TC-SMA-1"),
    Bug("A red mark on the paper is a cone", "small.py", [("HIGH, HIGH_NEAR = 1.0, 1.3", "HIGH, HIGH_NEAR = 0.0, 0.0")], "TC-SMA-3"),
    Bug("Two strokes at the far edge of the board are a person", "small.py", [("STANDS = 0.33 ", "STANDS = 0.0 ")], "TC-SMA-4"),
    Bug("The eyes for cones and people are always on", "other.py", [('if os.environ.get("RACE_SMALL") == "1":', "if True:")], "TC-SMA-5"),
    Bug("Three looks at two legs are a person", "other.py", [("FOUR, LEGS_S = 4, 0.45", "FOUR, LEGS_S = 3, 0.45")], "TC-SMA-6"),
    Bug("With ink between its legs a person is a car", "small.py", [("OPEN = 0.80", "OPEN = 0.45")], "TC-SMA-7"),
    Bug("It stays in gear 6 although it is slower there, as until Race Car 26", "race_driver.py", [("took >= self.took.get(self.gear - 1, 99.0)", "took >= 99.0")], "TC-TRN-22"),
    Bug("A lap behind another car speaks against the gear", "race_driver.py", [('leg["alone"] = leg["alone"] and self.note[2] is road', 'leg["alone"] = True')], "TC-TRN-22"),
    Bug("The report of an extra runs the tests of the race program", "../tools/test_report.py", [("part, inside if inside.is_dir() else ROOT / part, arguments[1:]", "part, ROOT / \"tests\", arguments[1:]")], "TC-COD-8"),
]

# =====================================================================
# PUBLIC
# =====================================================================


def try_bug(bug: Bug, red_before: set[str]) -> str:
    """Plants one bug and runs its test. red_before: the tests that fail without any bug. Returns the test that found it, or why none did."""
    if not WINDOW and bug.finder.startswith(WINDOW_TESTS):
        return "not tried: needs the window"
    if bug.finder in red_before:
        return f"**{bug.finder} IS RED WITHOUT THE BUG**"
    try:
        return bug.finder if bug.finder in red_tests({bug.finder}, bug) else "**NOT CAUGHT**"
    except ValueError as error:
        return f"**NOT PLANTED**: {error}"


def red_tests(wanted: set[str], bug: Bug | None) -> set[str]:
    """Runs these tests in a copy of the project, with a bug or without one. Returns those that failed, like "TC-LNK-2"."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name in PARTS:
            shutil.copytree(ROOT / name, Path(folder) / name, ignore=shutil.ignore_patterns("__pycache__", "Drives"))
        if bug:
            plant(bug, Path(folder) / "race_car" / bug.file)
        more, said = dict(EX4_ON_DEMAND="1", EX4_PROCESSES=str(DRIVES)) if bug or len(wanted) <= FEW else {}, ""
        for tests in sorted({lies_in(name) for name in wanted}):
            here = sorted(name for name in wanted if lies_in(name) == tests)
            only = [part for name in here for part in ("-k", f"test_{name.lower().replace('-', '_')}_")]
            run = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", tests, *only, *["-f"] * bool(bug)], cwd=folder, stdin=subprocess.DEVNULL,
                                 capture_output=True, encoding="utf-8", errors="replace", timeout=LONGEST_S if bug else FIRST_S, check=False, env={**os.environ, **more})
            if not re.search(r"^Ran [1-9]", run.stderr, re.M):
                raise RuntimeError(f"{', '.join(here)} did not run:\n{run.stderr[-1000:]}")
            said += run.stderr
    return {short(name) for name in re.findall(r"^(?:FAIL|ERROR): (\w+)", said, re.M)}


# =====================================================================
# HELPERS
# =====================================================================


def lies_in(test: str) -> str:
    """TC-MAN-3 -> manual_car, TC-SGN-1 -> signs/tests, TC-LNK-2 -> tests"""
    return OWN_FOLDER.get(test.rsplit("-", 1)[0], "tests")


def plant(bug: Bug, file: Path) -> None:
    """Changes the text of one program file. Raises ValueError when the right text is not in it exactly once: then the program is newer than this list."""
    text = file.read_text(encoding="utf-8")
    for right, wrong in bug.changes:
        if text.count(right) != 1:
            raise ValueError(f"{bug.file} was changed, adapt this bug in tools/planted_bugs.py")
        text = text.replace(right, wrong)
    file.write_text(text, encoding="utf-8", newline="\n")


def short(name: str) -> str:
    """test_tc_lnk_2_every_packet_is_right -> TC-LNK-2"""
    parts = name.split("_")
    return "-".join(parts[1:4]).upper() if parts[:2] == ["test", "tc"] else name


def main() -> int:
    """Tries the bugs whose numbers are given, or all of them. Returns the exit code."""
    words = sys.argv[1:]
    bugs = [Bug(*q) for q in EXTRAS[words.pop(0)]] if words and words[0] in EXTRAS else BUGS
    chosen = [int(q) for q in words] or list(range(1, len(bugs) + 1))
    red_before = red_tests({bugs[k - 1].finder for k in chosen if WINDOW or not bugs[k - 1].finder.startswith(WINDOW_TESTS)}, None)
    print(f"without a bug these tests are red: {', '.join(sorted(red_before)) or 'none'}", flush=True)
    table, all_caught = ["| # | Bug | Planted in | Found by |", "|---|---|---|---|"], True
    with ThreadPoolExecutor(AT_ONCE) as several:
        for k, found in zip(chosen, several.map(lambda k: try_bug(bugs[k - 1], red_before), chosen)):
            bug = bugs[k - 1]
            all_caught &= "**" not in found
            print(f"bug {k}: {bug.name}: {found}", flush=True)
            table.append(f"| {k} | {bug.name} | `{bug.file.split('/')[-1]}` | {found} |")
    print("\n" + "\n".join(table))
    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
