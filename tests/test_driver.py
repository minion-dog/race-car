"""What the driver decides (TC-DRV): race_driver.py, and the rule that nothing about a board is stored. The drives are SIMULATION.

Run only this file:  python -m unittest discover -s tests -p test_driver.py -v
"""

import ast
import re
import unittest

import numpy as np

import helpers
import race_driver
import lane
from helpers import MOST_BACK, MOST_GAS, OLD_S, PROGRAM, STOP
from moments import BEFORE_CM, GAP_CM, HALF_CM, STEP_CM, half_circle, remembers
from real_look import INK_BESIDE
from runs import KNOCKED, LAB, NEW, NIGHT_LANE, PEN_RUNS_ON, USUAL_SIGHT
from simulations import (FLAT_V, ROOMS_CM, background, camera_pause, drive_from_the_side, drive_without_a_road, drive_without_pictures, first_lap, first_look, held_before_bends, planned_speeds,
                         throw_off)

# =====================================================================
# CONSTANTS
# =====================================================================

NO_PICTURES = background(drive_without_pictures, 5001, "rectangle")
NEVER_A_ROAD = background(drive_without_a_road, 5002, "rectangle", 0.0)
ROAD_GONE = background(drive_without_a_road, 5003, "oval", 4.0)
FROM_LEFT = background(drive_from_the_side, 5004, "rectangle", 1)
FROM_RIGHT = background(drive_from_the_side, 5004, "rectangle", -1)
THROWN = {"to the left": background(throw_off, 5008, "oval", 1), "to the right": background(throw_off, 5009, "rectangle", -1)}
HELD = {"rectangle": background(held_before_bends, 4601, "rectangle", 12.0), "pink": background(held_before_bends, 1, "pink", 12.0)}
PAUSES = {"rectangle": background(camera_pause, 4621, "rectangle", 1.5), "long": background(camera_pause, 1, "long", 1.5)}
SPEEDS = background(planned_speeds, 5721, "rectangle", 0.6)
WRONG_INK = {                                                       # G, and the driver has taken bright for dark or dark for bright. The seeds were written down before the first run
    "dark road, G at once": background(first_look, 5731, "triangle", USUAL_SIGHT, 0.0, look=NIGHT_LANE),
    "bright board, misled while it stood": background(first_look, 5732, "oval", USUAL_SIGHT, 0.0, misled=True),
}
FIRST_LAPS = {name: [background(first_lap, seed, name, older=older) for older in (False, True)] for name, seed in {"rectangle": 5771, "bean": 5772}.items()}        # the same car on the same board twice
TIGHT = LAB["white1"]                                               # its U-turn to the left is tighter than this car can turn: 16 cm at the least, where the middle of the road has less
DRIVE = NEW["rectangle"]                                            # the warm-up lap and a race
DELAYS = {"slowest car": NEW["S"], "quickest car": NEW["free, against the clock"]}
EVERY_RUN = {**LAB, **NEW, **KNOCKED, "pen runs on": PEN_RUNS_ON}

GIVE_UP_S = 6.0                     # nothing seen for this long: the car must have stopped for good (R7)
CREEP_LEAST_CM = 15.0               # a car that has seen its road has driven at least so far two seconds later
CREEP_CM = 40.0                     # and it must not have gone further than this without ever seeing a road
CREEPS_S, NO_LINE_S = 9.0, 2.5       # G, and it sees no row of dashes: so long it creeps on along solid lines, and so long without a line in the picture (s)
U_TURN_CM, ENTRANCE_CM = 12.0, -6.0                                # radius of a U-turn, and the car stands so far behind its beginning (minus = before it) (cm)
SHARP_CM, IN_IT_CM = 9.0, 2.0       # the same with a turn that is tighter than the car can to the left (cm)
SIGHT_CM = 36.0                     # so far the camera sees a solid line here (cm)
ACROSS_CM, BEGUN = 16.0, 0.04       # a line right ahead, across the whole road (cm), and the bend with which the car has begun to creep (1/cm)
NOW = 1000.0                        # the clock of the made-up moments (s)
LET_GO = 0x88                       # with this much throttle or less the motor does nothing, and the car brakes hard
TURN_V = 20.0                       # a usual speed for a U-turn (cm/s)
BACK_AFTER_S = 6.0                  # so long after a hit from the side the car must be back on the road and race again
BESIDE_CM = 45.0                    # and never further than this in one go with its middle beside the road. That is what it needs to come round by itself: 10 cm until the wheels obey,
                                    # 11 cm until it looks along the road again, 23 cm until it is back on it, with the circle of 17.6 cm that it turns to the left
BACK_AT_SPEED_S = 0.6               # so long after something held it the car must drive 3/4 of its planned speed again. With just the throttle that holds the planned speed it would take
                                    # this long (0.15 s until the motor obeys, then a time constant of 0.4 s). Race Car 8 needed up to 0.72 s: its throttle was lower than that
STANDS_AFTER_S = 1.0                # so soon after the last picture the car must stand
FRESH_S = 0.15                      # a picture that is not older than this is a usual one: here nothing is slower
HOLE_S = 0.25, 0.35                 # so long were the holes in the WiFi in the real drives. The car must be slower then, but not nearly stand
SLOWER, SLOWEST = 0.95, 0.4         # slower = less than this share of the planned speed, but not less than this one
LEAST_SURE = 0.8                    # a car that is not sure of its place drives at most this share of the planned speed
UNDERSTANDS_S = 2.5                 # so soon after G it must have found out what is ink and what is road: later it would stop
ROLLS_S = OLD_S + 0.3               # and it may not go further than it drives in this time: OLD_S until the throttle goes off, 0.2 s until the car obeys, 0.1 s of rolling
ON_AGAIN_CM = 60.0                  # so far it must have driven 6 seconds after the pictures came again
KNOWS_PLACE_CM = 4.0                # and it must know its place that well: the way from one dash to the next
DELAY_ERROR_S = 0.02                # so well the driver must know the delay of the steering: at 50 cm/s the car drives 1 cm in this time
SOONER = 0.9                        # the first lap must take less than this share of the time that it takes with the older speeds
FIRST_V, FIRST_BEND_V = 60.0, 35.0  # what the first lap wants on a straight, and at least in a bend with a radius of 18 cm (cm/s). Until Race Car 17 it was 54 and 32
SLOW_V, HARDLY_V = 21.0, 10.0        # a car that comes out of a tight bend, and one that hardly moves (cm/s)
BLIND_N, MORE_V = 2, 7.0             # so many pictures with at most one dash, and then at most the throttle for so much more speed (cm/s)
TIGHTER = 1 / 12.0                   # the bend for which its wheels are turned (1/cm)
ROAD_CM = 100.0                     # the road of wants(): so much of it is known (cm)
SHORT_CM, SHORT_V = 22.0, 26.0      # and in TC-DRV-28 only so much, that is 12 cm ahead of the rear axle. The picture begins 8 cm before it. Then it may want no more than this (cm/s)
CURVED = 0.055                      # and its bend, a radius of 18 cm (1/cm)
MOST_NUMBERS = 30                   # the longest table of numbers that a program file may have; a stored board needs hundreds
PACKED = r"[A-Za-z0-9+/=]{60,}"     # packed data looks like this: 60 or more letters and digits without a space
CODE = {".py", ".bat"}              # what the program folder consists of
NETWORK, ITS_READER = "foresee.npz", "foresee"                      # and the one file with numbers: the small network that says what another car will do next. It knows no road, TC-FOR-2 looks into it. Only this file reads it
MADE_BY_DRIVING = {"Drives", "__pycache__"}                         # what a drive leaves there: the recordings, never read again
READERS = {"open", "imread", "load", "loadtxt", "genfromtxt", "fromfile", "read_text", "read_bytes", "memmap", "VideoCapture"}     # ways to read a file

# =====================================================================
# PUBLIC
# =====================================================================


class SafetyTest(unittest.TestCase):
    """The car must stand when it should stand (R7)."""

    def test_tc_drv_1_stands_before_and_after(self) -> None:
        """TC-DRV-1: before G and after stop() the command is always: wheels straight, throttle off."""
        self.assertEqual((STOP, STOP), race_driver.RaceDriver().act(1000.0)[:2])
        self.assertEqual((STOP, STOP), DRIVE.result()["stopped"][:2])

    def test_tc_drv_2_no_picture_no_throttle(self) -> None:
        """TC-DRV-2: 0.45 seconds after the last picture the throttle goes off and stays off."""
        drive = NO_PICTURES.result()
        self.assertGreater(max(drive["before"]), STOP, "the car did not even drive before")
        late = [gas for age, gas in drive["after"] if age > OLD_S]
        self.assertGreater(len(late), 30)                           # without pictures a command goes out every 0.04 seconds
        self.assertEqual({STOP}, set(late))

    def test_tc_drv_3_never_saw_a_road(self) -> None:
        """TC-DRV-3: G without a road in the picture: the car creeps a little way, because then the dashes may show, and stops."""
        drive = NEVER_A_ROAD.result()
        self.assertGreater(max(gas for _, gas in drive["throttle"]), STOP)
        self.assertEqual({STOP}, {gas for t, gas in drive["throttle"] if t > GIVE_UP_S})
        self.assertLess(drive["far"], CREEP_CM)
        self.assertLess(drive["speed"], 0.5)

    def test_tc_drv_4_road_gone(self) -> None:
        """TC-DRV-4: the road disappears during a drive: the car says so and stops after some seconds."""
        drive = ROAD_GONE.result()
        self.assertGreater(drive["throttle"][0][1], STOP, "the car did not even drive before")
        self.assertIn("NO LINE", drive["words"])
        self.assertEqual({STOP}, {gas for t, gas in drive["throttle"] if t > GIVE_UP_S})
        self.assertLess(drive["speed"], 0.5)


class PutDownAtATurnTest(unittest.TestCase):
    """The car was put down right before a tight turn: after G its camera sees the solid lines, but no row of dashes. Made-up moments, the lines are given (R2, R7)."""

    def test_tc_drv_24_creeps_on_along_the_lines(self) -> None:
        """TC-DRV-24: the car sees the two solid lines of a U-turn and no road. It creeps on between them for up to 9 seconds, until the dashes come into the picture. When it does not even see a line, it stops after 2.5 seconds.

        Until Race Car 17 it always stopped after 2.5 seconds, and then it stood there for ever: 3 of 80 simulated starts, and once the real car (Race Car 10, 27 Dec, pink board).
        """
        self.assertAlmostEqual(CREEPS_S, creeps_for(lines_of_a_turn(U_TURN_CM, 1, ENTRANCE_CM)), delta=0.1)
        self.assertAlmostEqual(NO_LINE_S, creeps_for(None), delta=0.1)

    def test_tc_drv_25_as_tightly_as_it_can(self) -> None:
        """TC-DRV-25: between the lines of a sharp U-turn the creeping car turns its wheels as far as they go, to the left and to the right. When a line lies right ahead, nothing says where the road goes: then it keeps the side with which it has begun."""
        for side, name in ((1, "to the left"), (-1, "to the right")):
            with self.subTest(name):
                driver = race_driver.RaceDriver()
                driver.sides = lines_of_a_turn(SHARP_CM, side, IN_IT_CM)
                self.assertGreater(side * driver.free_way(), 0.98 * driver.tightest()[side < 0])
                driver.k_free, across = side * BEGUN, np.arange(-9.0, 9.5, 0.5)
                driver.sides = np.stack([np.full(len(across), ACROSS_CM), across])
                self.assertGreater(side * driver.free_way(), 0.0, "it turned to the other side")


class CarefulTest(unittest.TestCase):
    """What the driver does not know well makes it slower, not blind and not stiff (R7)."""

    def test_tc_drv_19_slower_when_the_picture_is_old(self) -> None:
        """TC-DRV-19: a hole in the WiFi. The older the newest picture is, the slower the car wants to drive, gently and never faster again before a new picture comes.

        Until Race Car 10 nothing changed for 0.3 seconds, then the throttle went off. That is braking: the car nearly stood when the pictures came back.
        """
        drive = SPEEDS.result()
        self.assertTrue(drive["raced"], drive["before"])
        speeds = [(age, goal / FLAT_V) for age, goal, _ in drive["old"] if age < HOLE_S[1]]
        self.assertTrue(all(share > 0.99 for age, share in speeds if age < FRESH_S - 0.05), "already slower with a usual picture")
        old = [share for age, share in speeds if age >= HOLE_S[0]]
        self.assertGreater(len(old), 3)
        self.assertLess(max(old), SLOWER)
        self.assertGreater(min(old), SLOWEST)
        self.assertEqual(sorted((share for _, share in speeds), reverse=True), [share for _, share in speeds], "faster again without a new picture")

    def test_tc_drv_20_slower_when_unsure(self) -> None:
        """TC-DRV-20: the driver is not sure where on its road it is: it wants less speed than its plan. When it is sure again, the whole of it."""
        drive = SPEEDS.result()
        self.assertTrue(drive["raced"], drive["before"])
        self.assertAlmostEqual(1.0, drive["sure"] / FLAT_V, delta=0.01)
        self.assertLess(drive["unsure"] / FLAT_V, LEAST_SURE)
        self.assertGreater(drive["unsure"] / FLAT_V, SLOWEST)

    def test_tc_drv_31_beside_its_way(self) -> None:
        """TC-DRV-31: in the race the car is 4 cm beside its planned way. With a line near it wants less speed until it is back on its way. With plenty of room to both lines it stays as fast as planned.

        Until Race Car 23 it got slower everywhere. On the printed white board (drive 145057, 28 Dec) it drove the left turn and the way out of it with 22 to 30 instead of 30 to 55 cm/s, 5 to 8 cm away from the lines.
        """
        drive = SPEEDS.result()
        self.assertTrue(drive["raced"], drive["before"])
        near, far = (drive["beside"][room] / FLAT_V for room in ROOMS_CM)
        self.assertLess(near, LEAST_SURE)
        self.assertGreater(near, SLOWEST)
        self.assertAlmostEqual(1.0, far, delta=0.02)

    def test_tc_drv_21_bright_or_dark_ink(self) -> None:
        """TC-DRV-21: while the car stood the driver has taken the road for ink and the ink for road, or it had no time to look. After G it finds that out by itself, before it gives up, and drives."""
        for name, start in WRONG_INK.items():
            with self.subTest(name):
                start = start.result()
                self.assertIsNotNone(start["saw"], f"it never saw the road: {start['story']}")
                self.assertLess(start["saw"], UNDERSTANDS_S, start["story"])
                self.assertGreater(start["far"], CREEP_LEAST_CM, start["story"])


class SteeringTest(unittest.TestCase):
    """The commands make sense."""

    def test_tc_drv_5_steers_back(self) -> None:
        """TC-DRV-5: a car that stands too far left and looks left steers to the right, and the other way round."""
        left, right = FROM_LEFT.result(), FROM_RIGHT.result()
        self.assertGreater(sum(left) / len(left), STOP + 5)
        self.assertLess(sum(right) / len(right), STOP - 5)

    def test_tc_drv_6_limits(self) -> None:
        """TC-DRV-6: every command of a drive is a whole number inside the limits, and the throttle goes backwards only while the car says BACK.

        Until Race Car 4 it never went backwards. The decision changed: the car may roll back when something threw it off the road or when it hangs on something.
        """
        for name, run in EVERY_RUN.items():
            commands = run.result()["commands"]
            with self.subTest(name):
                self.assertGreater(len(commands), 200)
                for steer, gas, word in commands:
                    self.assertIs(int, type(steer))
                    self.assertIs(int, type(gas))
                    least = MOST_BACK if word == "BACK" else STOP
                    self.assertTrue(0 <= steer <= 255 and least <= gas <= MOST_GAS, f"steering {steer}, throttle {gas} in {word}")

    def test_tc_drv_12_no_reverse_on_the_road(self) -> None:
        """TC-DRV-12: the car never rolls back in a normal lap. It may when its middle was over a solid line in the last second, or when a turn does not fit in one go: in the warm-up lap for its middle,
        on the learned road for its wheels.

        The second reason is new since Race Car 8, the wheels since Race Car 12: in the race the car crossed the outer line of the U-turn in every lap (drive 031826). Since Race Car 17 a turn does not fit in the
        warm-up lap either when its middle would come nearer than 1 cm to the line. The test does not take the program's word for it: simulations.does_not_fit() works out from the true board, the true place
        and the true turning circle how near the car would really have come. A car that backs up before a turn that it could have driven still fails here.
        """
        for name, run in EVERY_RUN.items():
            with self.subTest(name):
                self.assertEqual([], run.result()["needless"], "seconds: " + run.result()["story"])

    def test_tc_drv_13_back_on_the_road_after_a_hit(self) -> None:
        """TC-DRV-13: something throws the car off the road and turns it away from it: within 6 seconds it is on the road again and races on, and it never drives on beside the road.

        Until Race Car 11 the test also wanted to see the word BACK. But a car that comes back forwards by itself is quicker, and that is what we want. How it comes back is up to the driver.
        """
        for name, drive in THROWN.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["most"], 1.0, "it was not even off the road")
                self.assertIsNotNone(drive["on_again"], drive["story"])
                self.assertLess(drive["on_again"], BACK_AFTER_S, drive["story"])
                self.assertLess(drive["beside"], BESIDE_CM, f"cm in one go beside the road: {drive['story']}")
                self.assertLess(drive["beyond"], 0.0, f"off the road at the end: {drive['story']}")

    def test_tc_drv_15_turn_that_does_not_fit(self) -> None:
        """TC-DRV-15: in the warm-up lap comes a turn that is too tight for this car in one go: it begins to back up before its middle is over the line, comes round, and learns the whole road.

        The wheels and the motor answer 0.2 seconds late, so its middle may still get onto the painted line then, but not over the middle of it. The simulator counts from the inner edge.
        """
        run = TIGHT.result()
        words = [word for _, _, word in run["commands"]]
        warm_up = words[:words.index("RACE")] if "RACE" in words else words
        self.assertIn("BACK", warm_up, f"it never backed up: {run['story']}")
        too_far = [q for q in run["outs"] if q[0] < run["warm_up"] and (q[1] != "BACK" or q[2] > INK_BESIDE)]
        self.assertEqual([], too_far, run["story"])
        self.assertTrue(run["closed"], run["story"])
        self.assertEqual([], run["needless"], f"seconds of backing up although the turn did fit: {run['story']}")

    def test_tc_drv_16_pictures_stay_away(self) -> None:
        """TC-DRV-16: in the race no picture comes for one and a half seconds: the car stands soon. The pictures come again: it finds its place by itself and races on."""
        for name, drive in PAUSES.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["speed"], 15.0, "it was hardly driving before")
                self.assertEqual({STOP}, set(drive["late"]), "throttle without pictures")
                self.assertIsNotNone(drive["stood"], "it never stood")
                self.assertLess(drive["stood"], STANDS_AFTER_S)
                self.assertLess(drive["far"], ROLLS_S * drive["speed"], "cm")
                self.assertIsNone(drive["end"], drive["story"])
                self.assertGreater(drive["after"], ON_AGAIN_CM, drive["story"])
                self.assertIn("RACE", drive["words"], drive["story"])
                self.assertLess(drive["wrong"], KNOWS_PLACE_CM, drive["story"])


class ThrottleTest(unittest.TestCase):
    """The throttle before a bend. In drive 200600 (26 Dec) Race Car 8 almost stopped there in every lap: the plan got slower, so the throttle stayed low, although the car was already much slower than the plan."""

    def test_tc_drv_14_not_dying_before_a_bend(self) -> None:
        """TC-DRV-14: wherever the plan of the race gets slower something holds the car for a moment: it must be back at its planned speed soon, not only after the bend."""
        for name, drive in HELD.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreaterEqual(len(drive["slow_s"]), 3, f"too few bends to say anything: {drive['story']}")
                self.assertLess(max(drive["slow_s"]), BACK_AT_SPEED_S, f"seconds until it was as fast as planned: {[round(q, 2) for q in drive['slow_s']]}")

    def test_tc_drv_17_throttle_looks_at_what_comes(self) -> None:
        """TC-DRV-17: the plan falls from 35 to 25 cm/s within a quarter of a second. A car with 12 cm/s gets more throttle than the one for 25, a car with 25 gets just that one, a car with 35 less than the one for 35.

        Race Car 8 gave every car between 8 and 25 cm/s the throttle for 20 cm/s there. So a car that something had held never got away before the bend was over.
        """
        car = lane.Lane().car
        hold = {v: car.gas(v, 0.0) for v in (25.0, 35.0)}           # the throttle that holds this speed on a straight
        slow, right, fast = (throttle_after(car, v) for v in (12.0, 25.0, 35.0))
        self.assertGreater(slow, hold[25.0], "the throttle stays low although the car is already too slow")
        self.assertGreater(right, hold[25.0] - 1, "a car that is as slow as the plan wants it soon gets still slower")     # 1: the command is a whole number
        self.assertLess(fast, hold[35.0], "the car does not get slower before the bend")
        self.assertGreater(fast, LET_GO, "it lets go of the throttle, that is braking")

    def test_tc_drv_18_too_fast_into_a_tight_bend(self) -> None:
        """TC-DRV-18: the wheels are at the left stop and hold the car. When it is as slow as planned it gets more throttle for that. When it is 10 cm/s too fast it gets only what the slowest speed needs on a straight.

        Until Race Car 10 it always got the extra throttle, and came into the U-turns 10 to 25 cm/s too fast.
        """
        car, turn = lane.Lane().car, float(lane.BEND[0])
        right, fast = (throttle_after(car, v, goal=TURN_V, soon=TURN_V, bend=turn) for v in (TURN_V, TURN_V + 10.0))
        self.assertGreater(right, car.gas(TURN_V, turn) - 1, "too weak for this bend, the car would die in it")
        self.assertLess(fast, car.gas(race_driver.LEAST_V, 0.0) + 1, "it still pushes the car that is too fast")
        self.assertGreater(fast, LET_GO, "it lets go of the throttle, that is braking")


class FirstLapTest(unittest.TestCase):
    """The first lap may count: the 60 seconds can begin with it (R5, R6). So Race Car 13 drives it with 34 to 54 cm/s, not with 22 to 32, and Race Car 18 with 38 to 60."""

    def test_tc_drv_22_first_lap_is_faster(self) -> None:
        """TC-DRV-22: the same car on the same board, once as it is and once with the speeds of Race Car 12: now it races after less than 90 % of the time."""
        for name, drives in FIRST_LAPS.items():
            with self.subTest(name):
                now, older = (q.result() for q in drives)
                self.assertTrue(now["raced"], now["story"])
                self.assertTrue(older["raced"], older["story"])
                self.assertLess(now["seconds"], SOONER * older["seconds"], f"{now['story']}\n{older['story']}")

    def test_tc_drv_23_careful_again(self) -> None:
        """TC-DRV-23: a car that was off the road in its first lap, or hung on something, drives the rest of that lap with the slower speeds of its gear, on straights and in bends. So does one that learns its road once more in the middle of a race.

        Until Race Car 17 every back-up did that, also a stop before the line. That one does not count any more: TC-DRV-26.
        """
        slow, fast = race_driver.GEARS[race_driver.FIRST - 1]["learn"]
        for name, bend, usual in (("straight", 1e-6, fast), ("bend", CURVED, slow)):
            with self.subTest(name):
                self.assertGreater(wants(bend), 1.2 * usual, "the first lap is not faster than before")
                self.assertLessEqual(wants(bend, slips=1), fast)
                self.assertLess(wants(bend, slips=1), wants(bend))
                self.assertEqual(wants(bend, slips=1), wants(bend, again=True))


    def test_tc_drv_27_faster_once_more(self) -> None:
        """TC-DRV-27: in the first lap the car wants 60 cm/s on a straight and more than 35 cm/s in a bend with a radius of 18 cm.

        SIMULATION, 30 first laps: 14.6 s became 13.5 s, and the car left the road 3 times instead of 5. That goes only together with the better stop before a line (TC-INS-16 and TC-TRN-15).
        """
        self.assertAlmostEqual(FIRST_V, wants(1e-6), delta=0.5)
        self.assertGreater(wants(CURVED), FIRST_BEND_V)

    def test_tc_drv_28_not_faster_than_it_can_see(self) -> None:
        """TC-DRV-28: in the first lap the car knows only the next 12 cm of its road: right in front of a tight turn the dashes leave the picture. It wants no more than 26 cm/s then. With a meter of known road it is as fast as before.

        Until Race Car 19 the lowest limit was the speed for tight bends, 38 cm/s, however little it knew. So it came into a tight turn with 47 cm/s and 12 cm of known road (simulation).
        """
        self.assertLess(wants(1e-6, road=SHORT_CM), SHORT_V + 0.5)
        self.assertAlmostEqual(FIRST_V, wants(1e-6), delta=0.5)

    def test_tc_drv_29_no_hard_push_where_it_sees_nothing(self) -> None:
        """TC-DRV-29: in the first lap, in a bend, the car is slower than planned. When two pictures in a row show at most one dash, it gives no more throttle than belongs to 7 cm/s more than planned on a straight road.
        When it sees its road, or when it hardly moves, it pushes as before.

        On 28 Dec (drive 132941) it gave 193 of 200 for a tight bend with one dash in the picture. The bend was over, it jumped from 20 to 60 cm/s and came 13 cm too far out.
        """
        free, _ = push(0, SLOW_V)
        calm, limit = push(BLIND_N, SLOW_V)
        self.assertGreater(free, limit, "it does not push hard at all here, so this shows nothing")
        self.assertLessEqual(calm, limit)
        self.assertEqual(push(0, HARDLY_V)[0], push(BLIND_N, HARDLY_V)[0], "a car that hardly moves may push: otherwise it never gets going")

    def test_tc_drv_30_creeps_only_through_the_bend(self) -> None:
        """TC-DRV-30: in the first lap the car has backed up. For the next 25 cm it creeps, because a slow car turns more tightly. Then the bend is over, and it is as fast as before.

        Until Race Car 22 it crept for 45 cm. In the real drive 132941 (28 Dec) that were 13 of the 24 seconds of the first lap.
        """
        for far, creeps in ((20.0, True), (30.0, False)):
            with self.subTest(f"{far:.0f} cm after it backed up"):
                self.assertEqual(creeps, wants(1e-6, after=far) < 0.5 * FIRST_V)

    def test_tc_drv_26_a_stop_before_the_line_is_no_trouble(self) -> None:
        """TC-DRV-26: in the first lap the car has stopped before a line and backed up, because a turn did not fit in one go. It was never off the road: it drives on as fast as before, on straights and in bends.

        Until Race Car 17 the rest of that lap went with the slower speeds, and the race began a gear lower. In the real drive 181231 (27 Dec) that were 5 seconds.
        """
        for name, bend in (("straight", 1e-6), ("bend", CURVED)):
            with self.subTest(name):
                self.assertEqual(wants(bend), wants(bend, backs=1))


class NothingStoredTest(unittest.TestCase):
    """The car drives by its own camera only: nothing about any board is in the program (R1)."""

    def test_tc_drv_7_only_code_in_the_folder(self) -> None:
        """TC-DRV-7: the program folder has only code and the network of the forecast, and in the code there is no long table of numbers and no packed data."""
        strange = [q.name for q in PROGRAM.iterdir() if q.suffix not in CODE and q.name not in MADE_BY_DRIVING and q.name != NETWORK]
        self.assertEqual([], strange)
        for file in PROGRAM.glob("*.py"):
            text = file.read_text(encoding="utf-8")
            with self.subTest(file.name):
                self.assertLessEqual(longest_table(text), MOST_NUMBERS)
                self.assertIsNone(re.search(PACKED, text))

    def test_tc_drv_8_opens_no_file_while_driving(self) -> None:
        """TC-DRV-8: the driver opens no file while it drives."""
        self.assertEqual([], DRIVE.result()["files"])

    def test_tc_drv_9_cannot_read_files(self) -> None:
        """TC-DRV-9: the files that decide how to drive do not even contain a call that could read a file or a picture. One of them has one such call: it loads the network of the forecast when the program begins, and nothing else (TC-FOR-2)."""
        for name in driving_files():
            with self.subTest(name):
                self.assertEqual({"load"} if name == ITS_READER else set(), READERS & called_names((PROGRAM / f"{name}.py").read_text(encoding="utf-8")))


class RacingTest(unittest.TestCase):
    """What a quick and exact lap needs (R6)."""

    def test_tc_drv_10_never_lets_go(self) -> None:
        """TC-DRV-10: from the first throttle on, in the warm-up lap and in the race, the car never lets go of it on the road, only when no picture comes or when it backs up.

        Slowing down is gentle: less throttle, never none. Rolling back is new since Race Car 5, and the car says BACK then.
        """
        drive = DRIVE.result()
        words = [word for _, _, word in drive["commands"]]
        self.assertIn("RACE", words, drive["story"])
        first = next(k for k, (_, gas, _) in enumerate(drive["commands"]) if gas > LET_GO)
        let_go = [(k, gas, word) for k, ((_, gas, word), age) in enumerate(zip(drive["commands"], drive["ages"]))
                  if k > first and gas <= LET_GO and age < OLD_S and word != "BACK"]
        self.assertEqual([], let_go, f"number of the command, throttle, word, of {len(words)} commands")

    def test_tc_drv_11_knows_its_delay(self) -> None:
        """TC-DRV-11: after the warm-up lap the driver knows how late this car answers to the steering today."""
        for name, drive in DELAYS.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertAlmostEqual(drive["true_delay"], drive["delay"], delta=DELAY_ERROR_S, msg=drive["story"])


# =====================================================================
# HELPERS
# =====================================================================


def throttle_after(car, v: float, goal: float = 35.0, soon: float = 25.0, bend: float = 0.0) -> int:
    """Returns the throttle byte for a car that drives v cm/s while its plan goes from `goal` to `soon` (cm/s), with its wheels turned for this bend (1/cm), after ten commands with the same measured speed."""
    throttle = race_driver.Throttle()
    return [throttle.byte(goal, v, car, bend, k / 25, v, soon) for k in range(10)][-1]


def wants(bend: float, backs: int = 0, slips: int = 0, again: bool = False, road: float = ROAD_CM, after: float | None = None) -> float:
    """The real driver in its warm-up lap on a road that bends like this everywhere (1/cm). It knows its place and a meter of dashes, it needs no pictures. Returns the speed that it wants (cm/s).

    backs: so often it backed up in this lap, slips: so often because it was off the road or hung on something. again: it has a closed road already and learns it once more. road: so much of it is known (cm), the car stands 10 cm behind its beginning.
    after: it has backed up and has driven so far forward again (cm).
    """
    driver, at, t = race_driver.RaceDriver(auto=True), np.arange(1.0, road, GAP_CM), 1000.0
    own, driver.running, driver.backs, driver.slips = driver.lane, True, backs, slips
    remembers(own, np.stack([np.sin(bend * at) / bend, (1 - np.cos(bend * at)) / bend], 1), at, 10.0)
    own.X[:5], own.car.t = [np.sin(bend * own.at) / bend, (1 - np.cos(bend * own.at)) / bend, bend * own.at, TURN_V, bend], t
    own.track = object() if again else None
    own.where()
    if after is not None:
        driver.back = {"mine": True}
        driver.back = driver.go_on(t)
        driver.cm += after
    driver.follow(t, t)
    if after is not None:
        driver.act(t)
        return driver.goal
    return driver.note[3]


def push(few: int, v: float) -> tuple[int, int]:
    """The real driver in its warm-up lap on a road with a radius of 18 cm, its wheels turned for a tighter bend. few: so many pictures in a row had at most one dash in them. v: it drives so fast (cm/s).

    Returns the throttle that it gives, and the one that belongs to MORE_V more than it wants on a straight road.
    """
    driver, at, t = race_driver.RaceDriver(auto=True), np.arange(1.0, ROAD_CM, GAP_CM), 1000.0
    own, driver.running = driver.lane, True
    remembers(own, np.stack([np.sin(CURVED * at) / CURVED, (1 - np.cos(CURVED * at)) / CURVED], 1), at, 10.0)
    own.X[:5], own.car.t = [np.sin(CURVED * own.at) / CURVED, (1 - np.cos(CURVED * own.at)) / CURVED, CURVED * own.at, v, TIGHTER], t
    own.where()
    driver.follow(t, t)
    driver.few = few
    gas = driver.act(t)[1]
    return gas, int(round(own.car.gas(driver.goal + MORE_V, 0.0)))


def lines_of_a_turn(radius: float, side: int, start: float) -> np.ndarray:
    """Returns the two solid lines of half a circle as the camera sees them from a car that stands `start` cm behind the beginning of the turn: cm ahead of the camera, cm to the left. side: 1 = a turn to the left, -1 = to the right."""
    x, y, way = half_circle(radius, side)
    here, lines = int((BEFORE_CM + start) / STEP_CM), []
    for half in (HALF_CM, -HALF_CM):
        line = ((x - half * np.sin(way) - x[here]) + 1j * (y + half * np.cos(way) - y[here])) * np.exp(-1j * way[here]) - lane.AHEAD
        lines.append(line[(line.real > 3) & (np.abs(line) < SIGHT_CM) & (np.abs(line.imag) < 1.1 * line.real + 2)][::10])
    points = np.concatenate(lines)
    return np.stack([points.real, points.imag])


def creeps_for(lines: np.ndarray | None) -> float:
    """After G no picture shows a row of dashes, only these solid lines, or not even them. Returns how many seconds the throttle was on."""
    driver, last = race_driver.RaceDriver(), 0.0
    driver.running, driver.t_first, driver.sides = True, NOW - 1.0, lines
    for t in np.arange(0.0, 12.0, 0.04):
        driver.note = NOW + t, driver.lane.X.copy(), None, None, "NO LINE"
        last = t if driver.act(NOW + t)[1] > STOP else last
    return last


def longest_table(text: str) -> int:
    """Returns how many numbers the longest list, tuple or set in a Python text has, lists inside it included."""
    return max((numbers(q) for q in ast.walk(ast.parse(text)) if isinstance(q, (ast.List, ast.Tuple, ast.Set, ast.Dict))), default=0)


def numbers(node: ast.AST) -> int:
    """Counts the numbers in a piece of a Python text. Those in a formula with a variable, as in 3 * f ** 2, do not count: they are no data."""
    if isinstance(node, ast.BinOp) and any(isinstance(q, ast.Name) for q in ast.walk(node)):
        return 0
    return int(isinstance(node, ast.Constant) and isinstance(node.value, (int, float))) + sum(numbers(q) for q in ast.iter_child_nodes(node))


def called_names(text: str) -> set[str]:
    """Returns the names of all functions that a Python text calls: open(...) as well as np.load(...)."""
    calls = [q.func for q in ast.walk(ast.parse(text)) if isinstance(q, ast.Call)]
    return {q.id if isinstance(q, ast.Name) else q.attr for q in calls if isinstance(q, (ast.Name, ast.Attribute))}


def driving_files() -> list[str]:
    """Returns race_driver and every file of ours that it uses, found through the imports."""
    found, waiting = [], ["race_driver"]
    while waiting:
        name = waiting.pop()
        if name in found or not (PROGRAM / f"{name}.py").exists():
            continue
        found.append(name)
        for node in ast.walk(ast.parse((PROGRAM / f"{name}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                waiting += [q.name for q in node.names]
            elif isinstance(node, ast.ImportFrom):
                waiting.append(node.module or "")
    return found


if __name__ == "__main__":
    unittest.main()
