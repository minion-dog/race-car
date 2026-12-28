"""The tight turns (TC-TRN): how tightly can this car really turn, what if it hangs on something, and what if the road is tighter than the car can? lane.py: curve(). race_driver.py: full_lock(), tightest(),
act(), best_way(), rescue().

On 27 Dec the real car turned with a radius of 17.5 to 18.3 cm to the left with its wheels at the stop. It believed 16.5. In a U-turn that is 4 cm too far out. So it measures the circle itself now.
And six times it stood on the thick outer line of a U-turn with its wheels at the stop and could not get away: with the wheels back at half it rolled on, with more throttle it did not.
On the pink board it steered too softly into the second sharp turn, in every lap (drive 032021), and in the U-turn of white board 1 it crossed the outer line in every lap (drive 031826).

Run only this file:  python -m unittest discover -s tests -p test_turns.py -v
"""

import copy
import functools
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next six)
import boards
import car_model
import lane
import line
import race_driver
import sim
from moments import AFTER_CM, GAP_CM, HALF_CM, STEP_CM, dashes_of, half_circle, knows, remembers
from simulations import WHEELS_CM, background, hang_in_a_turn

# =====================================================================
# CONSTANTS
# =====================================================================

LEFT, RIGHT = 0x00, 0xFF            # the wheels as far to the left and to the right as they go
WEAK, OFF = 0x98, 0x80              # some throttle, none
RADIUS = {LEFT: 17.9, RIGHT: 12.0}  # the circles that the car of this test drives: to the left as the real one on 27 Dec (cm)
SPEED = 20.0                        # the table of the steering was measured at this speed (cm/s)
RATE = 25                           # places of the car a second
EXACT = 0.02                        # so exactly the circle must be measured (share)
FAR_CM = 60.0                       # so far the car drives in a circle: more than half of a round
LEFT_OVER = 0.25                    # and then less than this share of its first mistake may be left: of the 8 % of 27 Dec that is 2 %
FREE_S = 1.0                        # so soon the car must drive again after it hung on something: earlier than it would back up
HANGS = {name: background(hang_in_a_turn, 1, name) for name in ("white1", "pink")}               # the two boards of the lab with U-turns
SHARP = 8.0, 8.5, 9.0               # turns that are sharper than the car can: radius of the middle of the road (cm)
NOT_WIDER, NO_ROAD = 1.03, 7.4      # the believed radius may be 3 % too large at the most, and never smaller than this: no board has such a road (cm)
MORE_CM = 0.25                      # so much more room to the lines the path must have around a too tight turn: half of what the program asks for
LEAST_CM = 3.5                      # and on a road with such a turn it never plans to come nearer to a solid line than this (cm)
EASY = "pink", "long"               # boards on which every turn fits
BARELY, SAFE = (1.2, 0.6), 2.4      # room between the middle of the car and the outer line at the worst point of the U-turn (cm): too little for the wheels (1.65), and enough for them
BEFORE_A_BEND = ("to the left", 1, 152, 0.0), ("to the right", -1, 196, 0.3)             # pink board: the side, cm along the road, and the car looks so far to the left of its way (rad)
FAST_V = 60.0                       # and it comes so fast (cm/s)
POINT_CM = 0.5                      # so far from each other are the points of a planned race. Its speeds: race_driver.STEP
WILL_BE_CM, NEAR_CM = 2.0, 3.0      # its middle will come to so many cm before the outer line, and 3 cm further on it is there
TOO_NEAR_CM = 1.0                   # and that is too near, everywhere (cm)
SOON_CM = 5.0                       # the wheels would come over the line after so many cm
IN_TIGHT_V = 26.0                   # the planned speed in a turn that is tighter than the car can (cm/s)
TIGHT_CM, WIDE_CM = 12.0, 40.0      # radius of a tight turn and of a gentle bend (cm)
FEW, ENOUGH = 3, 4                  # with fewer dashes in the picture than this the road ahead is only a guess
ASIDE_CM = 2.0                      # so far on the outer side of the road the last dash was seen, because it was read wrongly (cm). The road through it goes to the other side
KEEPS_CM = 9.0                      # after so many cm the wheels may follow that road all the same
HARDLY_CM = 0.5                     # read wrongly by only this, the road through it still goes to the same side, but far too gently (cm)
STOPS_V = 34.0, 45.0                # up to this speed it stops before a line and backs up: in an ordinary bend, and in the turn that is tighter than it can (cm/s)
OVER_CM = 1.0                       # its middle will come so far over the outer line (cm)
CALM_V, CALM_CM = 26.0, 14.0        # it is too fast to stop: then it wants at most so many cm/s for so many cm
WAYS = {"pink": (5, 6), "white1": (4,)}                    # in these gears a driver has worked out its way on the board
FOR_GEAR_6, NOT_FOR_6, A_LOT = 1.5, 1.3, 5.0               # so much room to the solid lines the middle of the car had in its last lap, at the least (cm)
TOO_LITTLE, JUST_ENOUGH = 0.7, 0.9  # and in gear 6: with so much room it goes back, with so much it stays (cm)
WORTH_IT = 0.01                     # by so much of the lap time gear 6 must be faster than gear 5, at the least
TYRES = 170.0                       # so hard the plan may pull the car sideways in a bend (cm/s2). The real tyres begin to slide at 200, and the car is often faster than its plan
BEST_S, WORSE_S, BETTER_S = 4.90, 5.05, 4.75               # its best lap in gear 5; a lap in gear 6 that was slower than that, and one that was faster (s)
ON_CM = 2.0                         # so far the car drives from one picture to the next (cm)
NOW = 1000.0                        # the clock of the made-up drives (s)

# =====================================================================
# PUBLIC
# =====================================================================


class CircleTest(unittest.TestCase):
    """The wheels are at the stop and the car drives a circle: from two places and directions on it follows how tight it is (R4, R6)."""

    def test_tc_trn_1_measures_its_circle(self) -> None:
        """TC-TRN-1: after 60 cm in a circle the car knows how tightly it turns, to the left and to the right, to 2 %."""
        for side, steer in enumerate((LEFT, RIGHT)):
            with self.subTest("left" if steer == LEFT else "right"):
                pieces, bend = driven(steer).stops[side]
                self.assertGreater(pieces, 2)
                self.assertAlmostEqual(1.0, bend * RADIUS[steer], delta=EXACT)

    def test_tc_trn_2_only_with_the_wheels_at_the_stop(self) -> None:
        """TC-TRN-2: it does not take another circle for this one: when the wheels are not at the stop, when it only rolls, and when it crawls, nothing is measured."""
        for name, drive in {"wheels not at the stop": dict(steer=0x44), "throttle off": dict(gas=OFF), "too slow": dict(v=8.0)}.items():
            with self.subTest(name):
                self.assertEqual([[0.0, 0.0], [0.0, 0.0]], driven(**drive).stops)

    def test_tc_trn_3_believes_what_it_measured(self) -> None:
        """TC-TRN-3: before the first circle it believes the table. Then it comes nearer to what it measured with every piece, and only on that side."""
        before, after, later = (race_driver.RaceDriver().limits(), driven(LEFT, far=15.0).tightest(), driven(LEFT).tightest())
        true = race_driver.SPARED / RADIUS[LEFT]                    # it plans with a bit less than the tightest bend
        self.assertEqual(list(before), race_driver.RaceDriver().tightest())
        self.assertGreater(before[0], after[0])
        self.assertGreater(after[0], later[0])
        self.assertLess(later[0] - true, LEFT_OVER * (before[0] - true))
        self.assertEqual(before[1], later[1], "it learned something about the other side")


class HangingTest(unittest.TestCase):
    """SIMULATION: something holds the car as long as its wheels are turned far (R4)."""

    def test_tc_trn_4_wheels_come_back(self) -> None:
        """TC-TRN-4: in a U-turn the car hangs on something with its wheels at the stop. It takes them back, gets free by itself before it would back up, and races on.

        Race Car 10 left the wheels at the stop and backed up after 1.7 seconds with the wheels at the other stop: two real drives stood there for 4 to 6 seconds.
        """
        for name, drive in HANGS.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertIsNotNone(drive["hung"], f"the wheels were never at the stop: {drive['story']}")
                self.assertIsNotNone(drive["free"], f"it never got free: {drive['story']}")
                self.assertLess(drive["free"], FREE_S, drive["story"])
                self.assertIsNone(drive["end"], drive["story"])


@functools.lru_cache(maxsize=None)
def ways_of(name: str) -> tuple[race_driver.RaceDriver, dict[int, dict], dict]:
    """Returns a driver that knows this board, its planned way for each gear of WAYS, and what it has learned about the lines until then."""
    driver, _ = knows(name)
    for gear in WAYS[name]:
        for _ in driver.best_way(gear, dict(race_driver.GEARS[gear - 1], **driver.other)):
            pass
    return driver, driver.plans, copy.deepcopy(driver.care)


def a_lap_later(name: str, gear: int, room: float, lap_s: float = BETTER_S, alone: bool = True) -> race_driver.RaceDriver:
    """Returns a driver that has just raced one whole lap in this gear without trouble, with this much room to the solid lines at the least (cm). It took lap_s seconds; its best lap in the gear below took BEST_S. alone: no other car was near."""
    driver, plans, care = ways_of(name)
    driver.plans, driver.care = {g: dict(way) for g, way in plans.items()}, copy.deepcopy(care)
    driver.gear, driver.g, driver.track = gear, dict(race_driver.GEARS[gear - 1], **driver.other), driver.plans[gear]
    driver.bad, driver.clean, driver.down, driver.redo, driver.more_job, driver.t_touch = {}, 0, False, False, None, 0.0
    driver.leg = dict(road=driver.track, way=driver.lane.way - driver.lane.ring - 1.0, least=room, t=None, began=NOW - lap_s, alone=alone, told=False)
    driver.took = {gear - 1: BEST_S}
    return driver


def picture_at(driver: race_driver.RaceDriver, along: float, aside: float = 0.0) -> None:
    """The next picture: the car is so far along its road (cm), on the middle of it or so far to the left (cm), and thinks about its gear."""
    road = driver.track
    x, y, th = (float(road[q][round(along / POINT_CM)]) for q in ("x", "y", "th"))
    driver.lane.at, driver.lane.X[:4] = along, (x - aside * math.sin(th), y + aside * math.cos(th), th, SPEED)
    driver.note = NOW, tuple(driver.lane.X), road, 0.0, "RACE", 0.0, 1.0
    driver.shift(NOW)


def gear_after(driver: race_driver.RaceDriver) -> int:
    """The car drives on for a whole lap, or until it takes another gear. Returns its gear then."""
    gear = driver.gear
    for along in np.arange(0.0, len(driver.track["x"]) * POINT_CM - ON_CM, ON_CM):
        picture_at(driver, float(along))
        if driver.gear != gear:
            break
    return driver.gear

class SharpTurnTest(unittest.TestCase):
    """The road is tighter than the car can (R2, R4, R6)."""

    def test_tc_trn_5_believes_the_sharp_turn(self) -> None:
        """TC-TRN-5: in the warm-up lap the dashes show a turn with a radius of 8 to 9 cm. The bend that the car works out from them is not wider than the true one, and never tighter than a road can be.

        Until Race Car 11 it cut off every bend at 10.5 cm. So it steered too little into a sharp turn, and ran out of it.
        """
        for radius in SHARP:
            with self.subTest(f"radius {radius} cm"):
                x, y, _ = half_circle(radius)
                at = np.arange(2.0, len(x) * STEP_CM, GAP_CM)
                bend = lane.curve(at, dashes_of(x, y, at), np.full(len(at), 0.2), at[0], at[-1], 0.5, 1.15 * GAP_CM)[3]
                self.assertLess(1 / np.abs(bend).max(), NOT_WIDER * radius)
                self.assertGreater(1 / np.abs(bend).max(), NO_ROAD)

    def test_tc_trn_6_gets_round_the_sharp_turn(self) -> None:
        """TC-TRN-6: SIMULATION without pictures: the car follows the dashes round half a circle to the right with a radius of 8 cm, as on the pink board. Its wheels stay on the road."""
        self.assertLess(swings_out(8.0), HALF_CM - WHEELS_CM, "cm from the dashes to the middle of the car, on the outer side")

    def test_tc_trn_7_more_room_around_it(self) -> None:
        """TC-TRN-7: the U-turn of white board 1 is tighter than the car can. Around it the planned path of the race keeps more room to the solid lines than it would without TIGHT_ROOM."""
        (tight, room, _), (_, before, _) = planned("white1"), planned("white1", 0.0)
        self.assertTrue(tight.any(), "no turn of this board is too tight, so this shows nothing")
        self.assertGreater(room[tight].min(), before[tight].min() + MORE_CM)

    def test_tc_trn_13_never_near_a_line_there(self) -> None:
        """TC-TRN-13: on a road with such a turn the planned path never comes nearer than 3.5 cm to a solid line, with the middle of the car, anywhere on the board.

        Until Race Car 17 the path pressed itself against the line before the turn, to make the turn wider: here it was 3.3 cm, in the simulation of a hand-drawn board 2.2. What the car believes about its place and the line can be wrong by just as much there.
        """
        (_, room, _) = planned("white1")
        self.assertGreater(room.min(), LEAST_CM - 0.1)

    def test_tc_trn_8_nothing_changes_elsewhere(self) -> None:
        """TC-TRN-8: on a road where every turn fits the path is exactly the same with TIGHT_ROOM and without it: the extra room would only cost time there."""
        for name in EASY:
            with self.subTest(name):
                (tight, _, path), (_, _, before) = planned(name), planned(name, 0.0)
                self.assertFalse(tight.any())
                self.assertTrue(np.array_equal(path, before), "the path has changed")

    def test_tc_trn_9_backs_up_for_its_wheels(self) -> None:
        """TC-TRN-9: in the race, 5 cm before the U-turn becomes too narrow. The middle of the car would stay inside, but not its wheels, even with the steering at the stop: it backs up. When the wheels fit too, it drives on.

        Until Race Car 11 only the middle counted: on 27 Dec the car crossed the outer line there in every lap (drive 031826).
        """
        driver, board = in_front_of_the_u_turn()
        ways = {least: into_the_u_turn(driver, board, least) for least in (BARELY, (99.0, SAFE))}
        self.assertTrue(backs_up(driver, ways[BARELY]), "its wheels come over the line and it drives on")
        self.assertFalse(backs_up(driver, ways[99.0, SAFE]), "it backs up although everything fits")

    def test_tc_trn_15_wider_when_it_is_fast(self) -> None:
        """TC-TRN-15: before two bends of the pink board. With the wheels at the stop and 20 cm/s the car gets round them. With 60 cm/s its middle would come over the outer line, because a fast car turns less: at 65 cm/s 0.7 of what it does at 20. So when it is fast it knows that this bend does not fit, and when it is slow it drives on. The car of the simulator says for each of them what would happen.

        At 60 cm/s it is too fast to stop there: from Race Car 21 on it goes on slowly instead (TC-TRN-17). Until Race Car 17 it reckoned with the circle of a slow car at every speed. SIMULATION, 15 races that begin quickly: it left the road 3 times instead of 10.
        """
        driver, board = knows("pink")
        for _ in driver.best_way(4, driver.g):
            pass
        plan = driver.plans[4]
        for name, side, begin, turned in BEFORE_A_BEND:
            x, y, way = (float(plan[q][int(begin / POINT_CM)]) for q in ("x", "y", "th"))
            place = x, y, way + turned
            for v, too_wide in ((SPEED, False), (FAST_V, True)):
                with self.subTest(name, speed=v):
                    driver.calm_to = -1.0
                    self.assertEqual(too_wide, runs_wide(board, place, side, v) > 0.0, "the car of the simulator")
                    self.assertEqual(too_wide, backs_up(driver, [place], side, v) or driver.calm_to > driver.cm)

    def test_tc_trn_14_not_too_early_there(self) -> None:
        """TC-TRN-14: in the race, in a turn that is tighter than the car can: when its middle will come to 2 cm before the outer line, the car drives on. When it will come to 1 cm before it, the car stops and backs up.

        Race Car 18 to 22 stopped there already 2.5 cm before the line. On the real white board 1 (28 Dec, drive 132941) two of the three back-ups in every lap came only from that. SIMULATION, a car that turns like the real one,
        12 races: 79 back-ups on the two white boards 1 became 56, and no race left the road.
        """
        driver, _ = in_front_of_the_u_turn()
        plan = driver.plans[4]
        for will_be, stops in ((WILL_BE_CM, False), (TOO_NEAR_CM, True)):
            with mock.patch.object(driver, "swing", lambda *_, room=will_be: (-room, NEAR_CM)):
                for piece in np.flatnonzero(plan["hard"])[::3]:
                    x, y, way = (float(plan[q][int((piece + 0.5) * race_driver.STEP / plan["scale"] / POINT_CM)]) for q in ("x", "y", "th"))
                    with self.subTest(f"{will_be} cm before the line", piece=int(piece)):
                        self.assertEqual(stops, backs_up(driver, [(x, y, way)]))

    def test_tc_trn_16_standing_is_nothing_to_stop(self) -> None:
        """TC-TRN-16: in this turn the car stands, with throttle: it has not moved for 0.2 s. There is nothing to stop any more, so it does not back up once again. A car that moved a moment ago does.

        Race Car 17 and 18 stopped a car that hung on the thick outer line again and again, so it never came to the half second of throttle after which the wheels come back. 2 of 12 cars that something held on that line never came free (simulation).
        """
        driver, _ = in_front_of_the_u_turn()
        plan = driver.plans[4]
        place = tuple(float(plan[q][int((np.flatnonzero(plan["hard"])[0] + 0.5) * race_driver.STEP / plan["scale"] / POINT_CM)]) for q in ("x", "y", "th"))
        driver.lane.command(999.0, LEFT, WEAK)
        with mock.patch.object(driver, "swing", lambda *_: (-TOO_NEAR_CM, NEAR_CM)):
            for stands, stops in ((0.05, True), (0.2, False)):
                with self.subTest(f"it has not moved for {stands} s"):
                    self.assertEqual(stops, backs_up(driver, [place], v=0.0, stands=stands))

    def test_tc_trn_17_too_fast_to_stop(self) -> None:
        """TC-TRN-17: in the race the car comes to a bend and works out that its middle will come over the outer line. With 35 cm/s in an ordinary bend, or 46 in the turn that is tighter than it can, it does not stop and back up. It wants at most 26 cm/s for the next 14 cm, and after an ordinary bend it is more careful there in the next laps. With 33 and 44 it backs up as before.

        On 28 Dec, on white board 1, Race Car 19 and 20 stopped from 52 cm/s with the wheels at the stop. That turned the real car round by 82 and by 107 degrees, and it stayed beside the road. The simulated car does not turn round when it stops, so no simulated drive shows it.
        """
        for name, limit, ordinary in (("an ordinary bend", STOPS_V[0], True), ("the turn that is too tight", STOPS_V[1], False)):
            driver, _ = in_front_of_the_u_turn()
            plan = driver.plans[4]
            piece = int(np.flatnonzero((plan["v"] > CALM_V + 5.0) & ~plan["tight"] if ordinary else plan["hard"])[0])
            place = tuple(float(plan[q][int((piece + 0.5) * race_driver.STEP / plan["scale"] / POINT_CM)]) for q in ("x", "y", "th"))
            driver.running, driver.track, driver.cm = True, plan, 100.0
            with self.subTest(name), mock.patch.object(driver, "swing", lambda *_: (OVER_CM, NEAR_CM)):
                self.assertTrue(backs_up(driver, [place], v=limit - 1.0), "slowly enough, and it does not back up")
                self.assertFalse(backs_up(driver, [place], v=limit + 1.0), "it stops although it is too fast for that")
                self.assertEqual(ordinary, bool(driver.care["slow"][piece] > 0.0), "more care at this place in the next laps")
                self.assertLessEqual(wants(driver, plan, place, limit + 1.0), CALM_V, "and it goes on fast")
                driver.cm += CALM_CM - 1.0
                self.assertLessEqual(wants(driver, plan, place, CALM_V), CALM_V, "not even 14 cm further on")
                if ordinary:
                    driver.cm += 2.0
                    self.assertGreater(wants(driver, plan, place, CALM_V), CALM_V, "it stays slow for ever")

    def test_tc_trn_18_not_above_gear_4(self) -> None:
        """TC-TRN-18: the car races in gear 4. On the pink board, where every turn fits, it begins to work out the way for gear 5. On white board 1 one turn is tighter than the car can: there it does not.

        In gear 5 it came to the other corners of that board with 52 cm/s, and both races of 28 Dec ended there (TC-TRN-17).
        """
        for name, higher in (("pink", True), ("white1", False)):
            driver, _ = knows(name)
            for _ in driver.best_way(4, driver.g):
                pass
            plan = driver.track = driver.plans[4]
            driver.gear, driver.lane.X[:4] = 4, (float(plan["x"][0]), float(plan["y"][0]), float(plan["th"][0]), SPEED)
            driver.note = NOW, tuple(driver.lane.X), plan, 0.0, "RACE", 0.0, 1.0
            driver.shift(NOW)
            with self.subTest(name):
                self.assertEqual(not higher, bool(plan["hard"].any()), "this board does not show it")
                self.assertEqual(higher, driver.more_job is not None and driver.more_job[0] == 5)

    def test_tc_trn_19_gear_6_on_an_easy_road(self) -> None:
        """TC-TRN-19: the car has raced a whole lap in gear 5 on the pink board, where every turn fits. When it always had 1.5 cm of room to the solid lines it takes gear 6, with 1.3 cm it does not. On white board 1, where one turn is tighter than the car can, it stays in gear 4, with as much room as it likes.

        Until Race Car 21 gear 6 was only there by hand.
        """
        for room, gear in ((FOR_GEAR_6, 6), (NOT_FOR_6, 5)):
            with self.subTest("pink", room=room):
                self.assertEqual(gear, gear_after(a_lap_later("pink", 5, room)))
        with self.subTest("white1"):
            driver = a_lap_later("white1", 4, A_LOT)
            self.assertTrue(driver.track["hard"].any(), "this board does not show it")
            self.assertEqual(4, gear_after(driver))
            self.assertIsNone(driver.more_job, "it works out the way for a higher gear")

    def test_tc_trn_20_back_from_gear_6(self) -> None:
        """TC-TRN-20: the car races in gear 6 on the pink board. After a lap in which its middle once had only 0.7 cm of room to a solid line it goes back to gear 5, with 0.9 cm it stays. And when its middle comes over a line it goes back at once, not after the lap."""
        for room, gear in ((TOO_LITTLE, 5), (JUST_ENOUGH, 6)):
            with self.subTest(room=room):
                self.assertEqual(gear, gear_after(a_lap_later("pink", 6, room)))
        with self.subTest("over the line"):
            driver = a_lap_later("pink", 6, A_LOT)
            driver.leg["way"] = driver.lane.way                                      # the lap has only begun
            ways, way = driver.plans, driver.track
            place = int(np.flatnonzero(~way["hard"] & ~way["tight"])[0])
            picture_at(driver, place * race_driver.STEP / way["scale"], float(way["wide"][0][place]) + OVER_CM)
            driver.plans = ways                                                      # it has worked out its ways again
            self.assertEqual(5, gear_after(driver))

    def test_tc_trn_21_gear_6_spares_the_tyres(self) -> None:
        """TC-TRN-21: on the pink board the plan of gear 6 never pulls the car sideways with more than 170 cm/s2, and its lap is still faster than the one of gear 5.

        Until Race Car 26 it was up to 200, where the real tyres begin to slide: on 28 Dec the car came 7 cm beside the middle in a right bend. In simulation with such tyres it left the road in 16 of 144 races, now in 1.
        """
        ways = ways_of("pink")[1]
        for gear in (5, 6):
            with self.subTest(gear=gear):
                self.assertLess(float((ways[gear]["v"] ** 2 * np.abs(ways[gear]["way"].bend)).max()), TYRES)
        lap = {gear: float((race_driver.STEP / ways[gear]["v"]).sum()) for gear in (5, 6)}
        self.assertLess(lap[6], (1.0 - WORTH_IT) * lap[5])

    def test_tc_trn_22_a_faster_gear_has_to_be_faster(self) -> None:
        """TC-TRN-22: every lap in gear 6 is a try, and the best lap in gear 5 is what it has to beat. That one took 4.90 s. After a lap of 5.05 s in gear 6 the car goes back to gear 5, after 4.75 s it stays. When another car was near in the slow lap it stays, too: that lap says nothing about the gear.

        On 28 Dec gear 6 was slower than gear 5 on the printed white board (5.5 against 5.1 s) and on the camel board (7.1 against 6.8 s), and until Race Car 26 the car stayed in it.
        """
        for lap_s, alone, gear in ((WORSE_S, True, 5), (BETTER_S, True, 6), (WORSE_S, False, 6)):
            with self.subTest(lap_s=lap_s, alone=alone):
                self.assertEqual(gear, gear_after(a_lap_later("pink", 6, A_LOT, lap_s, alone)))

    def test_tc_trn_10_not_slower_than_needed(self) -> None:
        """TC-TRN-10: where the U-turn of white board 1 is tighter than the car can, the plan of the race drives 26 cm/s, and nowhere on the board less.

        Until Race Car 13 it was 20: the car crept through the U-turn although it backs up there anyway. Faster is not better: with 32 it left the road more often (simulation, 20 races each).
        """
        tight, _, (_, _, speed) = planned("white1")
        self.assertTrue(tight.any(), "no turn of this board is too tight, so this shows nothing")
        self.assertAlmostEqual(IN_TIGHT_V, speed[tight].min(), delta=0.5)
        self.assertGreater(speed.min(), IN_TIGHT_V - 0.5)

    def test_tc_trn_11_wheels_stay_on_their_side(self) -> None:
        """TC-TRN-11: in the warm-up lap, in the middle of a tight turn, there are only 3 dashes in the picture, and the road that is guessed from them goes to the other side. The wheels stay on their side, but not longer than 8 cm. With 4 dashes, or in a gentle bend, the car follows the road that it sees.

        On 27 Dec Race Car 13 and 14 both left the road in this way in their first lap.
        """
        for side, name in ((1, "to the left"), (-1, "to the right")):
            with self.subTest(name):
                stays = lambda driver: (driver.act(NOW)[0] < 0x80) == (side > 0)
                driver = in_a_turn(TIGHT_CM, FEW, side, ASIDE_CM)
                self.assertTrue(stays(driver), "three dashes, and the wheels went to the other side")
                driver.cm += KEEPS_CM
                self.assertFalse(stays(driver), "it never lets go of this side")
                self.assertFalse(stays(in_a_turn(TIGHT_CM, ENOUGH, side, ASIDE_CM)), "it sees enough of the road and does not follow it")
                self.assertFalse(stays(in_a_turn(WIDE_CM, FEW, side, ASIDE_CM)), "in a gentle bend it does not follow the road")

    def test_tc_trn_12_all_the_way_and_slowly(self) -> None:
        """TC-TRN-12: at the same place, 3 dashes in the picture, the road that is guessed from them goes on to the right side, but too gently. The others left the picture on the inner side, so the road is further in: the wheels go all the way to that side, and the car drives as slowly as in its tightest turns. After 8 cm, or with 4 dashes, it follows the road that it sees.

        Until Race Car 16 the wheels went back in the middle of the turn, and the car got faster there (simulation: from 21 to 34 cm/s, and then off the road).
        """
        for side, stop in ((1, LEFT), (-1, RIGHT)):
            with self.subTest("to the left" if side > 0 else "to the right"):
                driver, sees_more = in_a_turn(TIGHT_CM, FEW, side, HARDLY_CM), in_a_turn(TIGHT_CM, ENOUGH, side, HARDLY_CM)
                self.assertEqual(stop, driver.act(NOW)[0])
                self.assertLessEqual(driver.goal, driver.g["learn"][0], "cm/s, and it does not see where it drives")
                driver.cm += KEEPS_CM
                self.assertNotEqual(stop, driver.act(NOW)[0], "it never lets go")
                self.assertNotEqual(stop, sees_more.act(NOW)[0], "it sees enough of the road and does not follow it")


# =====================================================================
# HELPERS
# =====================================================================


def driven(steer: int = LEFT, gas: int = WEAK, v: float = SPEED, far: float = FAR_CM) -> race_driver.RaceDriver:
    """A car drives `far` cm in a circle, always with this command. Returns its driver, who was told every place on the way."""
    driver, bend = race_driver.RaceDriver(), lane.grip(v) * (1 if steer < 0x80 else -1) / RADIUS[LEFT if steer < 0x80 else RIGHT]      # the faster, the less it turns
    for k in range(int(far / v * RATE)):
        t = 1000.0 + k / RATE
        driver.lane.command(t, steer, gas)
        way = bend * v * k / RATE
        driver.full_lock(t, math.sin(way) / bend, (1 - math.cos(way)) / bend, way)
    return driver


def swings_out(radius: float) -> float:
    """The real driver in the warm-up lap and the car of the simulator on such a road. The driver knows where the dashes and the car are, it needs no pictures. Returns how far the middle of the car comes
    to the outer side of the dashes at the most (cm)."""
    x, y, way = half_circle(radius)
    at = np.arange(1.0, len(x) * STEP_CM, GAP_CM)
    driver = race_driver.RaceDriver()
    own, driver.running, driver.n_see, driver.road = driver.lane, True, 0, None
    remembers(own, dashes_of(x, y, at), at, 10.0)
    car, t, out, near = car_model.new(own.at, 0.0, 0.0, v=SPEED), 1000.0, 0.0, 0
    while near < len(x) - AFTER_CM / STEP_CM and t < 1010.0:
        own.X[:5], own.car.t = [car[q] for q in ("x", "y", "th", "v", "k")], t
        own.where()
        driver.road = None
        driver.follow(t, t)
        steer, gas, _ = driver.act(t)
        for _ in range(7):                                          # 0.035 s: the next picture
            car = car_model.step(car, steer, gas, sim.STEP)
        t += 7 * sim.STEP
        middle = car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])
        near = int(np.hypot(x - middle[0], y - middle[1]).argmin())
        out = max(out, math.cos(way[near]) * (middle[1] - y[near]) - math.sin(way[near]) * (middle[0] - x[near]))
    if near < len(x) - AFTER_CM / STEP_CM:
        raise ValueError("the car never came round")
    return out


def in_a_turn(radius: float, seen: int, side: int, aside: float) -> race_driver.RaceDriver:
    """Returns the driver in its warm-up lap, in the middle of a turn: radius in cm, side 1 = to the left, -1 = to the right. It needs no pictures: it has seen six dashes behind it, and one 4.5 cm ahead that lies
    `aside` cm too far on the outer side. In the picture there are `seen` dashes."""
    driver, at = race_driver.RaceDriver(), np.arange(-5, 2) * GAP_CM
    own, way = driver.lane, at / radius
    x, y = radius * np.sin(way), radius * (1 - np.cos(way))
    x[-1], y[-1] = x[-1] + aside * math.sin(way[-1]), y[-1] - aside * math.cos(way[-1])
    driver.running, driver.k_now, driver.cm, driver.marks = True, side / radius, 100.0, [None] * seen
    driver.turns.extend((NOW - k / RATE, side * SPEED / RATE / radius, SPEED) for k in range(20, -1, -1))
    remembers(own, np.stack([x, side * y], 1), at + 30.0, 30.0)
    own.X[:5], own.car.t = [0.0, 0.0, 0.0, SPEED, side / radius], NOW
    own.where()
    driver.follow(NOW, NOW)
    return driver


@functools.lru_cache(maxsize=None)
def planned(name: str, room: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plans the way of the race on this board, room = with another TIGHT_ROOM. Returns for every piece of it: is it near a turn that is too tight, the room between the middle of the car and the nearer
    solid line of the true board (cm), and the way itself with its speeds."""
    driver, board = knows(name)
    with mock.patch.object(race_driver, "TIGHT_ROOM", race_driver.TIGHT_ROOM if room is None else room):
        for _ in driver.best_way(4, driver.g):
            pass
    plan = driver.plans[4]
    way = plan["way"]
    middle = np.stack([way.X + sim.MIDDLE * np.cos(way.H), way.Y + sim.MIDDLE * np.sin(way.H)], 1)
    near = np.array([np.hypot(*(board.mid - q).T).argmin() for q in middle])
    side = ((middle - board.mid[near]) * board.normal[near]).sum(1)
    return np.array(plan["tight"]), np.minimum(board.half_left[near] - side, board.half_right[near] + side), np.array([way.X, way.Y, plan["v"]])


def in_front_of_the_u_turn() -> tuple[race_driver.RaceDriver, sim.Board]:
    """Returns a driver that has learned white board 1 and planned its race there, and the board."""
    driver, board = knows("white1")
    driver.stops[0] = [9.0, driver.limits()[0] / race_driver.SPARED]               # it has measured its circle to the left: just as the table says
    for _ in driver.best_way(4, driver.g):
        pass
    return driver, board


def into_the_u_turn(driver: race_driver.RaceDriver, board: sim.Board, least: tuple[float, float]) -> list[tuple[float, float, float]]:
    """Looks for a way into the U-turn of this board with the wheels at the left stop on which the middle of the car keeps so much room to the outer line at the worst point (most, least, in cm).

    Returns the places on it (x, y, direction), one every half cm, up to SOON_CM before the wheels come over the line, or up to the worst point when they never do. All of it from the true board.
    """
    bend = driver.tightest()[0]
    sharp = int(np.argmax(boards.bend(board.mid)))                  # the U-turn is the tightest turn to the left
    for begin in range(sharp - int(35 / board.step), sharp):
        for side in np.arange(-3.0, 3.1, 0.25):
            way = float(board.way[begin % board.n])
            x, y = board.mid[begin % board.n] + side * board.normal[begin % board.n] - sim.MIDDLE * np.array([math.cos(way), math.sin(way)])
            places, room = [], []
            for _ in range(80):
                middle = np.array([x + sim.MIDDLE * math.cos(way), y + sim.MIDDLE * math.sin(way)])
                i = int(np.hypot(*(board.mid - middle).T).argmin())
                left = float((middle - board.mid[i]) @ board.normal[i])
                if left > 0 and math.sin(way - board.way[i]) > 0.15:
                    break                                           # it has come round
                places.append((x, y, way))
                room.append(float(board.half_right[i]) + left)
                way += 0.5 * bend
                x, y = x + 0.5 * math.cos(way), y + 0.5 * math.sin(way)
            if room and least[0] >= min(room) >= least[1] and room[0] > 3.0:
                end = next((k for k, q in enumerate(room) if q < WHEELS_CM), int(np.argmin(room)) + int(SOON_CM / 0.5))
                return places[:max(end - int(SOON_CM / 0.5), 0) + 1]
    raise ValueError("there is no such way on this board")


def wants(driver: race_driver.RaceDriver, plan: dict, place: tuple[float, float, float], v: float) -> float:
    """Returns the speed that the car wants with its next command: in the race, at this place, now this fast (cm/s)."""
    driver.note = NOW, (*place, v, 0.0, 1.0, 1.0, 0.0), plan, 0.0, "RACE", 0.0, 1.0
    driver.act(NOW)
    return driver.goal


def runs_wide(board: sim.Board, place: tuple[float, float, float], side: int, v: float) -> float:
    """The car of the simulator begins at this place with v cm/s, its wheels are at the stop (side 1 = left) and it gets slower as its plan does. Returns how far its middle comes over the outer line (cm, less than 0 = it does not)."""
    steer, most, gone = (RIGHT, LEFT)[side > 0], -math.inf, 0.0
    car = car_model.new(*place, v=v)
    car["line"] = [(-9.0, steer, WEAK)]                             # this command was sent long ago
    while gone < FAR_CM:
        car["v"] = max(math.sqrt(max(v ** 2 - 2 * line.GENTLY * gone, 0.0)), SPEED)
        car, gone = car_model.step(car, steer, WEAK, sim.STEP), gone + car["v"] * sim.STEP
        middle = np.array([car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])])
        k = int(np.hypot(*(board.mid - middle).T).argmin())
        out = -side * float((middle - board.mid[k]) @ board.normal[k])
        most = max(most, out - float((board.half_right if side > 0 else board.half_left)[k]))
        if out < 0.0 and side * math.sin(car["th"] - board.way[k]) > 0.15:
            break                                                   # it has come round
    return most


def backs_up(driver: race_driver.RaceDriver, places: list[tuple[float, float, float]], side: int = 1, v: float = SPEED, stands: float = 0.0) -> bool:
    """In the race the car drives along these places with this speed and its wheels at the stop (side 1 = left). stands: so long it has not moved (s). Returns if it begins to back up on the way."""
    middle = driver.lane.fine[0]
    for x, y, way in places:
        driver.lane.at = float(np.abs(middle - complex(x, y)).argmin()) * driver.lane.ring / len(middle)       # it knows where on the road it is
        driver.note = 1000.0, (x, y, way, v, 0.0, 1.0, 1.0, 0.0), driver.plans[4], None, "RACE"
        driver.back, driver.t_back, driver.t_move, driver.t_stop = None, -9.0, 1000.0 - stands, None
        driver.k_now = driver.k_way = side * driver.tightest()[side < 0]
        driver.place, driver.lane.quality, driver.lane.X[:4] = SimpleNamespace(lost=False), 1.0, (x, y, way, v)
        driver.astray, driver.ahead = (lambda _: 0), (lambda *_, now=(x, y, way, v): now)
        driver.rescue(1000.0)
        if driver.back is not None:
            return True
    return False


if __name__ == "__main__":
    unittest.main()
