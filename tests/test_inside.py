"""The car stays inside the solid lines (TC-INS): R4. race_driver.py: guard(), crossing(), rescue(), rails(). Moments made up without pictures, and SIMULATION: nothing here is a result of the real car.

On 27 Dec Race Car 15 drove the best races so far. Once it came 1.4 cm over a line all the same: the race began in the middle of a sharp S-turn, 7 cm beside the planned way, and the car came back to that
way without a look at the line.

Run only this file:  python -m unittest discover -s tests -p test_inside.py -v
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next three)
import car_model
import lane
import race_driver
import sim
from moments import BEFORE_CM, GAP_CM, HALF_CM, STEP_CM, dashes_of, half_circle, knows, remembers

# =====================================================================
# CONSTANTS
# =====================================================================

BESIDE_CM, TURNED = -3.0, -0.25     # the race goes on 3 cm to the right of the middle of the road, and the car looks 14 degrees to the right (cm, rad)
PLACES = 35, 220, 225, 305, 310, 315                # there on white board 1 (cm along the road)
POINT_CM = 0.5                      # so far from each other are the points of a planned race. Its speeds: race_driver.STEP
NEAR_THE_INNER = (135, 2.5, 0.45), (140, 3.0, 0.3), (140, 3.5, 0.15)               # in the U-turn: cm along the road, cm to the left of its middle, turned to the left (rad)
OUT_OF_THE_BEND = ("pink", 50, 0.0, -0.5), ("pink", 70, 3.0, 0.5), ("pink", 100, -3.0, -0.5), ("long", 200, -3.0, -0.5), ("long", 210, -3.0, -0.5)       # the same with the board: here all the steering is not enough
TOWARDS_THE_LINE = ("pink", 80, -4.0, 0.8, -1), ("pink", 180, -4.0, 0.8, -1), ("white1", 100, 4.0, -0.8, 1), ("white1", 120, 4.0, -0.8, 1)               # the same: it rolls backwards here, for a turn to this side (1 = left)
AGAIN_S, GOES_ON_CM = 3.0, 50.0     # so long it drives when it may back up (s), and so far it must have come then (cm). Without a back-up it is 80 to 145
LONG_AGO_CM = 25.0                  # so far behind it is the place where it was last sure of itself: too far to back up for a line (cm)
USUAL_AGE_S, HOLE_S = 0.10, 0.20    # so old is a picture usually at most, and so old is it when the WiFi has a small hole (s)
TOO_TIGHT_CM = 11.0                 # the first lap: radius of a turn to the left that this car cannot drive in one go (cm): its own is 16
INTO_IT = (0.0, 45.0), (6.0, 45.0), (12.0, 45.0), (12.0, 24.0)       # so far behind the beginning of this turn the car is; it has seen the dashes of the next so many cm. 45 is the whole turn (cm)
UNSURE = 0.3                        # then they leave the picture, and it is only so sure of its road (1 = sure)
ONE_IS_ENOUGH = 10.0, 16.0, 21.0    # radius, cm into the turn, cm known: here it has to back up only once
LATE_IN_IT = (11.0, 16.0), (12.0, 16.0), (13.0, 12.0)               # radius of the turn, and so far behind its beginning the car is: 29 to 46 % of the turn is behind it (cm)
TO_THE_END_CM = 40.0                # it has seen the dashes until behind the turn (cm)
OUTER_ROOM_CM = 1.0                 # there its middle keeps so much room to the outer line (cm)
HAIRPINS_CM, GENTLE_CM = (9.0, 11.0, 12.0), 20.0    # radius of turns to the left that are tighter than the car can, and of a gentle bend (cm)
BEFORE_IT = -12.0, 60.0             # so far before the turn the car is, and so many cm of the road ahead it has seen: the whole turn
INSIDE_CM, INNER_ROOM_CM = 2.0, 3.0 # it is so far on the inner side of the middle of the road, and its middle keeps so much room to the inner line (cm)
ROLLS_BACK_V = -8.0                 # (cm/s)
FASTEST = 40.0                      # and not faster than this (cm/s)
BESIDE_ITS_WAY = [(begin, off, turned) for begin in range(0, 320, 10) for off in (-3.5, -2.5, -1.5, 1.5, 2.5, 3.5) for turned in (-0.3, 0.0, 0.3)]     # cm along the road, cm to the left of the planned way, rad
LEAST_STEERED = 20                  # at so many of these places at least it has to steer more than planned, else the test shows nothing
DRIVE_S, LOOK_S = 1.2, 0.035        # it drives so long (s), and gets a new command so often
TURNS_CM = 16.0, 18.0               # the first lap: radius of a turn to the left (cm)
STARTS_CM = 6.0, 9.0, 12.0          # so far behind the beginning of the turn the car is (cm)
KNOWN_CM, READ_WRONG_CM = 16.0, 2.0 # so much of the road ahead it has seen (cm); its last dash was read so far on the outer side (cm)
UNTIL_THERE_S = 1.0                 # after so long it has passed this dash (s). Without a new one the line alone does not keep it on the road any longer
FIRST_LAP_V = 20.0                  # (cm/s)
SEES, SEES_CM = 3, (4.0, 26.0)      # so many dashes are still in the picture; so far ahead of the camera it sees the solid line (cm)
SHORT_OF_DASHES = 16.0, 6.0, 12.0   # radius, cm into the turn, cm of the road ahead that it has seen: here it has to turn away at once
MORE_LEFT = 0x20                    # that is so much more steering at least
NOT_ITS_LINE_CM = 3.0               # a line so near to the dashes is not the line of this lane: no lane is so narrow (cm)
USUAL_BACK_V, FAST_BACK_V = -10.0, -25.0            # it rolls backwards so fast (cm/s): as usual, and too fast. A laptop that is twice as slow believed -20 when it was -34
STANDS_S = 0.3, 0.6                 # it backs up, but it has not moved for so long (s): before and after the half second that it waits
WHEELS = 0x7F, 0x28                 # and so far its wheels are turned then: at the stop, and a third of that (0x80 = straight)
BACK_MOST_CM = 8.0                  # in a turn that does not fit it goes back so far at most (cm). It needs 2 to 7
STRAIGHTS = ("white1", 0), ("pink", 0), ("long", 20)                # here nothing else ends the way backwards (cm along the road)
NEVER_FITS_CM = 9.0                 # and it believes that the turn does not fit from anywhere: so far it would come over the line (cm)
NOW = 1000.0                        # the clock of the made-up drives (s)

# =====================================================================
# PUBLIC
# =====================================================================


class GuardTest(unittest.TestCase):
    """In the race the car knows its road and follows its planned way."""

    def test_tc_ins_1_comes_back_without_crossing(self) -> None:
        """TC-INS-1: the car is on the wrong side of the road and looks to the line there. On its way back to the planned way its middle stays inside the line, at six places of white board 1."""
        driver, board = races_on("white1")
        for begin in PLACES:
            with self.subTest(f"{begin} cm along the road"):
                self.assertLess(drives_on(driver, board, begin, BESIDE_CM, TURNED, DRIVE_S, may_back_up=False)[0], 0.0, "cm over the line")

    def test_tc_ins_4_does_not_back_up_for_it(self) -> None:
        """TC-INS-4: in the U-turn to the left the car is near the inner line and looks to it, so it steers to the right as far as it can. That is not a turn to the right that is too tight for it: it does not back up, and its middle stays inside the line all the same."""
        driver, board = races_on("white1")
        for begin, beside, turned in NEAR_THE_INNER:
            with self.subTest(f"{begin} cm along the road, {beside} cm beside its middle"):
                self.assertLess(drives_on(driver, board, begin, beside, turned, DRIVE_S)[0], 0.0, "cm over the line")
                self.assertEqual(0, driver.backs, "it backed up")

    def test_tc_ins_5_a_quick_look_is_enough(self) -> None:
        """TC-INS-5: far from the lines the car does not have to work out its way over the next 16 cm: a quick look says that there is room. At 576 places beside the planned way of white board 1 that saves more than half of the long calculations, and the car steers exactly as without the quick look.

        A command every 0.02 s: the long calculation took 4 ms of it, in 73 of 100 commands (three real races calculated again).
        """
        driver = races_on("white1")[0]
        (steers, long), (exact, all_long) = guarded(driver, quick=True), guarded(driver, quick=False)
        self.assertLess(2 * long, all_long, "long calculations")
        self.assertGreater(sum(k != 0.0 for k in exact), LEAST_STEERED, "it never has to steer more, so this shows nothing")
        self.assertEqual(exact, steers, "the quick look missed a line")


class StopsBeforeTheLineTest(unittest.TestCase):
    """In the race all the steering is not always enough. Then the car stops before the line, backs up and takes the bend again."""

    def test_tc_ins_6_takes_the_bend_again(self) -> None:
        """TC-INS-6: in a bend that fits the car looks 29 degrees too far out. With the wheels at the stop its middle would still come over the line. It stops before it, backs up and takes the bend again: its middle stays inside, and after 3 seconds it is at least 50 cm further on.

        Until Race Car 16 it did that only in turns that are tighter than the car can. Here it came 1 to 3 cm over the line.
        """
        for name, begin, beside, turned in OUT_OF_THE_BEND:
            with self.subTest(f"{name}, {begin} cm along the road"):
                over, gone = drives_on(*races_on(name), begin, beside, turned, AGAIN_S)
                self.assertLess(over, 0.0, "cm over the line")
                self.assertGreater(gone, GOES_ON_CM, "cm further on")

    def test_tc_ins_7_not_backwards_over_the_other_line(self) -> None:
        """TC-INS-7: the car rolls backwards, and the line behind it is near. Forwards the bend does not fit yet with much room, but the car goes forward again before its middle comes over the line behind it."""
        for name, begin, beside, turned, turn in TOWARDS_THE_LINE:
            with self.subTest(f"{name}, {begin} cm along the road"):
                self.assertLess(drives_on(*races_on(name), begin, beside, turned, DRIVE_S, rolls_back=turn)[0], 0.0, "cm over the line")

    def test_tc_ins_11_sure_until_a_moment_ago(self) -> None:
        """TC-INS-11: as TC-INS-6, but just before the line the dashes leave the picture, and the car is not sure of its place any more. Until a moment ago it was: it stops before the line all the same, and its middle stays inside. When it has lost its place, or when it was last sure of it 25 cm ago,
        it does not back up: the line may be somewhere else."""
        for name, begin, beside, turned in OUT_OF_THE_BEND[1:]:              # at the first place the line is more than 20 cm away
            with self.subTest(f"{name}, {begin} cm along the road"):
                self.assertLess(drives_on(*races_on(name), begin, beside, turned, AGAIN_S, sure=UNSURE)[0], 0.0, "cm over the line")
        for wrong in (dict(lost=True), dict(sure_cm_ago=LONG_AGO_CM)):
            with self.subTest(str(wrong)):
                driver, board = races_on(OUT_OF_THE_BEND[1][0])
                drives_on(driver, board, *OUT_OF_THE_BEND[1][1:], AGAIN_S, sure=UNSURE, **wrong)
                self.assertEqual(0, driver.backs, "it backed up")

    def test_tc_ins_16_while_it_finds_its_place(self) -> None:
        """TC-INS-16: as TC-INS-6, but the first lap has only just closed. For the next 15 cm the car says FIND: it knows its road and is sure of its place, and only checks it. It stops before the line there, too.

        Until Race Car 17 no rule worked in these 15 cm: the one of the first lap was over, and the one of the race had not begun. 3 of the 6 times that the car left the road in 40 simulated first laps happened there.
        """
        for name, begin, beside, turned in OUT_OF_THE_BEND:
            with self.subTest(f"{name}, {begin} cm along the road"):
                self.assertLess(drives_on(*races_on(name), begin, beside, turned, AGAIN_S, word="FIND")[0], 0.0, "cm over the line")

    def test_tc_ins_8_in_the_first_lap_too(self) -> None:
        """TC-INS-8: in the first lap the turn to the left is tighter than the car can. The wheels are at the stop, and the dashes leave the picture on the inner side: the car is not sure of its road any more. What it knew 25 cm ago is still good: it stops before the outer line, backs up and gets round. Its middle stays inside. It goes forward again only where the turn fits as it knew it before, not only the little that it still sees: one time is enough.

        Until Race Car 16 it did that only as long as it was sure, so not when it mattered: here it came 2 to 4 cm over the line.
        """
        for start, known in INTO_IT:
            with self.subTest(f"{start} cm into the turn, {known} cm known"):
                self.assertLess(first_time_round(TOO_TIGHT_CM, start, known, UNSURE)[0], 0.0, "cm over the line")
        self.assertEqual(1, first_time_round(*ONE_IS_ENOUGH, UNSURE)[2], "so often it backed up")

    def test_tc_ins_13_a_stop_is_no_slip(self) -> None:
        """TC-INS-13: at one of the places of TC-INS-8 the car stops before the line and backs up. It counts that as a back-up, but not as trouble: trouble is only what threw it off the road, or a car that hangs."""
        driver, car, road = in_a_left_turn(*ONE_IS_ENOUGH, 0.0)
        driver.cm_firm, driver.astray = driver.cm, lambda _: 0
        over_the_lines(driver, car, road, AGAIN_S, sees_line=False, may_back_up=True)
        self.assertEqual((1, 0), (driver.backs, driver.slips), "back-ups, and those that count as trouble")

    def test_tc_ins_9_not_only_when_it_would_be_over(self) -> None:
        """TC-INS-9: in the first lap the car knows its road, and 12 to 16 cm into a turn that is too tight for it its middle would come nearer than 1 cm to the outer line. That is a reason to stop and back up, too: what it believes of the road is not better than that. It keeps 1 cm of room.

        Nearer to the beginning of such a turn it does not always keep it (docs/DESIGN.md, part 9.9). That is not tested here.
        """
        for radius, start in LATE_IN_IT:
            with self.subTest(f"radius {radius} cm, {start} cm into the turn"):
                self.assertLess(first_time_round(radius, start, TO_THE_END_CM, 1.0)[0], -OUTER_ROOM_CM, "cm over the line")

    def test_tc_ins_12_not_backwards_without_pictures(self) -> None:
        """TC-INS-12: backwards no camera looks where the car goes. So while it backs up the throttle is off as soon as the last picture is 0.2 seconds old. With usual pictures it rolls on, and forwards it drives on through the same hole."""
        self.assertLess(throttle(USUAL_AGE_S, backwards=True), helpers.STOP, "it does not roll back")
        self.assertEqual(helpers.STOP, throttle(HOLE_S, backwards=True), "it rolls back and sees nothing")
        self.assertGreater(throttle(HOLE_S, backwards=False), helpers.STOP, "forwards it stops for every small hole")


    def test_tc_ins_14_not_fast_backwards(self) -> None:
        """TC-INS-14: backwards the car gets faster than 18 cm/s. From there on it only holds its speed: less throttle than before, but the car still rolls.

        With a laptop that is twice as slow the simulated car rolled with 34 cm/s, turned by 40 degrees and left the road backwards, and it believed that it rolled with 20.
        """
        usual, fast = (helpers.STOP - rolls_backwards(v)[1] for v in (USUAL_BACK_V, FAST_BACK_V))
        self.assertGreater(usual, fast, "it gets still faster")
        self.assertGreater(fast, helpers.LEAST_BACK, "it lets go of the throttle, that is braking")

    def test_tc_ins_17_held_backwards(self) -> None:
        """TC-INS-17: the car wants to back up out of a turn, with its wheels at the stop. For half a second it does not move: on a thick line such wheels hold it, backwards just as forwards. They come back to a third, then it can roll."""
        for stands, turned in zip(STANDS_S, WHEELS):
            with self.subTest(f"it has not moved for {stands} s"):
                self.assertEqual(turned, abs(rolls_backwards(0.0, stands)[0] - helpers.STOP), "so far the wheels are turned")

    def test_tc_ins_15_not_far_backwards(self) -> None:
        """TC-INS-15: the turn does not fit, and whatever the car believes, it does not fit from further back either. After 8 cm it goes forward all the same: every cm backwards makes its place less sure."""
        for name, begin in STRAIGHTS:
            with self.subTest(f"{name}, {begin} cm along the road"):
                self.assertAlmostEqual(BACK_MOST_CM, goes_back(name, begin), delta=0.6)


class InnerLineTest(unittest.TestCase):
    """In the first lap the car plans its way along a road that it has only just seen."""

    def test_tc_ins_10_rather_wide_than_inside(self) -> None:
        """TC-INS-10: before a turn to the left that is tighter than the car can, the car is 2 cm on the inner side of the road. It does not turn in too early: its middle keeps 3 cm of room to the inner line. In a gentle bend it steers exactly as without this rule.

        5 of 22 times that the real car left the road in a first lap it was over the inner line of such a turn, and it had seen the road rightly. At the outer line it stops and backs up, at the inner line nothing helps.
        """
        for radius in HAIRPINS_CM:
            with self.subTest(f"radius {radius} cm"):
                self.assertLess(first_time_round(radius, *BEFORE_IT, 1.0, INSIDE_CM)[1], -INNER_ROOM_CM, "cm over the inner line")
        with mock.patch.object(race_driver, "INNER", (0.0, 0.0, race_driver.INNER[2])):
            without = first_time_round(GENTLE_CM, *BEFORE_IT, 1.0, INSIDE_CM)
        self.assertEqual(without, first_time_round(GENTLE_CM, *BEFORE_IT, 1.0, INSIDE_CM), "the rule changes something in a gentle bend")


class RailsTest(unittest.TestCase):
    """In the first lap the road ahead is partly a guess, but a solid line in the picture is really there."""

    def test_tc_ins_2_turns_away_from_the_line(self) -> None:
        """TC-INS-2: in the middle of a turn to the left the last dash was read 2 cm too far out, and then there are no more dashes. The road that the car guesses goes on across the outer line. The camera follows this line: the car turns away from it in time, and its middle stays inside until it has passed that last dash.

        So Race Car 15 left the pink board in its first lap on 27 Dec, on the real car.
        """
        for radius in TURNS_CM:
            for start in STARTS_CM:
                with self.subTest(f"radius {radius} cm, {start} cm into the turn"):
                    self.assertLess(over_the_lines(*in_a_left_turn(radius, start, KNOWN_CM, READ_WRONG_CM), UNTIL_THERE_S)[0], 0.0, "cm over the line")

    def test_tc_ins_3_not_from_every_line(self) -> None:
        """TC-INS-3: what looks like a solid line can be a spot on the floor or the line of another lane. The car turns away only when two pictures one after the other show the line, and never from a line that runs 3 cm beside the dashes.

        In 51 real first laps it was wrong 5 of 6 times to turn away from a line that came near to the dashes.
        """
        usual = second_look(None)
        self.assertLess(second_look(HALF_CM), usual - MORE_LEFT, "it does not turn away here, so this shows nothing")
        self.assertEqual(usual, second_look(HALF_CM, new_picture=False), "one picture was enough")
        self.assertEqual(usual, second_look(NOT_ITS_LINE_CM), "it turned away from a line that is not its own")


# =====================================================================
# HELPERS
# =====================================================================


def races_on(name: str) -> tuple[race_driver.RaceDriver, sim.Board]:
    """Returns a driver that knows this board and has planned its race, and the board."""
    driver, board = knows(name)
    for _ in driver.best_way(4, driver.g):
        pass
    return driver, board


def drives_on(driver: race_driver.RaceDriver, board: sim.Board, begin: int, beside: float, turned: float, seconds: float, may_back_up: bool = True, rolls_back: int = 0,
              sure: float = 1.0, sure_cm_ago: float = 0.0, lost: bool = False, word: str = "RACE") -> tuple[float, float]:
    """The real driver and the car of the simulator go on in the race. They begin so many cm along the road, `beside` cm to the left of its middle, turned to the left by `turned` (rad). The driver knows where it is, it
    needs no pictures. may_back_up = False: only its steering is tested. rolls_back: it has just begun to roll backwards, for a turn to this side (1 = left, -1 = right).
    sure: from here on it is only so sure of its place (1 = sure), and it was last sure of it so many cm ago. lost: it believes that it has lost its place.
    word: what it does there. "FIND" = its first lap has just closed, and it checks its place.

    Returns how far the middle of the car comes over a line (cm, less than 0 = it stays inside), and how far along the road it has come (cm).
    """
    plan = driver.plans[4]
    x, y, way = (float(plan[q][int(begin / POINT_CM)]) for q in ("x", "y", "th"))
    v, t, most, gone = min(float(plan["v"][int(begin * plan["scale"] / race_driver.STEP)]), FASTEST), NOW, -math.inf, 0.0
    car = car_model.new(x - beside * math.sin(way), y + beside * math.cos(way), way + turned, v=ROLLS_BACK_V if rolls_back else v)
    driver.running, driver.steer, driver.k_now, driver.k_way, driver.back, driver.backs = True, helpers.STOP, 0.0, 0.0, None, 0       # nothing is left of the last place
    driver.t_back, driver.t_move, driver.place, driver.lane.quality, driver.rolls = -math.inf, None, SimpleNamespace(lost=lost), sure, 1.0
    driver.cm = driver.cm_sure = 100.0
    driver.cm += sure_cm_ago
    driver.last_turn, driver.throttle, driver.track = (0.0, 0.0), race_driver.Throttle(driver.throttle.push), plan
    driver.lane.car.cmd.clear()
    driver.lane.command(0.0, helpers.STOP, helpers.STOP)
    if rolls_back:
        driver.back = dict(t=NOW - 0.2, turn=rolls_back, at=(car["x"], car["y"]), stuck=False, tight=True)
        driver.lane.command(0.0, 0xFF if rolls_back > 0 else 0x00, race_driver.BACK_GAS)
    driver.lane.at = float(begin)
    while t < NOW + seconds:
        place = car["x"], car["y"], car["th"], car["v"], car["k"], 1.0, 1.0, 0.0
        step = (driver.on(plan, *place[:3])[0] - driver.lane.at + plan["ring"] / 2) % plan["ring"] - plan["ring"] / 2
        driver.lane.at, gone = (driver.lane.at + step) % plan["ring"], gone + step
        driver.lane.X[:], driver.lane.car.t, driver.note = place, t, (t, place, plan, 0.0, word, 0.0, 1.0)             # as fast as planned for the place where it is
        if may_back_up:
            driver.rescue(t)
        steer, gas, _ = driver.act(t)
        for _ in range(round(LOOK_S / sim.STEP)):
            car = car_model.step(car, steer, gas, sim.STEP)
        t, driver.cm = t + LOOK_S, driver.cm + LOOK_S * car["v"]
        middle = np.array([car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])])
        k = int(np.hypot(*(board.mid - middle).T).argmin())
        left = float((middle - board.mid[k]) @ board.normal[k])
        most = max(most, left - float(board.half_left[k]), -left - float(board.half_right[k]))
    return most, gone


def throttle(age: float, backwards: bool) -> int:
    """Returns the throttle of the car in the race, so many seconds after its last picture."""
    driver, board = races_on("white1")
    drives_on(driver, board, 0, 0.0, 0.0, LOOK_S, may_back_up=False, rolls_back=int(backwards))            # one picture, at NOW
    return driver.act(NOW + age)[1]


def rolls_backwards(v: float, stands: float = 0.0) -> tuple[int, int]:
    """In the race the car backs up and rolls with this speed (cm/s). stands: so long it has not moved (s). Returns its command: steering and throttle."""
    driver, _ = races_on("white1")
    here = place_on(driver.plans[4], 0.0, v)
    driver.running, driver.back, driver.t_move = True, dict(t=NOW, turn=1, at=here[:2], stuck=False, tight=True), NOW - stands
    driver.lane.command(NOW - 1.0, helpers.STOP, helpers.MOST_BACK)                             # the throttle is already on
    driver.note = NOW, np.array(here), driver.plans[4], 0.0, "RACE", 0.0, 1.0
    return driver.act(NOW)[:2]


def goes_back(name: str, begin: float) -> float:
    """In the race the car backs up for a turn, and it believes that this turn fits from nowhere. Returns after how many cm it goes forward again."""
    driver = races_on(name)[0]
    plan, at = driver.plans[4], place_on(driver.plans[4], begin)[:2]
    driver.running, driver.place, driver.lane.quality, driver.rolls, driver.t_move, driver.astray = True, SimpleNamespace(lost=False), 1.0, 1.0, NOW, lambda _: 0
    with mock.patch.object(driver, "swing", lambda road, x, y, th, turn, known, *_: (NEVER_FITS_CM if known > race_driver.STEP else 0.0, 0.0)):
        for cm in np.arange(0.0, 20.0, 0.5):
            driver.back = dict(t=NOW - 0.3, turn=1, at=at, stuck=False, tight=True)
            driver.lane.X[:], driver.lane.at = place_on(plan, begin - cm), (begin - cm) % plan["ring"]
            driver.note = NOW, tuple(driver.lane.X), plan, 0.0, "RACE", 0.0, 1.0
            driver.rescue(NOW)
            if driver.back is None:
                return float(cm)
    return 99.0


def place_on(plan: dict, along: float, v: float = 0.0) -> tuple[float, ...]:
    """Returns the state of a car on its planned way, so many cm along the road, with this speed (cm/s)."""
    x, y, way = (float(plan[q][int(along % plan["ring"] / POINT_CM)]) for q in ("x", "y", "th"))
    return x, y, way, v, 0.0, 1.0, 1.0, 0.0


def guarded(driver: race_driver.RaceDriver, quick: bool) -> tuple[list[float], int]:
    """At every one of the places BESIDE_ITS_WAY the car would drive straight on. Returns the bend that it steers there because of the lines (1/cm), and at how many places it worked out its way for that.
    quick = False: without the quick look before it."""
    plan, bends, long, look = driver.plans[4], [], 0, driver.far_inside if quick else lambda *_: False
    with mock.patch.object(driver, "crossing", wraps=driver.crossing) as crossing, mock.patch.object(driver, "far_inside", look):
        for begin, off, turned in BESIDE_ITS_WAY:
            x, y, way = (float(plan[q][int(begin / POINT_CM)]) for q in ("x", "y", "th"))
            left = float(plan["side"][int(begin * plan["scale"] / race_driver.STEP)]) + off
            driver.lane.at = float(begin)
            crossing.reset_mock()
            bends.append(driver.guard(plan, x - left * math.sin(way), y + left * math.cos(way), way + turned, 0.0))
            long += crossing.called
    return bends, long


def in_a_left_turn(radius: float, start: float, known: float, too_far_out: float, inside: float = 0.0) -> tuple[race_driver.RaceDriver, dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The real driver in the warm-up lap, `start` cm into a turn to the left (minus = before it) and `inside` cm on the inner side of the middle of the road. It has seen the dashes of the next `known` cm, and read the last
    one so many cm too far out. Returns the driver, its car as in car_model.py, and the true middle of the road (x, y, direction)."""
    (x, y, way), bend = half_circle(radius, 1), 1 / radius if start >= 0 else 0.0
    along, driver = np.arange(1.0, BEFORE_CM + start + known, GAP_CM), race_driver.RaceDriver()
    dashes, begin, last = dashes_of(x, y, along), int((BEFORE_CM + start) / STEP_CM), way[int(along[-1] / STEP_CM)]
    dashes[-1] += too_far_out * np.array([math.sin(last), -math.cos(last)])
    driver.running, driver.k_now, driver.cm, driver.marks, driver.rolls = True, bend, 100.0, [None] * SEES, 1.0
    driver.turns.extend((NOW - k / 25, FIRST_LAP_V / 25 * bend, FIRST_LAP_V) for k in range(20, -1, -1))               # so it has turned until now
    remembers(driver.lane, dashes, along, BEFORE_CM + start)
    return driver, dict(car_model.new(x[begin] - inside * math.sin(way[begin]), y[begin] + inside * math.cos(way[begin]), way[begin], v=FIRST_LAP_V), k=bend), (x, y, way)


def first_time_round(radius: float, start: float, known: float, sure: float, inside: float = 0.0) -> tuple[float, float, int]:
    """The first lap, `start` cm into a turn to the left (minus = before it), `inside` cm on the inner side of the middle of the road. The car has seen the dashes of the next `known` cm. It was sure of its road until now, and
    from here on it is only so sure (1 = sure). Returns how far its middle comes over the outer and over the inner line (cm), less than 0 = it stays inside; and how often it backed up."""
    driver, car, road = in_a_left_turn(radius, start, known, 0.0, inside)
    driver.lane.quality, driver.cm_firm, driver.astray = sure, driver.cm, lambda _: 0          # no line in the picture says that it is off the road
    return *over_the_lines(driver, car, road, AGAIN_S, sees_line=False, may_back_up=True), driver.backs


def looks(driver: race_driver.RaceDriver, car: dict, t: float, line: np.ndarray | None, seen: float, may_back_up: bool = False) -> tuple[int, int]:
    """The driver knows where its car is and sees no new dash, only this solid line to its right (points of it, cm), in a picture of the moment `seen`. may_back_up = False: only its steering is tested.
    Returns its command: steering, throttle."""
    own = driver.lane
    own.X[:5], own.car.t = [car[q] for q in ("x", "y", "th", "v", "k")], t
    own.where()
    if line is not None:
        there = ((line[:, 0] - car["x"]) + 1j * (line[:, 1] - car["y"])) * np.exp(-1j * car["th"]) - lane.AHEAD         # cm ahead of the camera, cm to the left
        there = np.flatnonzero((there.real > SEES_CM[0]) & (there.real < SEES_CM[1]) & (np.abs(there.imag) < there.real))
        line = line[there[0]:there[-1] + 1:10] if len(there) else None
    own.rim[1], driver.road = None if line is None else (line, seen), None
    driver.follow(t, t)
    if may_back_up:
        driver.rescue(t)
    return driver.act(t)[:2]


def over_the_lines(driver: race_driver.RaceDriver, car: dict, road: tuple[np.ndarray, np.ndarray, np.ndarray], seconds: float, sees_line: bool = True, may_back_up: bool = False) -> tuple[float, float]:
    """From here on the driver sees no new dash, only the solid line on the outer side, or not even that. Returns how far the middle of the car comes over the outer and over the inner line in so many seconds (cm), less than
    0 = it stays inside."""
    (x, y, way), t, outer, inner, line = road, NOW, -math.inf, -math.inf, beside(*road, HALF_CM) if sees_line else None
    while t < NOW + seconds:
        steer, gas = looks(driver, car, t, line, t, may_back_up)
        for _ in range(round(LOOK_S / sim.STEP)):
            car = car_model.step(car, steer, gas, sim.STEP)
        t, driver.cm = t + LOOK_S, driver.cm + LOOK_S * car["v"]
        middle = car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])
        k = int(np.hypot(x - middle[0], y - middle[1]).argmin())
        out = math.sin(way[k]) * (middle[0] - x[k]) - math.cos(way[k]) * (middle[1] - y[k])                         # cm on the outer side of the middle of the road
        outer, inner = max(outer, out - HALF_CM), max(inner, -out - HALF_CM)
    return outer, inner


def beside(x: np.ndarray, y: np.ndarray, way: np.ndarray, cm: float) -> np.ndarray:
    """Returns the line that runs so many cm to the right of the middle of the road."""
    return np.stack([x + cm * np.sin(way), y - cm * np.cos(way)], 1)


def second_look(line_cm: float | None, new_picture: bool = True) -> int:
    """The car is where the road that it guesses leads over the outer line. It sees that line, so many cm to the right of the middle of the road, in two pictures one after the other or twice in the same picture. Returns the steering."""
    driver, car, road = in_a_left_turn(*SHORT_OF_DASHES, READ_WRONG_CM)
    line = None if line_cm is None else beside(*road, line_cm)
    looks(driver, car, NOW, line, NOW)
    return looks(driver, car, NOW + LOOK_S, line, NOW + LOOK_S * new_picture)[0]


if __name__ == "__main__":
    unittest.main()