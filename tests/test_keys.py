"""The keys W, G and T (TC-KEY), and the laps that the program counts (TC-CNT). The drives are SIMULATION, not a result of the real car.

W = only the warm-up lap: when the car knows the road it drives on to the next straight, stops there and says MAP READY. G = the race begins from there at once, with the clock and the laps
at zero. So the one minute can be timed by hand. Until Race Car 10 there was only G, and the race began by itself somewhere in the third lap.
The laps are what counts in the race. On 27 Dec the window said 5.66 and the film shows about 4.8: the car had lost its place for a while. So the program is compared with the true laps here.

Run only this file:  python -m unittest discover -s tests -p test_keys.py -v
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import helpers  # sets the paths for the next one
import race_driver
from helpers import STOP
from moments import knows
from simulations import background, lose_place, two_keys

# =====================================================================
# CONSTANTS
# =====================================================================

# The seeds were written down before the first run, see runs.py
SAME_PLACE = {"rectangle": background(two_keys, 5701, "rectangle", 12.0), "pink": background(two_keys, 1, "pink", 12.0)}
CARRIED = {"L": background(two_keys, 5702, "L", 20.0, carried=0.5), "long": background(two_keys, 1, "long", 20.0, carried=0.5)}         # half a lap further on
LOST = {"L": background(lose_place, 5741, "L", 15.0, 6.0), "bean": background(lose_place, 5742, "bean", 15.0, 6.0)}
ANEW = {"bean": background(lose_place, 5743, "bean", 40.0, 99.0), "rectangle": background(lose_place, 5744, "rectangle", 40.0, 99.0)}    # it is never sure of any place on the known road again
PUSHED = {"10 cm further on": background(two_keys, 5703, "rectangle", 12.0, pushed=(10.0, 0.0)), "turned by 5 degrees": background(two_keys, 5704, "bean", 12.0, pushed=(0.0, 0.087))}
COVER_S = 0.5                       # a hand stays before the camera for so long after G (s)
COVERED = {0.0: background(two_keys, 5705, "bean", 12.0, covered=0.0), COVER_S: background(two_keys, 5706, "rectangle", 12.0, covered=COVER_S)}

STANDS = 2.0                        # slower than this the car stands (cm/s)
STRAIGHT_RAD = 0.4                  # on a straight the direction changes by less than this in the next 20 cm: that is a radius of 50 cm
DASHES = 3                          # and so many dashes it must see there: with these it starts
AT_ONCE_S = 0.2                     # NFR-19: so soon after G it must race when nobody has moved it (s). It was 0.5 s until Race Car 12. There the real car did not know its own place again after W
                                    # (27 Dec, drive 052039) and drove for 2.5 s before it raced. Now one picture is enough, and that comes within 0.1 s
FINDS_S = 8.0                       # and when somebody has: so soon it must have found its place on the road (s)
COUNT_ERROR = 0.1                   # so exactly the laps must be counted (laps)
FAR = 2 * COUNT_ERROR               # so far at least it must have come without knowing its place: if that were not counted, the test would see it (laps)

# =====================================================================
# PUBLIC
# =====================================================================


class WarmUpKeyTest(unittest.TestCase):
    """W: the warm-up lap alone (R3, R5)."""

    def test_tc_key_1_stops_on_a_straight(self) -> None:
        """TC-KEY-1: after the warm-up lap the car says MAP READY. It stands on the road, on a straight, sees the dashes and knows where it is."""
        for name, drive in {**SAME_PLACE, **CARRIED}.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertLess(abs(drive["speed"]), STANDS)
                self.assertLess(drive["beyond"], 0.0, drive["before"])
                self.assertLess(drive["bend"], STRAIGHT_RAD, drive["before"])
                self.assertGreaterEqual(drive["dashes"], DASHES)
                self.assertTrue(drive["knows_place"])

    def test_tc_key_4_w_again_learns_anew(self) -> None:
        """TC-KEY-4: W a second time forgets the road and learns it again. So a warm-up lap that went wrong can be repeated without the key N."""
        for name, drive in SAME_PLACE.items():
            with self.subTest(name):
                self.assertTrue(drive.result()["forgets"])


class RaceKeyTest(unittest.TestCase):
    """G after W: the race (R3, R5)."""

    def test_tc_key_2_races_at_once(self) -> None:
        """TC-KEY-2: nobody has moved the car: it races 0.2 seconds after G, without looking for its place, and its laps count from zero."""
        for name, drive in SAME_PLACE.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertTrue(drive["stays"], "nobody has moved it, but it does not believe that")
                self.assertLess(first_race(drive["words"]), AT_ONCE_S, drive["words"][:20])
                self.assertEqual(0.0, drive["laps_at_g"])
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])
                self.assertIsNone(drive["end"], drive["story"])

    def test_tc_key_3_moved_before_g(self) -> None:
        """TC-KEY-3: a hand has put the car down half a lap further on: after G it finds its place by itself, races, and its laps count from zero there too."""
        for name, drive in CARRIED.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertLess(first_race(drive["words"]), FINDS_S, drive["story"])
                self.assertEqual(0.0, drive["laps_at_g"])
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])
                self.assertIsNone(drive["end"], drive["story"])

    def test_tc_key_6_trial_is_over(self) -> None:
        """TC-KEY-6: a place that was just found is on trial: the car gives it up sooner than another one, and keeps all that it sees until it is sure. Some seconds after G the trial must be over,
        also when the car never had to look for its place because it still stood where W had stopped it."""
        for name, drive in {**SAME_PLACE, **CARRIED}.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertFalse(drive["on_trial"], drive["story"])

    def test_tc_key_7_something_before_the_camera(self) -> None:
        """TC-KEY-7: while the car waits after W a hand covers the road for a second. That does not move the car: it races at once after G. When the hand is still there at G, it races as soon as the hand is gone.

        Until Race Car 12 nine pictures with a hand or a leg in them were enough, and the place was forgotten for good.
        """
        for gone, drive in COVERED.items():
            with self.subTest(f"hand gone {gone} s after G"):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertEqual(gone == 0.0, drive["stays"])
                self.assertLess(first_race(drive["words"]), gone + AT_ONCE_S, drive["words"][:30])
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])
                self.assertIsNone(drive["end"], drive["story"])

    def test_tc_key_8_pushed_a_little(self) -> None:
        """TC-KEY-8: after W somebody pushes the car 10 cm further on, or turns it by 5 degrees. It does not believe that it still stands at its old place: it looks for the new one, races, and counts right."""
        for name, drive in PUSHED.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertFalse(drive["stays"], "it believes that it was not moved")
                self.assertNotEqual("RACE", next(word for _, word in drive["words"] if word != "STOP"), "it raced from its old place")
                self.assertLess(first_race(drive["words"]), FINDS_S, drive["story"])
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])
                self.assertIsNone(drive["end"], drive["story"])


class WrongWayTest(unittest.TestCase):
    """WRONG WAY: the car thinks that it looks against the direction of its road. It stands until a hand turns it round (R3)."""

    def test_tc_key_9_one_proof_is_not_enough(self) -> None:
        """TC-KEY-9: the car looks for its place, every second time as if it stood the wrong way round. Many a stretch of road looks the same both ways. So when the wrong way round seems to fit for the first time, it goes on and looks once more the right way round. Only when that fails and the wrong way round fits again, it stops.

        Until Race Car 16 the first time was enough: in the simulator the car stood right and said WRONG WAY for 13 seconds of its race.
        """
        ways = "right way", "wrong way", "right way", "wrong way"
        self.assertEqual([(q, None) for q in ways[:3]] + [("wrong way", "stands")], looks_for_its_place(fits={"wrong way"}, times=4))
        self.assertEqual([("right way", "drives on")], looks_for_its_place(fits={"wrong way", "right way"}, times=1))


class TurningTestKeyTest(unittest.TestCase):
    """T: four circles on the spot, to measure the steering."""

    def test_tc_key_5_stop_after_the_turning_test(self) -> None:
        """TC-KEY-5: the turning test ends, or SPACE ends it: stop() works, and the car stands. In the turning test the driver keeps no note about the road."""
        driver, picture = race_driver.RaceDriver(auto=True), np.full((360, 640, 3), 200, np.uint8)
        driver.start(True)
        for k in range(10):
            driver.see(picture, 1000.0 + k / 25, k)
            driver.act(1000.0 + k / 25)
        driver.stop()
        self.assertEqual((STOP, STOP), driver.act(1001.0)[:2])


class CountTest(unittest.TestCase):
    """The laps on the screen: the counter that the recording also gets."""

    def test_tc_cnt_1_lost_for_a_while(self) -> None:
        """TC-CNT-1: in the race the car does not know its place for a while. When it has found it again the laps are right, also the way that it drove without knowing where."""
        for name, drive in LOST.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["lost"], FAR, "it did not come far without its place, so this shows nothing")
                self.assertIsNotNone(drive["wrong"], drive["story"])
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])

    def test_tc_cnt_2_learns_the_road_anew(self) -> None:
        """TC-CNT-2: in the race the car has lost its place for good. It learns the road once more while it drives, and races on. The laps go on: what it drove in the meantime counts too.

        Until Race Car 11 the laps before that moment were gone.
        """
        for name, drive in ANEW.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["learned"], 0, f"it did not learn the road anew, so this shows nothing: {drive['story']}")
                self.assertAlmostEqual(drive["laps"], drive["counted"], delta=COUNT_ERROR, msg=drive["story"])


# =====================================================================
# HELPERS
# =====================================================================


class FoundAtOnce:
    """Stands for place.Place: a search that has found a place after its first picture."""

    def __init__(self, ring: str, *_, **more) -> None:
        """ring: the way round for which this search looks."""
        self.ring, self.found, self.X, self.car = ring, True, np.zeros(8), SimpleNamespace(cmd=None)

    def see(self, *_) -> None:
        """The next picture."""


def looks_for_its_place(fits: set[str], times: int) -> list[tuple[str, str | None]]:
    """The car knows its road, but not where it is. It looks so many times. fits: the ways round for which what it sees is a proof. Returns for every time which way round it looked, and what it did then: it drives on, it stands
    because it thinks that it stands the wrong way round, or None = it goes on looking."""
    driver, done = knows("pink")[0], []
    ring = type("Ring", (str,), {})("right way")
    ring.against = "wrong way"
    driver.lane.quality = 1.0                                       # it sees a road: else it does not look at all
    driver.known, driver.road, driver.on = (driver.lane.track, ring), (None,), lambda *_: (0.0, 0.0, 0.0)
    driver.proven, driver.believe = (lambda search: search.ring in fits), (lambda search: done.append((str(search.ring), "drives on")))
    with mock.patch.object(race_driver, "Place", FoundAtOnce):
        for k in range(times):
            driver.seek(1000.0 + k, [], 0.0, None)
            if len(done) == k:
                done.append((("right way", "wrong way")[k % 2], "stands" if driver.wrong is not None else None))
    return done


def first_race(words: list[tuple[float, str]]) -> float:
    """Returns how many seconds after G the car said RACE for the first time. Infinite = never."""
    return next((t for t, word in words if word == "RACE"), float("inf"))


if __name__ == "__main__":
    unittest.main()
