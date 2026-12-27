"""The tight turns (TC-TRN): how tightly can this car really turn, and what if it hangs on something? race_driver.py: full_lock(), tightest(), act().

On 27 Dec the real car turned with a radius of 17.5 to 18.3 cm to the left with its wheels at the stop. It believed 16.5. In a U-turn that is 4 cm too far out. So it measures the circle itself now.
And six times it stood on the thick outer line of a U-turn with its wheels at the stop and could not get away: with the wheels back at half it rolled on, with more throttle it did not.

Run only this file:  python -m unittest discover -s tests -p test_turns.py -v
"""

import math
import unittest

import helpers  # noqa: F401  (sets the paths for the next two)
import lane
import race_driver
from simulations import background, hang_in_a_turn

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

# =====================================================================
# PUBLIC
# =====================================================================


class CircleTest(unittest.TestCase):
    """The wheels are at the stop and the car drives a circle: from two places and directions on it follows how tight it is (R5, R6)."""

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
    """SIMULATION: something holds the car as long as its wheels are turned far (R7)."""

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


if __name__ == "__main__":
    unittest.main()
