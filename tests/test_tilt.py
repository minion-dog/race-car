"""The camera was pushed and looks higher or lower than usual (TC-TLT): the car must find that out by itself.

On 25 Dec a bump tilted the camera of the real car by 2 degrees. All distances came out 30 % too short and Race Car 5 hardly drove any more.
On 26 Dec (drive 210445) the camera of another car looked 3 degrees lower than usual. Race Car 8 found no row of dashes and stood for 12 seconds.
The drives here are SIMULATION, not a result of the real car.

Run only this file:  python -m unittest discover -s tests -p test_tilt.py -v
"""

import math
import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next lines)
import lane
import race_driver
from moments import GAP_CM, remembers
from runs import KNOCKED
from simulations import background, camera_touched, correct_tilt, first_look, lifted_after_w

# =====================================================================
# CONSTANTS
# =====================================================================

TILT_ERROR = 0.01                   # so well the tilt must be known (radians): a third of the push. 20 cm ahead it is a mistake of 1 cm
WRONG = 1.15, 0.90, 0.02            # what a car could have learned about its steering from wrong distances: strength to the left, to the right, pull to one side
SURE = 1e-6                         # and how sure it was of that
HIGHER, LONGER = 0.02, 1.25         # a correction: the camera looks so much higher, so all distances are so much longer
CORRECTED = background(correct_tilt, 4403, "oval", WRONG, SURE, ((HIGHER, LONGER), (HIGHER, LONGER), (0.001, 1.0)))     # two of these, and a tiny one that changes no distance

BEND_CM = 12.0                      # a turn to the left, radius of its middle (cm)
KNOWN_CM = 18                       # so far ahead of the rear axle the solid lines have shown it. No dash of it is in the picture (cm)
STAYS_CM = 15.0                     # so much of that must still be known after the correction (cm)
NOW = 1000.0                        # the time of that moment (s)

LOW = 0.0                           # the camera of drive 210445 looked straight ahead (radians). Usual is 0.05
LOW_ERROR = 0.02                    # the search goes in steps of about this size. The exact tilt is worked out later, on the way
SEEN_S = 1.0                        # so soon after G the car must see the road, whatever its camera does
START_CM = 15.0                     # and 2 seconds later it must have driven so far
STARTS = {                          # (seconds in which the car stands on the road before G)
    "stands for a second before G": background(first_look, 4611, "rectangle", LOW, 1.0),
    "G at once": background(first_look, 4612, "oval", LOW, 0.0),
    "G at once, a dash at the horizon": background(first_look, 4611, "rectangle", LOW, 0.0),
    "a board of the lab": background(first_look, 1, "long", LOW, 1.0),
}
CARRIED = {
    "rectangle": background(camera_touched, 4611, "rectangle", LOW, race_driver.TILT),
    "oval": background(camera_touched, 4612, "oval", LOW, race_driver.TILT),
}

HIGH = 0.065                        # a camera that looks a little higher than usual
LIFTED = {                          # the seeds were written down before the first run
    "rectangle": background(lifted_after_w, 4613, "rectangle", HIGH, LOW),
    "oval": background(lifted_after_w, 4614, "oval", HIGH, LOW),
}

# =====================================================================
# PUBLIC
# =====================================================================


class PushedCameraTest(unittest.TestCase):
    """Whole warm-up laps with a camera that somebody pushed by almost 2 degrees, once up and once down."""

    def test_tc_tlt_1_finds_the_tilt(self) -> None:
        """TC-TLT-1: after the warm-up lap the car knows how its camera is tilted today."""
        for name, run in KNOCKED.items():
            with self.subTest(name):
                run = run.result()
                # The program begins with race_driver.TILT. If that were already right, the test would show nothing. (Until 26 Dec this line asked for half of the push,
                # 0.015. But Race Car 8 begins with 0.05 and not with 0.021 any more, so one of the two pushed cameras is only 0.014 away from that.)
                self.assertGreater(abs(run["true_tilt"] - race_driver.TILT), TILT_ERROR, "the program was right from the beginning: this shows nothing")
                self.assertAlmostEqual(run["true_tilt"], run["tilt"], delta=TILT_ERROR, msg=run["story"])


class LowCameraTest(unittest.TestCase):
    """The start with a camera that sits quite differently than usual: nothing looks like a row of dashes until the driver tries other tilts."""

    def test_tc_tlt_5_sees_the_road_at_once(self) -> None:
        """TC-TLT-5: the camera looks 3 degrees lower than usual, as in drive 210445: the car sees the road within one second after G all the same, and drives.

        "a dash at the horizon" crashed Race Car 9 when this test was written (26 Dec): the search changes the tilt while the car drives, the farthest dash then lies above
        the floor, its place is nan, and lane.py put that into its road: ValueError in Lane.known(). Since Race Car 10 such a dash does not count.
        """
        for name, start in STARTS.items():
            with self.subTest(name):
                start = start.result()
                self.assertIsNotNone(start["saw"], f"it never saw the road: {start['story']}")
                self.assertLessEqual(start["saw"], SEEN_S, start["story"])
                self.assertGreater(start["far"], START_CM, start["story"])

    def test_tc_tlt_6_usual_tilt_wins_again(self) -> None:
        """TC-TLT-6: the search has found another tilt. Then somebody carries the car and the camera looks up as usual again: within a second the driver believes in the usual tilt, not in the found one."""
        for name, drive in CARRIED.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertAlmostEqual(LOW, drive["before"], delta=LOW_ERROR, msg="the search had not even found the other tilt before")
                self.assertAlmostEqual(race_driver.TILT, drive["after"], delta=1e-9)
                self.assertLessEqual(drive["saw"], SEEN_S, drive["story"])


class LiftedCarTest(unittest.TestCase):
    """Between the keys W and G somebody takes the car in the hand."""

    def test_tc_tlt_7_measured_tilt_stays(self) -> None:
        """TC-TLT-7: after the warm-up lap a hand lifts the car, tips it, and puts it back. The tilt that a whole lap has measured stays: what the camera sees in the hand says nothing about how it sits."""
        for name, drive in LIFTED.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["ready"], drive["before"])
                self.assertAlmostEqual(drive["measured"], drive["at_g"], delta=1e-9)


class CorrectionTest(unittest.TestCase):
    """What Lane.tilted() does with what the car has learned about its steering: how strongly it turns to the left and to the right, and how much it pulls to one side."""

    def test_tc_tlt_2_steering_is_learned_anew(self) -> None:
        """TC-TLT-2: with every correction of the tilt, also the second one, the car forgets the strengths of its steering: they came from wrong distances."""
        for name, (steering, unsure) in zip(("first correction", "second correction"), CORRECTED.result()):
            with self.subTest(name):
                np.testing.assert_allclose(steering[:2], lane.STRENGTH)
                np.testing.assert_allclose(unsure, lane.UNSURE)

    def test_tc_tlt_3_pull_in_the_new_measure(self) -> None:
        """TC-TLT-3: the pull to one side stays, but in the new cm: on a way that is longer by a quarter it bends less by that much."""
        self.assertAlmostEqual(WRONG[2] / LONGER, CORRECTED.result()[0][0][2])

    def test_tc_tlt_4_same_measure_nothing_forgotten(self) -> None:
        """TC-TLT-4: a tiny correction that changes no distance leaves what the car knows about its steering alone."""
        steering, unsure = CORRECTED.result()[2]
        np.testing.assert_allclose(steering, WRONG)
        np.testing.assert_allclose(unsure, SURE)

    def test_tc_tlt_8_road_ahead_stays_known(self) -> None:
        """TC-TLT-8: right in front of a tight turn, where no dash is in the picture any more, the car finds out that its camera looks higher than it believed. The road ahead that the solid lines have shown goes along to its new, longer distance and stays known.

        Until Race Car 19 it was forgotten in this moment, and the car had to guess in the turn. It came into it with 2 cm of known road instead of 16 (simulation).
        """
        self.addCleanup(lane.LENS.__setitem__, slice(None), list(lane.LENS))
        at = np.arange(-6, 2) * GAP_CM                              # the last dash that it saw lies under its nose
        own = lane.Lane()
        remembers(own, np.stack([at, np.zeros(len(at))], 1), at - at[0], -at[0])
        own.car.t = NOW
        cm = np.arange(0.0, KNOWN_CM + 1.0)
        turn = np.maximum(cm - at[-1], 0.0) / BEND_CM
        places = np.stack([np.minimum(cm, at[-1]) + BEND_CM * np.sin(turn), BEND_CM * (1 - np.cos(turn))], 1)
        along = (cm - at[0]).round()
        own.fore[along.astype(int) % lane.FORE_N] = np.column_stack([places, np.full(len(cm), 3.0), np.full(len(cm), NOW), along])
        before = own.path(0.0, 30.0)[1]
        self.assertGreater(before, STAYS_CM, "it did not know the turn before either, so this shows nothing")
        own.tilted(lane.LENS[4] + HIGHER, lane.LENS[5], LONGER)
        (_, _, direction, _), known = own.path(0.0, 30.0)
        self.assertGreater(known, STAYS_CM, f"cm of road, before the correction {before:.0f}")
        self.assertGreater(direction[int(2 * STAYS_CM)], math.radians(20), "and it is still a turn to the left")


if __name__ == "__main__":
    unittest.main()
