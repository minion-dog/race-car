"""The camera was pushed and looks higher or lower than usual (TC-TLT): the car must find that out by itself.

On 25 Dec a bump tilted the camera of the real car by 2 degrees. All distances came out 30 % too short and Race Car 5 hardly drove any more.
The drives here are SIMULATION, not a result of the real car.

Run only this file:  python -m unittest discover -s tests -p test_tilt.py -v
"""

import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths)
import lane
from runs import KNOCKED, TILTED
from simulations import background, correct_tilt

# =====================================================================
# CONSTANTS
# =====================================================================

TILT_ERROR = 0.01                   # so well the tilt must be known (radians): a third of the push. 20 cm ahead it is a mistake of 1 cm
WRONG = 1.15, 0.90, 0.02            # what a car could have learned about its steering from wrong distances: strength to the left, to the right, pull to one side
SURE = 1e-6                         # and how sure it was of that
HIGHER, LONGER = 0.02, 1.25         # a correction: the camera looks so much higher, so all distances are so much longer
CORRECTED = background(correct_tilt, 4403, "oval", WRONG, SURE, ((HIGHER, LONGER), (HIGHER, LONGER), (0.001, 1.0)))     # two of these, and a tiny one that changes no distance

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
                self.assertGreater(abs(run["true_tilt"] - lane.LENS[4]), 0.5 * TILTED, "the camera was not even pushed")
                self.assertAlmostEqual(run["true_tilt"], run["tilt"], delta=TILT_ERROR, msg=run["story"])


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


if __name__ == "__main__":
    unittest.main()
