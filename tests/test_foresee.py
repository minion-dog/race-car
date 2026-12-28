"""What will the car in front do next (TC-FOR): race_car/foresee.py with its small network, foresee.npz.

SIMULATION: the network was trained on made-up cars on random roads, and the car of these tests is made up, too. No real second car was ever in front of the real car.

Run only this file:  python -m unittest discover -s tests -p test_foresee.py -v
"""

import math
import pathlib
import unittest
from unittest import mock

import numpy as np

import helpers
import race_driver
from foresee import Foresee
from moments import knows

# =====================================================================
# CONSTANTS
# =====================================================================

LOOK_S = 0.035                      # it is seen every so many seconds
LAPS = 2.0                          # our car drives behind it for so many laps
BEHIND_CM = 30.0                    # and stays so far behind it, middle to middle (cm)
USUAL_V, FASTER_V, SWINGS_CM = 32.0, 9.0, 2.5                       # the other car: about so fast, at some places so much faster or slower (cm/s); it swings so far to both sides of the middle (cm). In every lap the same at the same place
LATER_S = 1.0                       # the test asks where it will be so much later (s)
BETTER = 0.67                       # the error must be smaller than this share of the error of "it goes on as now"
LAYERS = {"W0": (92, 96), "b0": (96,), "W1": (96, 64), "b1": (64,), "W2": (64, 31), "b2": (31,)}         # the network: three layers of weights

# =====================================================================
# PUBLIC
# =====================================================================


class ForeseeTest(unittest.TestCase):
    """The forecast for the car in front. Without a second car on the road nobody asks for it."""

    def test_tc_for_1_learns_what_it_usually_does(self) -> None:
        """TC-FOR-1: the car in front swings from side to side and gets faster and slower, in every lap the same at the same places. After one lap behind it the forecast for one second ahead has at most two thirds of the error of
        "it goes on as now", along the road and to the side."""
        driver, _ = knows("long")
        for _ in driver.best_way(4, driver.g):
            pass
        road, own = driver.plans[4], Foresee()
        ring, s, t, errors = road["ring"], 0.0, 1000.0, []
        while s < LAPS * ring:
            side, v = does(s / ring)
            own.see(t, s, side, v, (s - BEHIND_CM, 0.0, v), road)
            if own.ready:
                then = s
                for _ in range(100):
                    then += does(then / ring)[1] * LATER_S / 100
                place, beside = (float(q[0]) for q in own.where(np.array([t + LATER_S]))[:2])
                errors.append([abs(place - then), abs(s + v * LATER_S - then), abs(beside - does(then / ring)[0]), abs(side - does(then / ring)[0])])
            s, t = s + v * LOOK_S, t + LOOK_S
        self.assertGreater(len(errors), 50, "it never said that it knows this car")
        along, along_now, beside, beside_now = np.mean(errors, 0)
        self.assertLess(along, BETTER * along_now, "cm along the road")
        self.assertLess(beside, BETTER * beside_now, "cm to the side")

    def test_tc_for_2_only_a_network(self) -> None:
        """TC-FOR-2: the file foresee.npz has the weights of three layers and nothing else: no road, no board, nothing about a place. And it is the only file that the driver loads, once, when the program begins."""
        with mock.patch("numpy.load", wraps=np.load) as load:
            race_driver.RaceDriver()
        self.assertEqual({"foresee.npz"}, {pathlib.Path(q.args[0]).name for q in load.call_args_list})
        with np.load(helpers.PROGRAM / "foresee.npz") as file:
            self.assertEqual(LAYERS, {name: file[name].shape for name in file.files})


# =====================================================================
# HELPERS
# =====================================================================


def does(lap: float) -> tuple[float, float]:
    """What the car in front does at this place of the lap (0 to 1): how far to the left of the middle it is (cm), and its speed (cm/s)."""
    return SWINGS_CM * math.sin(6 * math.pi * lap), USUAL_V + FASTER_V * math.cos(4 * math.pi * lap)


if __name__ == "__main__":
    unittest.main()
