"""Whole runs on boards that nobody has seen before, and on the three boards of the lab (TC-NEW). SIMULATION, not a result of the real car.

Every made-up board is made from a seed while the test runs. The seeds stand in runs.py, with the rule for them.

Run only this file:  python -m unittest discover -s tests -p test_new_boards.py -v
"""

import unittest

import helpers  # sets the paths
from runs import LAB, NEW, RACE_S, ROUGH

# =====================================================================
# CONSTANTS
# =====================================================================

LAP_S = helpers.race_car.RACE_S     # the task: one whole lap in less than 60 seconds
RACES = {**LAB, "rectangle": NEW["rectangle"], "bean, against the clock": NEW["bean, against the clock"]}       # these runs go on with a race after the warm-up lap

# =====================================================================
# PUBLIC
# =====================================================================


class NewBoardTest(unittest.TestCase):
    """The car starts anywhere on a road that it does not know. Pass = one whole lap in under 60 s without leaving the road (R2, R4, R5)."""

    def check(self, run: dict) -> None:
        """Checks the pass rule of the task for one run."""
        run = run.result()
        self.assertIsNone(run["end"], run["story"])
        self.assertTrue(run["lap_times"], run["story"])
        self.assertLess(run["lap_times"][0], LAP_S, run["story"])

    def test_tc_new_1_rectangle(self) -> None:
        """TC-NEW-1: an easy rectangle."""
        self.check(NEW["rectangle"])

    def test_tc_new_2_bean_other_way(self) -> None:
        """TC-NEW-2: a road with one dip, against the clock."""
        self.check(NEW["bean, against the clock"])

    def test_tc_new_3_s_shape(self) -> None:
        """TC-NEW-3: a road that changes from left to right and back, with a car that answers slowly to the steering."""
        self.check(NEW["S"])

    def test_tc_new_4_free_shape_other_way(self) -> None:
        """TC-NEW-4: a free shape, against the clock, with a car that answers quickly."""
        self.check(NEW["free, against the clock"])

    def test_tc_new_5_tight_l_other_way(self) -> None:
        """TC-NEW-5: an L with a tight bend, against the clock."""
        self.check(NEW["tight L, against the clock"])

    def test_tc_new_6_other_colours_tight(self) -> None:
        """TC-NEW-6: blue pen on a grey board, with a shadow and a tight bend."""
        self.check(NEW["tight S, blue pen"])

    def test_tc_new_7_dark_lane(self) -> None:
        """TC-NEW-7: bright lines on a dark road, the board around it is bright."""
        self.check(NEW["triangle, dark road"])

    def test_tc_new_8_short_straight(self) -> None:
        """TC-NEW-8: the car is put down where the road is straight for only about 6 cm, then the first bend begins."""
        self.check(NEW["S, short straight"])

    def test_tc_new_9_boards_of_the_lab(self) -> None:
        """TC-NEW-9: the three boards of the lab, as the simulator knows them."""
        for name, run in LAB.items():
            with self.subTest(name):
                self.check(run)

    def test_tc_new_12_as_rough_as_the_real_car(self) -> None:
        """TC-NEW-12: the three boards of the lab with a car as rough as the real one: its speed jumps by itself and its wheels rub when they are turned as far as they go."""
        for name, run in ROUGH.items():
            with self.subTest(name):
                self.check(run)


class RaceTest(unittest.TestCase):
    """The warm-up lap, and then the race on the road that the car has learned (R3, R4, R5)."""

    def test_tc_new_10_race_after_the_warm_up(self) -> None:
        """TC-NEW-10: the race begins by itself after the warm-up lap, and the car stays on the road in it."""
        for name, run in RACES.items():
            with self.subTest(name):
                run = run.result()
                self.assertTrue(run["closed"], run["story"])
                self.assertIsNone(run["end"], run["story"])
                self.assertAlmostEqual(RACE_S, run["race_s"], delta=0.1)

    def test_tc_new_11_faster_with_memory(self) -> None:
        """TC-NEW-11: when the car knows the road, a lap takes less time than the first one."""
        for name, run in RACES.items():
            with self.subTest(name):
                run = run.result()
                self.assertTrue(run["lap_times"], run["story"])
                self.assertLess(run["race_s"] / max(run["race_laps"], 1e-9), run["lap_times"][0], run["story"])


if __name__ == "__main__":
    unittest.main()
