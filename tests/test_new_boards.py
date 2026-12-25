"""Whole races on boards that nobody has seen before (TC-NEW). SIMULATION, not a result of the real car.

Every board is made while the test runs, from a seed. The seeds were written down before the first race was run and a seed is never
changed because its race fails: a race that fails stays here and fails until the driving code can do it. The speed is the one that the
program has after it was started, automatic: gear 3 at first, and one gear faster after every clean lap, up to gear 5.

Run only this file:  python -m unittest discover -s tests -p test_new_boards.py -v
"""

import unittest
from concurrent.futures import Future

import helpers
import sim
import view2
from simulations import background

# =====================================================================
# CONSTANTS
# =====================================================================

RACE_S, WARM_S = helpers.race_car.RACE_S, helpers.race_car.WARM_S   # 60 s and at most 120 s, from the program itself
SHORT_CM = 6.0                                                      # so little straight road before the first bend: about one dash
NIGHT_LANE = dict(view2.PLAIN, road="lane")                         # bright lines on a dark road, the board around it is bright
NIGHT_BOARD = dict(view2.PLAIN, road="board")                       # bright lines on a dark board
BACK = True                                                         # against the clock


def whole_run(seed: int, shape: str, reverse: bool) -> Future:
    """Begins a whole run: the warm-up lap and the race of 60 seconds."""
    return background(sim.race, seed, shape, reverse=reverse, warm_up=WARM_S, seconds=RACE_S)


def first_lap(seed: int, shape: str, tight: bool = False, reverse: bool = False, look: dict | None = None, straight: float | None = None) -> Future:
    """Begins a drive that is over when one whole lap is done, or after 60 seconds. straight: see sim.race."""
    return background(sim.race, seed, shape, tight, reverse, look, seconds=RACE_S, laps=1, straight=straight)


RUNS = [whole_run(4113, "rectangle", False), whole_run(4114, "bean", BACK)]
LAPS = {
    4101: first_lap(4101, "oval"),
    4102: first_lap(4102, "rectangle", reverse=BACK),
    4103: first_lap(4103, "bean"),                                  # the longest: 426 cm
    4104: first_lap(4104, "L", reverse=BACK),
    4105: first_lap(4105, "S"),
    4106: first_lap(4106, "free", reverse=BACK),
    4107: first_lap(4107, "bean", tight=True),
    4108: first_lap(4108, "L", tight=True, reverse=BACK),
    4109: first_lap(4109, "triangle", look=NIGHT_LANE),
    4110: first_lap(4110, "rectangle", reverse=BACK, look=NIGHT_BOARD),
    4111: first_lap(4111, "free", look=view2.choose(4111)),
    4112: first_lap(4112, "S", tight=True, look=view2.choose(4112)),
    4115: first_lap(4115, "L", straight=SHORT_CM),
    4116: first_lap(4116, "bean", reverse=BACK, straight=SHORT_CM),
    4117: first_lap(4117, "S", straight=SHORT_CM),
}

# =====================================================================
# PUBLIC
# =====================================================================


class NewBoardTest(unittest.TestCase):
    """The car starts anywhere on a road that it does not know. Pass = one whole lap in under 60 s without leaving the road (R2, R4, R5)."""

    def check(self, seed: int) -> None:
        """Waits for the race on this board and checks the pass rule of the task."""
        race = LAPS[seed].result()
        self.assertTrue(race["lap_times"], f"board {seed}, lap of {race['lap']:.0f} cm: {race['story']}")
        self.assertLess(race["lap_times"][0], RACE_S, race["story"])

    def test_tc_new_1_oval(self) -> None:
        """TC-NEW-1: an easy oval, with the clock."""
        self.check(4101)

    def test_tc_new_2_rectangle_other_way(self) -> None:
        """TC-NEW-2: an easy rectangle, against the clock."""
        self.check(4102)

    def test_tc_new_3_long_bean(self) -> None:
        """TC-NEW-3: a long road with one dip."""
        self.check(4103)

    def test_tc_new_4_l_shape_other_way(self) -> None:
        """TC-NEW-4: an L, against the clock."""
        self.check(4104)

    def test_tc_new_5_s_shape(self) -> None:
        """TC-NEW-5: a road that changes from left to right and back."""
        self.check(4105)

    def test_tc_new_6_free_shape_other_way(self) -> None:
        """TC-NEW-6: a free shape, against the clock."""
        self.check(4106)

    def test_tc_new_7_tight_bean(self) -> None:
        """TC-NEW-7: a dip with a tight left bend."""
        self.check(4107)

    def test_tc_new_8_tight_l_other_way(self) -> None:
        """TC-NEW-8: an L with a tight bend, against the clock."""
        self.check(4108)

    def test_tc_new_9_dark_lane(self) -> None:
        """TC-NEW-9: bright lines on a dark road, the board around it is bright."""
        self.check(4109)

    def test_tc_new_10_dark_board_other_way(self) -> None:
        """TC-NEW-10: bright lines on a dark board, against the clock."""
        self.check(4110)

    def test_tc_new_11_other_colours(self) -> None:
        """TC-NEW-11: blue pen on a grey board, with a shadow and a sign beside the road."""
        self.check(4111)

    def test_tc_new_12_other_colours_tight(self) -> None:
        """TC-NEW-12: blue pen on a grey board, with a shadow and a tight bend."""
        self.check(4112)

    def test_tc_new_13_whole_run(self) -> None:
        """TC-NEW-13: the car stays on the road for a whole run: the warm-up lap and the race of 60 seconds."""
        for run in RUNS:
            race = run.result()
            with self.subTest(race["story"]):
                self.assertIsNone(race["end"])
                self.assertLess(race["warm_up"], WARM_S)
                self.assertGreater(race["race_laps"], 1)

    def test_tc_new_14_faster_with_memory(self) -> None:
        """TC-NEW-14: when the car knows the road, its laps take less time than the first one, in the middle of the whole race (R3, R6)."""
        for run in RUNS:
            race = run.result()
            with self.subTest(race["story"]):
                self.assertIsNone(race["end"])
                self.assertLess(RACE_S / race["race_laps"], race["lap_times"][0])

    def test_tc_new_15_short_straight(self) -> None:
        """TC-NEW-15: the car is put down where the road is straight for only about 6 cm, then the first bend begins."""
        for seed in (4115, 4116, 4117):
            with self.subTest(seed):
                self.check(seed)


if __name__ == "__main__":
    unittest.main()
