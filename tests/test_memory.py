"""What the car remembers of the road (TC-MEM): lane.py and place.py. SIMULATION, not a result of the real car.

The car drives by itself, with the drawn pictures only. The test knows the true board and compares. Where the test measures cm, the camera
is exactly as measured on the real car: so every cm that is wrong is a mistake of the memory.

Run only this file:  python -m unittest discover -s tests -p test_memory.py -v
"""

import unittest

import helpers  # noqa: F401  (sets the paths)
from simulations import MOST_LAPS, background, drive_twice, learn_lap, lift_car, other_board, start_again

# =====================================================================
# CONSTANTS
# =====================================================================

LAPS = {
    "oval": background(learn_lap, 5101, "oval"),                    # its two halves are equal: the lap must not be closed after half of it
    "bean, against the clock": background(learn_lap, 5102, "bean", True),
    "L": background(learn_lap, 5103, "L"),
}
LIFTED = background(lift_car, 5104, "L")                            # no two places of an L look the same
TWICE = background(drive_twice, 5105, "bean", 5106, "oval")
AGAIN = background(start_again, 5107, "L")
OTHER = background(other_board, 5108, "bean", 5109, "S")

LAP_ERROR = 0.03                    # share of the lap by which the remembered one may be too long or too short
MOSTLY_CM = 1.0                     # half of all remembered dashes must lie nearer than this to the true middle of the road
LANE_CM = 5.0                       # and every single one must lie inside the lane: the narrowest lane is 10 cm wide
PLACE_CM = 4.0                      # a car that knows its place knows it to about half a dash
LINES_MOSTLY_CM = 0.5               # half of all remembered distances to a solid line must be better than this: it is as wide as the pen
LINES_MOST_CM = 1.65                # and every single one better than this: it is half the width of the car

# =====================================================================
# PUBLIC
# =====================================================================


class MemoryTest(unittest.TestCase):
    """The car learns a road with its own camera, uses it as often as it likes, and forgets it with the key N (R1, R3)."""

    def test_tc_mem_1_lap_closes(self) -> None:
        """TC-MEM-1: after less than two laps the car has noticed that it came round, on every board."""
        for name, lap in LAPS.items():
            with self.subTest(name):
                self.assertTrue(lap.result()["closed"], f"not after {MOST_LAPS} laps: {lap.result()['story']}")

    def test_tc_mem_2_right_length(self) -> None:
        """TC-MEM-2: the remembered lap is as long as the true one, not half of it and not two laps."""
        for name, lap in LAPS.items():
            with self.subTest(name):
                lap = lap.result()
                self.assertTrue(lap["closed"], lap["story"])
                self.assertAlmostEqual(lap["lap"], lap["true_lap"], delta=LAP_ERROR * lap["true_lap"])
                self.assertAlmostEqual(lap["dashes"], lap["true_dashes"], delta=0.1 * lap["true_dashes"])

    def test_tc_mem_3_right_place(self) -> None:
        """TC-MEM-3: the remembered road lies on the true road."""
        for name, lap in LAPS.items():
            with self.subTest(name):
                lap = lap.result()
                self.assertTrue(lap["closed"], lap["story"])
                self.assertLess(lap["beside_mostly"], MOSTLY_CM)
                self.assertLess(lap["beside_most"], LANE_CM)

    def test_tc_mem_4_n_forgets(self) -> None:
        """TC-MEM-4: after the key N nothing of the old road is left: no dash, no lap, no map."""
        for name, lap in LAPS.items():
            with self.subTest(name):
                lap = lap.result()
                self.assertEqual((0, False, 0.0, 0), (lap["left"], lap["left_track"], lap["left_laps"], lap["left_map"]))

    def test_tc_mem_5_after_n_like_new(self) -> None:
        """TC-MEM-5: a driver that has driven on another board before gives, after the key N, exactly the same commands as a new one."""
        used, new = TWICE.result()
        self.assertGreater(len(new), 100)
        self.assertEqual(used, new)

    def test_tc_mem_6_lifted_car(self) -> None:
        """TC-MEM-6: a car that a hand puts half a lap further on, in the middle of a drive, finds out by itself where it is."""
        drive = LIFTED.result()
        self.assertTrue(drive["closed"], drive["story"])
        self.assertLess(drive["before"], PLACE_CM, "it did not even know its place before")
        end = [wrong for laps, wrong in drive["after"]][-3:]        # after one and a quarter laps
        self.assertLess(max(end), PLACE_CM, f"{drive['story']}, cm away from the true place: {end}")

    def test_tc_mem_7_starts_again(self) -> None:
        """TC-MEM-7: stopped, put down somewhere else and started again without the key N, the car races again without a new warm-up lap and knows its place."""
        drive = AGAIN.result()
        self.assertTrue(drive["raced_before"], drive["before"])
        self.assertTrue(drive["raced"], f"no race within a lap: {drive['story']}")
        self.assertLess(drive["laps_until"], 1.0)
        self.assertIsNone(drive["end"], drive["story"])
        self.assertLess(max(drive["wrong"]), PLACE_CM, f"{drive['story']}, cm away from the true place: {[round(q, 1) for q in drive['wrong']]}")

    def test_tc_mem_8_other_board_without_n(self) -> None:
        """TC-MEM-8: another board lies there, but nobody pressed the key N: the car stays on the road for 60 seconds all the same."""
        drive = OTHER.result()
        self.assertTrue(drive["raced_before"], drive["before"])
        self.assertIsNone(drive["end"], drive["story"])
        self.assertGreater(drive["laps"], 1.0, drive["story"])

    def test_tc_mem_9_solid_lines(self) -> None:
        """TC-MEM-9: the car knows how far the solid lines are from the middle of the road, left and right, at every place of the lap."""
        for name, lap in LAPS.items():
            lap = lap.result()
            for side in ("left", "right"):
                with self.subTest(f"{name}, {side}"):
                    self.assertTrue(lap["closed"], lap["story"])
                    wrong = sorted(lap["lines"][side])
                    self.assertLess(wrong[len(wrong) // 2], LINES_MOSTLY_CM)
                    self.assertLess(wrong[-1], LINES_MOST_CM)


if __name__ == "__main__":
    unittest.main()
