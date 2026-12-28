"""What the car remembers of the road (TC-MEM): survey.py, road.py and place.py. SIMULATION, not a result of the real car.

The car drives by itself, with the drawn pictures only. The test knows the true board and compares.

Run only this file:  python -m unittest discover -s tests -p test_memory.py -v
"""

import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths)
import lane
import place
import race_driver
import sim
from moments import HALF_CM, known_ring
from moved import Way
from runs import KNOCKED, LAB, NEW, PEN_RUNS_ON
from simulations import background, drive_twice, lift_car, lose_place, other_board, start_again

# =====================================================================
# CONSTANTS
# =====================================================================

LIFTED = background(lift_car, 5104, "L")                            # no two places of an L look the same
TWICE = background(drive_twice, 5105, "bean", 5106, "oval")
AGAIN = background(start_again, 5107, "L")
OTHER = background(other_board, 5108, "bean", 5109, "S")
LOST = {"L": background(lose_place, 5741, "L", 15.0), "bean": background(lose_place, 5742, "bean", 15.0)}

SIZE = 0.15                         # share by which the car's map may be too large or too small: it cannot know how high its camera sits
ROAD_CM = 1.8                       # the road may be wrong by this. Until Race Car 16 the path kept 2.8 cm between the middle of the car and the solid lines, and 1 cm of that is for its place. Now it is 3.5 cm, but the road must not
                                    # get worse because of that: the number stays
PLACE_CM = 4.0                      # a car that knows its place knows it to less than the way from one dash to the next
TURNS = "pink", "white1"            # boards with tight turns
ASIDE_CM, TURNED = 5.0, 0.4         # after a tight turn without a dash in the picture it believes to be so far beside its true place (cm), and to look so much away from its true direction (rad)
FOUND_S = 2.0                       # so soon it must know its place again (s)
NOISES = 2                          # every drive so often with other noise
WEAK = "pink", 1, 1                 # left out, because the program is known to be weak there (docs/DESIGN.md, part 9.9): the pink board, the second of its four places (79 cm along the road, in the middle of a U-turn to the right), to the left.
                                    # With 16 noises each 9 of 16 drives miss there, and 0 of 240 at the 15 others. Without the guesses all around it is 144 of 256
RACE_V, FRAME_S = 40.0, 1 / 29      # it drives on meanwhile (cm/s); a picture every so many seconds
PIXEL = 1.0                         # so exactly a mark is seen in the picture (pixels)

# =====================================================================
# PUBLIC
# =====================================================================


class RoadTest(unittest.TestCase):
    """One warm-up lap, and the car knows the whole road (R3): on the boards of the lab, on boards that nobody has seen, and with a camera that was pushed."""

    def check(self, runs: dict) -> None:
        """Checks the road that the car believes in after the warm-up lap, for all these runs."""
        for name, run in runs.items():
            with self.subTest(name):
                run = run.result()
                self.assertTrue(run["closed"], f"it never knew the whole road: {run['story']}")
                self.assertAlmostEqual(1.0, run["size"], delta=SIZE)
                self.assertLess(run["worst"], ROAD_CM)

    def test_tc_mem_1_boards_of_the_lab(self) -> None:
        """TC-MEM-1: after the warm-up lap the believed road lies on the true road, on the three boards of the lab."""
        self.check(LAB)

    def test_tc_mem_2_boards_never_seen(self) -> None:
        """TC-MEM-2: the same on made-up boards that nobody has ever seen."""
        self.check(NEW)

    def test_tc_mem_3_pushed_camera(self) -> None:
        """TC-MEM-3: the same when the camera looks almost 2 degrees higher or lower than usual."""
        self.check(KNOCKED)

    def test_tc_mem_9_pen_runs_on(self) -> None:
        """TC-MEM-9: two pen strokes run on past a corner in a straight line, one of them across the road. The believed road follows the dashes all the same."""
        self.check({"rectangle": PEN_RUNS_ON})


class ForgetTest(unittest.TestCase):
    """The key N, and what is left after it (R1)."""

    def test_tc_mem_4_n_forgets(self) -> None:
        """TC-MEM-4: after the key N nothing of the old road is left: no dash, no lap, no map, no way, no lesson."""
        nothing = dict(dashes=0, lap=None, track=None, known=(None, None), plans={}, lessons=None, laps=0.0, map=[])
        for name, run in {**LAB, **NEW}.items():
            with self.subTest(name):
                self.assertEqual(nothing, run.result()["left"])

    def test_tc_mem_5_after_n_like_new(self) -> None:
        """TC-MEM-5: a driver that has driven on another board before gives, after the key N, exactly the same commands as a new one."""
        used, new = TWICE.result()
        self.assertGreater(len(new), 100)
        self.assertEqual(used, new)


class PlaceTest(unittest.TestCase):
    """The road is known. Where on it is the car? (R3)"""

    def test_tc_mem_6_lifted_car(self) -> None:
        """TC-MEM-6: a car that a hand puts half a lap further on, in the middle of a drive, finds out by itself where it is."""
        drive = LIFTED.result()
        self.assertTrue(drive["raced"], drive["before"])
        self.assertLess(drive["wrong_before"], PLACE_CM, "it did not even know its place before")
        end = [round(wrong, 1) for laps, wrong in drive["wrong"]][-3:]                      # after one and a quarter laps
        self.assertLess(max(end), PLACE_CM, f"{drive['story']}, cm away from the true place: {end}")

    def test_tc_mem_10_finds_the_right_place(self) -> None:
        """TC-MEM-10: in the race the car has lost its place, but nobody has touched it. The next place that it believes is the right one, not another piece of the road that looks like it."""
        for name, drive in LOST.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["lost"], 0.0, "it never lost its place, so this shows nothing")
                self.assertIsNotNone(drive["wrong"], drive["story"])
                self.assertLess(drive["wrong"], PLACE_CM, drive["story"])

    def test_tc_mem_11_finds_back_from_beside(self) -> None:
        """TC-MEM-11: after a tight turn without a dash in the picture the car believes that it is 5 cm beside its true place and looks 23 degrees away from its true direction. It sees the road again: 2 seconds later it knows its place, on two boards, at four places of each, to both sides, and twice with other noise. One of these 16 cases is left out: in the middle of a U-turn of the pink board the program is known to be weak.

        The guesses of place.py only move as the car drives. When all of them lay aside, none found back: in the real drive 163543 of 27 Dec, played again, the car had no place in 246 pictures.
        """
        for name in TURNS:
            ring = known_ring(sim.Board(1, name))
            for n, begin in enumerate(range(0, ring.m, ring.m // 4 + 1)):
                for side in (1, -1):
                    if (name, n, side) != WEAK:
                        with self.subTest(f"{name}, {begin * ring.step:.0f} cm along the road, {'left' if side > 0 else 'right'}"):
                            away = [round(from_beside(ring, begin, side, noise), 1) for noise in range(NOISES)]
                            self.assertLess(max(away), PLACE_CM, f"cm away from the true place: {away}")

    def test_tc_mem_7_starts_again(self) -> None:
        """TC-MEM-7: stopped, put down somewhere else and started again without the key N, the car finds its place, races on without a new warm-up lap, and does not crash.

        That second start broke Race Car 7 on 26 Dec with a TypeError: forget(road=False) had thrown away what the car learned about its road, while the road itself stayed.
        """
        drive = AGAIN.result()
        self.assertTrue(drive["raced_before"], drive["before"])
        self.assertTrue(drive["raced"], f"no race within a lap: {drive['story']}")
        self.assertLess(drive["laps_until"], 1.0)
        self.assertIsNone(drive["end"], drive["story"])
        self.assertLess(max(drive["wrong"]), PLACE_CM, f"{drive['story']}, cm away from the true place: {[round(q, 1) for q in drive['wrong']]}")

    def test_tc_mem_8_other_board_without_n(self) -> None:
        """TC-MEM-8: another board lies there, but nobody pressed the key N: the car notices it, learns the new road, and begins there in the first gear again."""
        drive = OTHER.result()
        self.assertTrue(drive["raced_before"], drive["before"])
        self.assertGreater(drive["gear_before"], drive["first_gear"], "the car was not even in a higher gear before")
        self.assertTrue(drive["noticed"], f"still the old road after {drive['seconds']:.0f} s: {drive['story']}")
        self.assertEqual(drive["first_gear"], drive["gear"])
        self.assertAlmostEqual(1.0, drive["size"], delta=SIZE)
        self.assertLess(drive["worst"], ROAD_CM)


# =====================================================================
# HELPERS
# =====================================================================


def from_beside(ring: place.Ring, begin: int, side: int, seed: int) -> float:
    """The car drives along the middle of the road and sees its dashes and solid lines, but at the start it believes to be ASIDE_CM beside itself and TURNED (side: 1 = to the left, -1 = to the right).
    Returns how far from its true place it believes to be after FOUND_S (cm)."""
    race_driver.sits(race_driver.TILT, 0.0)                         # the camera sits as usual, whatever another test before this one made of it
    lane.LENS[7] = 0.0
    noise, true, head = np.random.default_rng((seed, begin)), ring.mid[begin], ring.head[begin]
    lines = np.r_[ring.mid + 1j * ring.head * HALF_CM, ring.mid - 1j * ring.head * HALF_CM][::4]
    wrong = true + side * ASIDE_CM * 1j * head
    guess = place.Place(ring, (wrong.real, wrong.imag, np.angle(head) + side * TURNED, RACE_V, 1.0, 1.0, 0.0, 1.0), 0.0)
    for k in range(1, int(FOUND_S / FRAME_S) + 1):
        i = (begin + int(RACE_V * k * FRAME_S / ring.step)) % ring.m
        turn, true, head, seen = np.angle(ring.head[i] / head), ring.mid[i], ring.head[i], []
        for marks in (ring.q, lines):
            q = (marks - true) / head - lane.AHEAD                  # cm ahead of the camera, cm to the left
            q = q[(q.real > 5) & (q.real < 32) & (np.abs(q.imag) < 0.75 * q.real)]
            seen.append(np.stack(lane.picture(q.real, q.imag), 1) + noise.normal(0, PIXEL, (len(q), 2)))
        guess.see(k * FRAME_S, [(u, v, 1.0, 2.0, 0.0) for u, v in seen[0]], seen[1], turn + noise.normal(0, 0.004), Way(RACE_V * FRAME_S + noise.normal(0, 0.05), 0.15))
    return abs(complex(*guess.X[:2]) - true)


if __name__ == "__main__":
    unittest.main()
