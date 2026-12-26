"""What the eyes find in a picture (TC-EYE): eyes.py. The pictures are drawn from made-up boards, so the test knows where every dash is.

Run only this file:  python -m unittest discover -s tests -p test_eyes.py -v
"""

import math
import unittest
from typing import NamedTuple

import cv2
import numpy as np

import helpers  # noqa: F401  (sets the paths)
import eyes
import race_driver
import sim
import view2

# =====================================================================
# CONSTANTS
# =====================================================================

BOARDS = ((5301, "oval"), (5302, "bean"), (5303, "S"))
PLACES = 10                         # pictures from so many places on every board
NEAR_CM, FAR_CM = 7.0, 20.0         # the dashes between these distances are the ones that the car steers by
SAME_CM = 1.5                       # a mark this near to the middle of a true dash means that dash
LONGEST_CM = 10.0                   # no dash is longer, wherever it is: a longer mark can only be a piece of a solid line
FOUND = 0.9                         # share of the true dashes that must be found
RIGHT = 0.95                        # share of the marks that must be true dashes
DASH_INK = 0.75                     # the driver uses only marks with a lower number than this (race_driver.py)
DARK_LANE = dict(view2.PLAIN, road="lane")
PAPER, PALE_INK, DARK_INK = 160, 105, 55                            # how bright the paper, a pale line and dark ink are (0 = black)
PIECES_CM = [(q, q + 3.0) for q in range(8, 26, 6)]                 # dark pieces as long as a dash, from so many cm ahead of the camera to so many
PEN_CM = 0.5                        # as wide as a dash

# =====================================================================
# PUBLIC
# =====================================================================


class Count(NamedTuple):
    """What was compared on some pictures."""

    dashes: int                     # true dashes near the car
    found: int                      # those that have a mark
    marks: int                      # marks near the car
    right: int                      # those that lie on a true dash
    longest: float                  # length of the longest mark, near or far (cm)


class EyesTest(unittest.TestCase):
    """The marks of the eyes against the true dashes."""

    @classmethod
    def setUpClass(cls) -> None:
        """One picture needs one core."""
        cv2.setNumThreads(1)

    def test_tc_eye_1_finds_the_dashes(self) -> None:
        """TC-EYE-1: nearly all dashes near the car are found, at the right place."""
        for name, look in (("clean paper", view2.PLAIN), ("like the real pictures", None)):
            with self.subTest(name):
                count = look_at_boards(look)
                self.assertGreater(count.dashes, 50)
                self.assertGreaterEqual(count.found / count.dashes, FOUND, count)

    def test_tc_eye_2_finds_only_dashes(self) -> None:
        """TC-EYE-2: what the eyes take for a dash near the car really is one."""
        count = look_at_boards()
        self.assertGreater(count.marks, 50)
        self.assertGreaterEqual(count.right / count.marks, RIGHT, count)

    def test_tc_eye_3_solid_line_is_no_dash(self) -> None:
        """TC-EYE-3: on a road without any dashes, only with the two solid lines, the eyes find no dash near the car and nowhere a mark longer than a dash."""
        count = look_at_boards(dashes=False)
        self.assertEqual(0, count.dashes)
        self.assertEqual(0, count.marks)
        self.assertLess(count.longest, LONGEST_CM, "a piece of a solid line was taken for a dash")

    def test_tc_eye_7_dark_piece_of_a_pale_line(self) -> None:
        """TC-EYE-7: dark pieces in a row are dashes, but the same pieces are none when a long line in paler ink goes through them: then the pen was only pressed harder there."""
        for beside in (-4.0, 0.0, 4.0):
            with self.subTest(f"{beside:+.0f} cm beside the middle"):
                self.assertEqual(len(PIECES_CM), len(good_marks(pen_picture(beside, pale_line=False))), "without the pale line they must be dashes")
                self.assertEqual([], good_marks(pen_picture(beside, pale_line=True)))

    def test_tc_eye_4_dark_road(self) -> None:
        """TC-EYE-4: bright dashes on a dark road: the driver notices it while the car stands, and then finds the dashes as well."""
        driver, camera, board = race_driver.RaceDriver(), *camera_on(5304, "rectangle", DARK_LANE)
        for k in range(int(sim.STAND_S * 29)):
            driver.wait(camera.picture(*board.mid[0], board.way[0]), 1000 + k / 29)
        with self.subTest("notices it"):
            self.assertTrue(driver.flip, "after %.0f seconds the driver still takes the dark road for a bright one" % sim.STAND_S)
        with self.subTest("finds the dashes"):
            count = look_at_boards(look=DARK_LANE, dark=True)
            self.assertGreaterEqual(count.found / count.dashes, FOUND, count)

    def test_tc_eye_5_bright_road_stays_bright(self) -> None:
        """TC-EYE-5: on a normal board the driver does not take the road for a dark one."""
        driver, camera, board = race_driver.RaceDriver(), *camera_on(5304, "rectangle", None)
        for k in range(int(sim.STAND_S * 29)):
            driver.wait(camera.picture(*board.mid[0], board.way[0]), 1000 + k / 29)
        self.assertFalse(driver.flip)

    def test_tc_eye_6_empty_pictures(self) -> None:
        """TC-EYE-6: a black, a white and a grey picture have no dashes, and nothing crashes, also when they come during a drive."""
        for name, grey in (("black", 0), ("white", 255), ("grey", 128)):
            picture = np.full((360, 640, 3), grey, np.uint8)
            with self.subTest(name):
                self.assertEqual([], good_marks(picture))
                driver = race_driver.RaceDriver()
                driver.start()
                for k in range(10):
                    driver.see(picture, 1000 + k / 29)
                    driver.act(1000 + k / 29)
                self.assertEqual("NO LINE", driver.act(1000.4)[2])


# =====================================================================
# HELPERS
# =====================================================================


def good_marks(picture: np.ndarray) -> list[tuple]:
    """Returns the marks that the driver would use as dashes. Not those that the edge of the picture cuts off (their last number is 1 or more): nobody can say what they are."""
    return [q for q in eyes.dashes(picture)[0] if q[4] < DASH_INK]


def pen_picture(beside: float, pale_line: bool) -> np.ndarray:
    """Draws a camera picture of white paper with dark pieces in a row, straight ahead of the car. beside: so far to the left (cm). pale_line: a line in paler ink goes through them all."""
    picture = np.full((360, 640), PAPER, np.uint8)
    for (begin, end), grey in [((6.0, 60.0), PALE_INK)] * pale_line + [(q, DARK_INK) for q in PIECES_CM]:
        ahead = np.linspace(begin, end, 40)
        edges = [sim.picture_of(q, np.full(40, beside + side * PEN_CM / 2)) for q, side in ((ahead, 1), (ahead[::-1], -1))]
        cv2.fillPoly(picture, [np.int32(np.concatenate([np.stack(q, 1) for q in edges]) * 16)], grey, cv2.LINE_AA, 4)
    return cv2.cvtColor(cv2.GaussianBlur(picture, (3, 3), 0.8), cv2.COLOR_GRAY2BGR)


def camera_on(seed: int, shape: str, look: dict | None, dashes: bool = True) -> tuple[sim.Camera, sim.Board]:
    """Makes a board and a camera for it."""
    board = sim.Board(seed, shape)
    if not dashes:
        board.dash = board.dash[:0]
    return sim.Camera(board, np.random.default_rng(seed), look=look, flat=True), board


def look_at_boards(look: dict | None = view2.PLAIN, dark: bool = False, dashes: bool = True) -> Count:
    """Takes pictures from the middle of the road, all the way round every board, and compares the marks near the car with the true dashes.

    look: view2.PLAIN = clean paper: so every wrong mark is a mistake of the eyes. None = grey and dirty like the pictures of the real car (real_look.py).
    """
    total, longest = np.zeros(4, int), 0.0
    for seed, shape in BOARDS:
        camera, board = camera_on(seed, shape, look, dashes)
        for place in range(0, board.n, board.n // PLACES):
            (x, y), way = board.mid[place], board.way[place]
            picture = camera.picture(x, y, way)
            marks = good_marks(255 - picture if dark else picture)
            total += compare(marks, *dashes_before_car(board, x, y, way))
            longest = max([longest] + [q[3] for q in marks])
    return Count(*total.tolist(), longest)


def dashes_before_car(board: sim.Board, x: float, y: float, way: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns the middle of every dash as cm ahead of the camera and cm to its left."""
    c, s = math.cos(way), math.sin(way)
    dx, dy = board.dash[:, 0] - x - sim.AHEAD * c, board.dash[:, 1] - y - sim.AHEAD * s
    return c * dx + s * dy, -s * dx + c * dy


def compare(marks: list[tuple], ahead: np.ndarray, left: np.ndarray) -> tuple[int, int, int, int]:
    """Counts for one picture: true dashes near the car, how many of them were found, marks near the car, how many of them are right."""
    u, v = sim.picture_of(np.maximum(ahead, 1.0), left)
    whole = (ahead > NEAR_CM) & (np.hypot(ahead, left) < FAR_CM) & (u > 40) & (u < 600) & (v < 335)       # not cut off by the edge of the picture
    seen = np.array([sim.floor_of(q[0], q[1]) for q in marks]).reshape(-1, 2)
    apart = np.hypot(seen[:, 0, None] - ahead, seen[:, 1, None] - left)                                     # one row a mark, one column a dash
    near = np.hypot(*seen.T) < FAR_CM
    found = (apart[:, whole] < SAME_CM).any(0).sum() if len(marks) else 0
    right = (apart[near] < SAME_CM).any(1).sum() if near.any() and len(ahead) else 0
    return int(whole.sum()), int(found), int(near.sum()), int(right)


if __name__ == "__main__":
    unittest.main()
