"""Our car sees another car in front of it (TC-OTH): race_car/other.py. These eyes are only on with the start file "... two cars.bat" (RACE_OTHERS=1).

SIMULATION: the pictures are drawn by the test itself, through the lens of the program: paper, two solid lines, dashes between them, and a dark box as big as our car. No real second car was ever in front of the real car.

Run only this file:  python -m unittest discover -s tests -p test_other.py -v
"""

import os
import unittest
from unittest import mock

import cv2
import numpy as np

import helpers  # noqa: F401  # sets the paths for the next lines
import lane
import other
import race_driver

# =====================================================================
# CONSTANTS
# =====================================================================

WIDTH, HEIGHT, HORIZON = 640, 360, 180                              # the picture of the camera
PAPER, INK, NOISE = 170.0, 70.0, 2.0                                # brightness of the paper; so much darker is the ink; noise of the camera
DASH_CM, EVERY_CM, LINE_CM = 2.0, 4.5, 6.0                          # a dash is so long, the next one begins so far on; so far to both sides lie the solid lines
LONG_CM, WIDE_CM, HIGH_CM = 7.0, 3.3, 4.0                           # the other car (cm)
PLACES = (18.0, 0.0), (26.0, 1.5), (26.0, -2.0), (38.0, 0.0)        # its tail is so far in front of our rear axle, and it stands so far to the left of the middle (cm)
FRAME_S, PICTURES = 1 / 29, 5       # a picture every so many seconds, and so many of them: 3 of 5 have to show it before it counts
NEAR, SIDE_CM, ROUND = 0.07, 1.2, 24                                # so well its distance must be known (a share of it), and its two sides (cm); it is painted over up to so many pixels around it
AHEAD = np.arange(4.0, 110.0, 2.0)  # a straight road, as our car knows it: a point every 2 cm
ROAD = dict(mid=np.stack([AHEAD, 0 * AHEAD], 1), left=np.stack([AHEAD, 0 * AHEAD + LINE_CM], 1), right=np.stack([AHEAD, 0 * AHEAD - LINE_CM], 1), known=106.0, start=4.0, step=2.0, at=0.0, ring=None, sight=1.0)

# =====================================================================
# PUBLIC
# =====================================================================


class OthersTest(unittest.TestCase):
    """What stands on our road (wish of the lecturer, outside of R1 to R7)."""

    def test_tc_oth_1_sees_a_car(self) -> None:
        """TC-OTH-1: another car stands on the road, 18 to 38 cm in front of our rear axle, in the middle or beside it. After five pictures our car knows it: how far away it is, and where its two sides are."""
        for ahead, left in PLACES:
            with self.subTest(f"{ahead:.0f} cm away, {left:+.1f} cm to the left"):
                things = looked_at(picture((ahead, left)))[1]
                self.assertEqual(1, len(things))
                self.assertLess(abs(things[0]["ahead"] - ahead), NEAR * ahead, "cm away")
                self.assertLess(max(abs(things[0]["left"] - left - WIDE_CM / 2), abs(things[0]["right"] - left + WIDE_CM / 2)), SIDE_CM, "its sides (cm)")

    def test_tc_oth_2_an_empty_road(self) -> None:
        """TC-OTH-2: on an empty road there is nothing, and a car that stands beside the road, behind the solid line, is not on it."""
        for place in (None, *BESIDE):
            with self.subTest(place=place):
                self.assertEqual([], looked_at(picture(place))[1])

    def test_tc_oth_3_paints_it_over(self) -> None:
        """TC-OTH-3: before anything looks for dashes and lines, the other car is painted over with paper. Everything else in the picture stays as it was."""
        img = picture(PLACES[0])
        eyes, things = looked_at(img)
        empty = eyes.hide(img, things)
        x0, y0, x1, y1 = (int(q) for q in things[0]["box"])
        self.assertLess(img[y0:y1, x0:x1].mean(), 0.7 * PAPER, "there is no car in this picture, so this shows nothing")
        self.assertGreater(empty[y0:y1, x0:x1].mean(), 0.85 * PAPER)
        changed = (empty != img).any(2)
        changed[max(y0 - ROUND, 0):y1 + ROUND, max(x0 - ROUND, 0):x1 + ROUND] = False
        self.assertFalse(changed.any())

    def test_tc_oth_4_only_with_its_start_file(self) -> None:
        """TC-OTH-4: with the start file of the race there are no such eyes at all, so nothing can be seen by mistake. With RACE_OTHERS=1 there are."""
        for switch, there in (("", False), ("1", True)):
            with self.subTest(RACE_OTHERS=switch), mock.patch.dict(os.environ, RACE_OTHERS=switch):
                self.assertEqual(there, race_driver.RaceDriver().others is not None)


# =====================================================================
# HELPERS
# =====================================================================

BESIDE = [(ahead, side * aside) for ahead, aside in ((24.0, 10.5), (26.0, 15.0), (30.0, 9.0)) for side in (1, -1)]       # a car beside the road: cm ahead, cm to the left of the dashes


def picture(car: tuple[float, float] | None, ends: float = 120.0, floor: float = PAPER) -> np.ndarray:
    """What our camera sees on a straight road. car: another car stands there: its tail is so far in front of our rear axle, its middle so far to the left (cm). ends: there the board ends (cm), and behind it lies a floor of this brightness."""
    column, row = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HORIZON, HEIGHT) + 0.5)
    ahead, left = lane.floor(column, row)
    ink = (np.abs(left) < 0.35) & (ahead % EVERY_CM < DASH_CM) | (np.abs(np.abs(left) - LINE_CM) < 0.35)
    whole = np.full((HEIGHT, WIDTH), PAPER)
    whole[HORIZON:] = np.where((ahead > 0) & (ahead < ends), PAPER - INK * ink, floor)
    whole = np.clip(whole + np.random.default_rng(3).normal(0, NOISE, whole.shape), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(whole, cv2.COLOR_GRAY2BGR)
    if car is not None:
        corners = np.array([(car[0] - lane.AHEAD + a, car[1] + b, h) for a in (0.0, LONG_CM) for b in (-WIDE_CM / 2, WIDE_CM / 2) for h in (0.0, HIGH_CM)])
        points = np.stack(other.in_picture(corners, lane.LENS), 1).astype(np.float32)
        cv2.fillConvexPoly(img, cv2.convexHull(points).round().astype(np.int32), (45, 40, 50))
    return img


def looked_at(img: np.ndarray) -> tuple[other.Others, list[dict]]:
    """Our car stands and looks at this picture PICTURES times. Returns its eyes, and what they say about the road at the end."""
    eyes = other.Others()
    for k in range(PICTURES):
        things = eyes.look(img, 1000.0 + k * FRAME_S, lane.LENS, ROAD)
    return eyes, things


if __name__ == "__main__":
    unittest.main()
