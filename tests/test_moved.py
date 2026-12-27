"""How far the car drove since the last picture, read from the floor in front of it (TC-MOV): race_car/moved.py.

SIMULATION: the floor is drawn by the test itself, through the lens of the program: paper, two solid lines, dashes between them, and the light of lamps on it.

Run only this file:  python -m unittest discover -s tests -p test_moved.py -v
"""

import unittest

import cv2
import numpy as np

import helpers  # noqa: F401  # sets the paths
import lane
from moved import Moved

# =====================================================================
# CONSTANTS
# =====================================================================

WIDTH, HEIGHT, HORIZON = 640, 360, 180                              # the picture of the camera; the floor is only in the rows below the horizon
FRAME_S = 1 / 29                    # the camera of this car sends 29 pictures a second
FAST = 60.0                         # as fast as the car is on a straight piece of the race (cm/s)
PAPER, INK, NOISE = 170.0, 70.0, 2.0                                # brightness of the paper; so much darker is the ink; noise of the camera
DASH_CM, EVERY_CM = 2.0, 4.5        # a dash is so long, and the next one begins so far on
LINE_CM = 6.0                       # the two solid lines, to the left and to the right of the car
LAMPS = ((10.0, 1.5, 1.3), (16.0, -3.0, 2.0))                       # where two lamps are mirrored in the paper: cm ahead of the camera, cm to the left, how wide. Always at the same place in the picture
PICTURES = 12                       # so many are looked at
NEAR_CM = 0.3                       # so exactly the way must be read. At this speed it is 2.1 cm from one picture to the next

# =====================================================================
# HELPERS
# =====================================================================


def picture(driven: float, light: float, seed: int) -> np.ndarray:
    """What the camera sees after so many cm. light: so much brighter is the paper where a lamp is mirrored in it."""
    column, row = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HORIZON, HEIGHT) + 0.5)
    ahead, left = lane.floor(column, row)
    dash = ((ahead + driven) % EVERY_CM < DASH_CM) & (np.abs(left) < 0.35)
    line = np.abs(np.abs(left) - LINE_CM) < 0.35
    floor = PAPER - INK * (dash | line)
    for x, y, wide in LAMPS:                                        # it lies on the paper, but it drives along with the car
        floor = floor + light * np.exp(-((ahead - x) ** 2 + (left - y) ** 2) / (2 * wide ** 2))
    whole = np.full((HEIGHT, WIDTH), PAPER)
    whole[HORIZON:] = np.where((ahead > 0) & (ahead < 120), floor, PAPER)
    whole = whole + np.random.default_rng(seed).normal(0, NOISE, whole.shape)
    return cv2.cvtColor(np.clip(whole, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


# =====================================================================
# PUBLIC
# =====================================================================


class MovedTest(unittest.TestCase):
    """The speed of the car comes from here: from it the driver knows where it is and how much throttle it needs."""

    def test_tc_mov_1_lamps_drive_along(self) -> None:
        """TC-MOV-1: two lamps are mirrored in the paper. Their light stays at the same place in the picture while the floor under it moves. At 60 cm/s the way is read right all the same."""
        for light in (0.0, INK):
            with self.subTest(light=light):
                moved, way = Moved(), FAST * FRAME_S
                said = [moved.see(picture(k * way, light, k), 0.0, FRAME_S, FAST) for k in range(PICTURES + 1)][1:]
                self.assertNotIn(None, said)
                self.assertLess(max(abs(q - way) for q in said), NEAR_CM, f"it drove {way:.2f} cm, the floor said {[round(float(q), 2) for q in said]}")


if __name__ == "__main__":
    unittest.main()
