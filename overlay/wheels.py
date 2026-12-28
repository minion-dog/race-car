"""The front wheels of blue glass in the camera view, as if one sat in the car and saw them through its body. Each one is turned by the same degrees as that wheel of the car.

    draw(img, k)              k = how the car bends just now (1/cm, + = left)
    draw(img, steer=0.3)      only the wish of the program is known (-1 full left to 1 full right)

The wheels were worked out ray by ray before (bake_wheels.py), one picture for every degree; here they are only laid on the picture"""
import math
from pathlib import Path

import cv2
import numpy as np

BASE, TRACK, FULL = 4.46, 2.72, 26.0                                 # cm between the axles, cm between the front wheels, degrees at full steering when nothing better is known
MOST = 34                                                            # there are pictures up to so many degrees
_made = []


def angles(k=None, steer=None):
    """Degrees of the left and of the right wheel, + = left. In a bend the inner wheel turns more. Nothing known: straight"""
    try:
        if k is not None and math.isfinite(k):
            k = min(max(float(k), -0.2), 0.2)
            return tuple(math.degrees(math.atan(BASE * k / (1 - side * k * TRACK / 2))) for side in (1, -1))
        if steer is not None and math.isfinite(steer):
            return (-FULL * min(max(float(steer), -1.0), 1.0),) * 2
    except (TypeError, ValueError):
        pass
    return 0.0, 0.0


def pictures():
    if not _made:
        with np.load(Path(__file__).resolve().parent / "wheels.npz") as q:
            right, (row, col) = q["wheel"], q["at"]
        _made.append((right, right[::-1, :, ::-1].copy(), int(row), int(col)))      # the left wheel is the right one in a mirror
    return _made[0]


def draw(img, k=None, steer=None):
    """Both wheels and their shadows over the picture of the window (1280 x 720)"""
    right, left, row, col = pictures()
    high, wide = right.shape[1:3]
    for made, degrees, x in zip((left, right), angles(k, steer), (1280 - col - wide, col)):
        q = min(max(degrees, -MOST), MOST) + MOST
        a = min(int(q), 2 * MOST - 1)
        f = q - a                                                    # between two degrees: a mixture of both pictures, so that nothing jumps
        glass = cv2.addWeighted(made[a], 1 - f, made[a + 1], f, 0) if f else made[a]
        part = np.ascontiguousarray(img[row:row + high, x:x + wide])
        shows = cv2.cvtColor(cv2.bitwise_not(cv2.extractChannel(glass, 3)), cv2.COLOR_GRAY2BGR)      # so much of the picture is seen through it
        img[row:row + high, x:x + wide] = cv2.add(cv2.multiply(part, shows, scale=1 / 255), cv2.cvtColor(glass, cv2.COLOR_BGRA2BGR))
    return img
