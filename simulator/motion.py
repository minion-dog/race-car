"""Small motion behind the pages: lines of speed drift over the blue, a chequered band moves along the top, now and then a small car drives along the bottom.
Slow and behind everything; nothing flashes. Switched off in the settings, the ground stands still"""
import time
from functools import lru_cache

import cv2
import numpy as np

import options
import ui

W, H, BAND, LINE = 1280, 720, 8, (194, 66, 14)                     # the lines are only a little lighter or darker than the ground: words on them stay readable
CAR_EVERY, CAR_SPEED = 16.0, 330.0                                  # seconds, pixels per second
_rng = np.random.default_rng(8)
LINES = [(float(_rng.uniform(0, 1700)), int(_rng.integers(20, 700)), int(_rng.integers(70, 300)), float(_rng.uniform(50, 190)), int(_rng.integers(2, 4))) for _ in range(16)]      # start, height, length, pixels per second, thick


@lru_cache(1)
def band():
    """The chequered band, a little longer than the window"""
    img = np.zeros((2 * BAND, W + 4 * BAND, 3), np.uint8)
    ui.chequers(img, 0, 0, W + 4 * BAND, BAND)
    return cv2.addWeighted(img, 0.55, np.full_like(img, ui.DEEP), 0.45, 0)


def small_car(img, x, y):
    """Seen from above: yellow body, dark glass, four wheels, a short line of speed behind it"""
    for a, b, long, high, color in ((-58, -1, 34, 2, ui.LIGHT), (-46, 5, 26, 2, ui.LIGHT), (3, -8, 7, 16, ui.INK), (22, -8, 7, 16, ui.INK), (0, -6, 34, 12, ui.YELLOW), (9, -4, 6, 8, ui.INK), (21, -4, 5, 8, ui.INK)):
        cv2.rectangle(img, (int(x + a), int(y + b)), (int(x + a + long - 1), int(y + b + high - 1)), color, -1)


def floor(t=None):
    """The ground of a page, a new picture every time: draw on it"""
    img = ui.floor().copy()
    if options.get("motion"):
        t = time.perf_counter() if t is None else t
        for x, y, long, fast, thick in LINES:
            x = W + 300 - (x + fast * t) % (W + 600)
            cv2.fillConvexPoly(img, ui.slant(x, x + long, y, y + thick), LINE, cv2.LINE_AA, 4)
        k = int(t * 22) % (2 * BAND)
        img[:2 * BAND] = band()[:, k:k + W]
        x = (t % CAR_EVERY) * CAR_SPEED - 60
        if x < W + 60:
            small_car(img, x, H - 9)
    return img


def slide(t, wait=0.0, way=480):
    """How far a plate still is from its place, t seconds after the page has come"""
    if not options.get("motion"):
        return 0
    f = min(max((t - wait) / 0.45, 0.0), 1.0)
    return int(-way * (1 - f) ** 3)