"""Where a sign stands beside the road, and how it gets out of the picture. Race Car 19 has the same formulas in other.py (it looks for other cars with them); they are here once more so that the signs also go with the versions 17 and 18.

    road = road_ahead(driver, turn, gone, half)       what the race program knows of its road now, in cm of the car; None = no road
    along, beside = beside_road(road, x, y)           a place on the floor: so far along this road, so far beside its solid line (less than 0: on the road)
    paint_over(img, box)                              the board and the wall left and right of a box instead of what is in it"""
import math

import cv2
import numpy as np

FIRST, STEP = 4.0, 2.0                                     # the road ahead begins so many cm before the rear axle, a point every so many cm
FAR, SHARE = 110.0, 0.6                                    # so far it is looked at (cm), but never more than this part of a lap
GUESS = 14.0                                               # first lap: so many cm further than it was seen, the road goes on as the program thinks


def road_ahead(driver, turn, gone, half):
    """turn (rad), gone (cm) = how the car moved since the picture that the driver has used last; half = usual width from the middle to the solid line (cm).
    Returns (middle, left line, right line), each one a table of points (ahead, left) every STEP cm"""
    lane = driver.lane
    x, y, th = (float(q) for q in lane.X[:3])
    x, y, th, at = x + gone * math.cos(th + turn / 2), y + gone * math.sin(th + turn / 2), th + turn, lane.at + gone
    if lane.ring is not None and lane.fine is not None:                    # the lap is known
        (px, py, pt, _), _ = lane.path(-FIRST, min(FAR, SHARE * lane.ring), STEP, at=at)
        s = at + FIRST + STEP * np.arange(len(px))
    elif lane.ring is None and driver.road is not None and not driver.road[0]["ring"]:     # the first lap: a point every half cm, only the part that was already seen
        q, _, known, _ = driver.road
        first, last = at + FIRST - q["s0"], q["at"] + max(known + GUESS, 0.0) - q["s0"]
        i = np.arange(max(int(2 * first), 0), min(int(2 * last) + 1, len(q["x"])), int(2 * STEP))
        px, py, pt, s = q["x"][i], q["y"][i], q["th"][i], q["s0"] + 0.5 * i
    else:
        return None
    if len(px) < 3:
        return None
    left, right = lane.width(s, half)
    c, n, out = math.cos(th), math.sin(th), []
    for d in (0.0, left, -right):
        a, b = px - np.sin(pt) * d - x, py + np.cos(pt) * d - y
        out.append(np.stack([c * a + n * b, c * b - n * a], 1))
    return out


def beside_road(road, x, y):
    """x cm ahead of the rear axle, y cm to its left"""
    middle, left, right = road
    q = np.array([x, y], float)
    i = min(max(int(np.argmin(((middle - q) ** 2).sum(1))), 1), len(middle) - 2)
    way = middle[i + 1] - middle[i - 1]
    way = way / max(float(np.hypot(*way)), 1e-6)
    a, b = q - middle[i]
    side = way[0] * b - way[1] * a
    line = (left if side > 0 else right)[i] - middle[i]
    return FIRST + i * STEP + float(way[0] * a + way[1] * b), float(abs(side) - np.hypot(*line))


def paint_over(img, box):
    """box = left, top, right, low (pixels). Changes img"""
    a, b, c, d = max(int(box[0]) - 2, 0), max(int(box[1]), 0), min(int(box[2]) + 2, 639), min(int(box[3]) + 2, 359)
    if c - a < 6 or d - b < 6:                             # it is nearly out of the picture
        return
    sides = [q for q in (empty(img[b:d + 1, max(a - 14, 0):a], b), empty(img[b:d + 1, c + 1:c + 15], b)) if q is not None]
    if sides:
        img[b:d + 1, a:c + 1] = cv2.resize(np.stack([sides[0], sides[-1]], 1).astype(np.uint8), (c + 1 - a, d + 1 - b))


def empty(strip, row):
    """The colour of the empty board (or wall) for each row of a narrow strip that begins at this row of the picture: a line or a dash is darker than what lies above and below it, and gets filled"""
    if strip.shape[1] < 5:
        return None
    q = np.sort(strip, 1)[:, -max(strip.shape[1] // 4, 1)].astype(np.uint8)[None]      # nearly the brightest of each row
    thin, thick = (cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((1, n), np.uint8))[0] for n in (9, 25))
    near = np.arange(row, row + strip.shape[0])[:, None] > 245                          # near the car a line is thick in the picture
    return cv2.blur(np.where(near, thick, thin).astype(np.float32), (1, 5))
