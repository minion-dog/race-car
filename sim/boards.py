"""Makes boards that nobody has seen before, and reads the three boards of the lab. Only for the tests: the program never gets anything from here.

    board = make(seed, shape, tight)        the same seed gives the same board
    board = real("pink")                    one of the boards of the lab, as it was measured in photos from above (maps/pink.npz)
    numbers(board)                          what the board is like: lap, width of the lane, tightest bends ...

A board is a dictionary. All numbers are centimetres, x to the right, y up, driven clockwise:
    mid, left, right    a point every 0.5 cm; point i of all three lies across the lane. left is the outer line.
                        left and right are the INNER edges of the drawn lines
    dash                x, y, direction (radians) and length of every dash of the middle line
    size                width and height of the board
"""

from pathlib import Path

import numpy as np

# =====================================================================
# CONSTANTS
# =====================================================================

MAPS = Path(__file__).resolve().parent / "maps"
REAL = dict(long=1.035, pink=1.03, white1=1.03)                     # the boards of the lab. A photo from above is not exact: they are so much larger than on it
LONGEST_DASH = 4.3                  # longer dashes on these maps are two that touch each other in the photo (cm)

STEP = 0.5                          # cm between two points of a line
INK = 1.2                           # widest pen (cm)
GAP = 1.5                           # free room between the ink of two neighbouring lanes (cm)
BORDER = 3.5                        # what the board needs beside the lane (cm)
BIG = (110, 170)                    # largest board: short side, long side (cm). The smallest is 60 x 90
MIDDLE = (80, 110)
SMALL = (65, 95)
RIGHT_BENDS = (13, 20)              # the tightest right bend of every board has this radius (cm)
TIGHT_LEFT = (14, 16)               # radius of the tightest left bend of a "tight" board (cm)
EASY_LEFT = 17                      # on the other boards every left bend is wider than this (cm)
TRIES = 20000                       # so many random boards are tried until one obeys all rules

# =====================================================================
# PUBLIC
# =====================================================================


def make(seed: int, shape: str = "free", tight: bool = False, lane: tuple = (10, 14), most: tuple = BIG) -> dict:
    """Makes one board.

    seed: the same seed gives the same board.
    shape: oval, rectangle, triangle, bean, deep bean, L, S or free.
    tight: True = there is a left bend with a radius of only 14-16 cm.
    lane: narrowest and widest lane (cm).
    most: largest board, short side and long side (cm).
    Returns the board (see the top of this file). Raises ValueError when no board obeys all rules.
    """
    rng = np.random.default_rng(seed)
    for _ in range(TRIES):
        board = one_try(rng, shape, tight, lane, most)
        if board is not None:
            return board
    raise ValueError("no such board found")


def real(name: str) -> dict:
    """Reads one of the boards of the lab: long, pink or white1. Returns it like make does."""
    with np.load(MAPS / f"{name}.npz") as stored:
        mid, left, right, dash, size = (stored[q].astype(float) for q in ("mid", "left", "right", "dash", "size"))
    larger = REAL[name]
    after = np.roll(mid, -1, 0)
    if (mid[:, 0] * after[:, 1] - after[:, 0] * mid[:, 1]).sum() > 0:                       # against the clock: turn it round
        mid, left, right = mid[::-1], right[::-1], left[::-1]
    dash = dash[:, :4] * (larger, larger, 1.0, larger)
    dash[:, 3] = np.minimum(dash[:, 3], LONGEST_DASH)
    return dict(mid=mid * larger, left=left * larger, right=right * larger, dash=dash, size=size * larger)


def numbers(board: dict) -> dict:
    """Measures a board: size, lap, lane width, tightest bends, room between neighbouring lanes and to the edge, dashes. All in cm."""
    mid, left, right, dash, size = (np.asarray(board[q], float) for q in ("mid", "left", "right", "dash", "size"))
    n = len(mid)
    step = mean_step(mid)
    bends = bend(mid)
    width = np.hypot(*(left - right).T)
    some = np.arange(0, n, 2)
    lines = np.vstack([left[some], right[some]])
    place = np.tile(some, 2)
    along = np.abs(place[:, None] - place) * step
    apart = np.hypot(lines[:, None, 0] - lines[:, 0], lines[:, None, 1] - lines[:, 1])
    other_lane = np.minimum(along, n * step - along) > 30
    at = np.array([np.hypot(*(mid - q[:2]).T).argmin() for q in dash]) * step
    free = (np.roll(at, -1) - at) % (n * step) - (dash[:, 3] + np.roll(dash[:, 3], -1)) / 2
    return dict(size="%.0fx%.0f" % tuple(size), lap=n * step, lane=float(np.median(width)), narrow=width.min(), wide=width.max(),
                right=1 / max(-bends.min(), 1e-3), left=1 / max(bends.max(), 1e-3), room=apart[other_lane].min() - 2 * INK,
                edge=min(lines.min(), (size - lines).min()) - INK, dashes=len(dash), dash=float(np.median(dash[:, 3])), gap=float(np.median(free)))


# =====================================================================
# ONE BOARD
# =====================================================================


def one_try(rng: np.random.Generator, shape: str, tight: bool, lane: tuple, most: tuple) -> dict | None:
    """Draws one random board. Returns None when it breaks a rule."""
    width = rng.uniform(lane[0] + 0.7, lane[1] - 0.7)
    w = rng.uniform(60, most[0]) - width - BORDER
    h = rng.uniform(90, most[1]) - width - BORDER
    if shape == "oval":
        mid = oval(rng, h)
    else:
        mid = rounded(corners(shape, rng, w, h, width + 2 * INK + GAP), rng, tight, 17 if shape == "deep bean" else 34)
    if mid is None:
        return None
    mid = even(soft(even(mid), 1.2))
    mid = even(mid + wave(rng, len(mid), rng.uniform(0.1, 0.35), 10) * frame(mid)[1])

    bends = bend(mid)
    right_radius, left_radius = 1 / max(-bends.min(), 1e-3), 1 / max(bends.max(), 1e-3)
    if not RIGHT_BENDS[0] <= right_radius <= RIGHT_BENDS[1]:
        return None
    if tight and not TIGHT_LEFT[0] <= left_radius < TIGHT_LEFT[1]:
        return None
    if not tight and left_radius < EASY_LEFT:
        return None
    if shape == "free" and left_radius > 40:                        # a free shape has a dip
        return None

    n = len(mid)
    normal = frame(mid)[1]
    half_left = width / 2 + wave(rng, n, 0.2, 12)
    half_right = width / 2 + wave(rng, n, 0.2, 12)
    left, right = mid + half_left * normal, mid - half_right * normal
    if right_radius - half_right.max() < 1.3 or left_radius - half_left.max() < 1.3:      # a line must not fold in a bend
        return None
    if (half_left + half_right).min() < lane[0] or (half_left + half_right).max() > lane[1]:
        return None

    low = np.vstack([left, right]).min(0) - INK
    high = np.vstack([left, right]).max(0) + INK
    size = np.ceil((high - low + rng.uniform(0.5, 3, 2)) / 5) * 5
    if not (60 <= size.min() <= most[0] and 90 <= size.max() <= most[1]):
        return None
    move = (size - high + low) * rng.uniform(0.2, 0.8, 2) - low
    straight = int(soft(np.abs(bends), 12)[:, 0].argmin())           # point 0 = the straightest place
    mid, left, right = (np.roll(q + move, -straight, 0) for q in (mid, left, right))
    dash = None
    for _ in range(50):
        dash = dashes(mid, rng)
        if dash is not None:
            break
    if dash is None:
        return None

    for _ in range(rng.integers(4)):                                # turn the board, so the dips are not always on the same side
        mid, left, right, dash = (np.c_[size[1] - q[:, 1], q[:, 0], q[:, 2:]] for q in (mid, left, right, dash))
        dash[:, 2] += np.pi / 2
        size = size[::-1]
    dash[:, 2] = (dash[:, 2] + np.pi) % (2 * np.pi) - np.pi
    board = dict(mid=mid, left=left, right=right, dash=dash, size=size.copy())
    return board if numbers(board)["room"] >= GAP else None


def oval(rng: np.random.Generator, h: float) -> np.ndarray:
    """Returns an ellipse of height h. Its tightest bend has the radius a * a / b, chosen between 13.5 and 19.5 cm."""
    angle = np.linspace(0, -2 * np.pi, 800, endpoint=False)
    return np.stack([np.sqrt(rng.uniform(13.5, 19.5) * h / 2) * np.cos(angle), h / 2 * np.sin(angle)], 1)


def corners(shape: str, rng: np.random.Generator, w: float, h: float, need: float) -> list | np.ndarray:
    """Returns the corners of the middle line, clockwise, about w x h cm. need: how far apart two parallel lanes must be (cm)."""
    u = rng.uniform
    need = max(need, 27.0)
    if shape == "rectangle":
        return [(0, 0), (u(0, 5), h), (w, h - u(0, 5)), (w - u(0, 5), 0)]
    if shape == "triangle":
        return [(0, 0), (1.25 * w * u(0.25, 0.75), 1.2 * h), (1.25 * w, u(0, 0.15) * h)]
    if shape == "bean":                                             # one dip in a long side
        d, m, q = u(9, 26), h * u(0.4, 0.6), u(16, 34)
        return [(0, 0), (0, h), (w, h), (w, m + q), (w - d, m), (w, m - q), (w, 0)]
    if shape == "deep bean":                                        # the dip is a U: half a turn to the left. Needs about 90 x 130 cm
        d, m, q = u(28, 34), h * u(0.42, 0.58), u(15.5, 19)
        return [(0, 0), (0, h), (w, h), (w, m + q), (w - d, m + q), (w - d, m - q), (w, m - q), (w, 0)]
    if shape == "L":
        a, b = u(need, max(w - 28, need + 1)), u(need, max(h - 28, need + 1))
        return [(0, 0), (0, h), (a, h), (a, b), (w, b), (w, 0)]
    if shape == "S":                                                # the left side moves over by d, the right side by e
        d = u(9, 30)
        e = d * rng.choice([1, 1, 0, -0.6])
        c = w - max(d, e)
        y1, y3 = h * u(0.15, 0.5, 2)
        y2, y4 = y1 + u(16, 40), y3 + u(16, 40)
        return [(0, 0), (0, y1), (d, y2), (d, h), (c + e, h), (c + e, y4), (c, y3), (c, 0)]
    n = rng.integers(5, 9)                                          # free: 5 to 8 corners around the middle
    angle = -2 * np.pi * (np.arange(n) + u(-0.3, 0.3, n)) / n
    q = u(0.45, 1.15, n)
    return np.stack([q * w / 2 * np.cos(angle), q * h / 2 * np.sin(angle)], 1)


def rounded(points: list | np.ndarray, rng: np.random.Generator, tight: bool, most: float) -> np.ndarray | None:
    """Puts a round bend at every corner, right bends of 13.5 to most cm. Returns None when the bends do not fit between the corners."""
    corner = np.asarray(points, float)
    side = np.roll(corner, -1, 0) - corner
    after = np.arctan2(side[:, 1], side[:, 0])
    before = np.roll(after, 1)
    turn = (after - before + np.pi) % (2 * np.pi) - np.pi
    to_left = turn > 0
    n = len(corner)
    radius = np.where(to_left, rng.uniform(17.5, 32, n), rng.uniform(13.5, most, n))
    radius[rng.choice(np.nonzero(~to_left)[0])] = rng.uniform(13.5, 19.5)           # one right bend is tight on every board
    if tight and to_left.any():
        radius[rng.choice(np.nonzero(to_left)[0])] = rng.uniform(13.6, 15.2)
    cut = radius * np.tan(np.abs(turn) / 2)
    if (cut + np.roll(cut, -1) > np.hypot(*side.T)).any():
        return None
    out = []
    for point, r, t, c, way in zip(corner, radius, turn, cut, before):
        sign = np.sign(t)
        centre = point - c * np.array([np.cos(way), np.sin(way)]) + sign * r * np.array([-np.sin(way), np.cos(way)])
        angle = way - sign * np.pi / 2 + np.linspace(0, t, 120)
        out.append(centre + r * np.stack([np.cos(angle), np.sin(angle)], 1))
    return np.vstack(out)


def dashes(mid: np.ndarray, rng: np.random.Generator) -> np.ndarray | None:
    """Draws the dashes by hand: 1.5-5 cm long, gaps of 1.5-5 cm, not quite regular and not quite on the line. None = try again."""
    n = len(mid)
    step = mean_step(mid)
    lap = n * step
    ink, free = rng.uniform(1.6, 4.7), rng.uniform(1.7, 4.2)
    k = int(round(lap / (ink + free)))
    length = np.clip(ink * rng.normal(1, 0.1, k), 1.5, 5)
    gap = free * rng.normal(1, 0.1, k)
    gap *= (lap - length.sum()) / gap.sum()
    every = (length + np.roll(length, -1)) / 2 + gap
    if gap.min() < 1.5 or gap.max() > 5 or every.min() < 3.5 or every.max() > 8:
        return None
    at = np.r_[0, np.cumsum(length[:-1] / 2 + gap[:-1] + length[1:] / 2)] / step
    way, normal = frame(mid)
    j = np.round(at).astype(int) % n
    x, y = (np.interp(at, np.arange(n + 1), np.r_[mid[:, q], mid[0, q]]) for q in (0, 1))
    angle = np.arctan2(way[j, 1], way[j, 0]) + rng.normal(0, 0.035, k)
    beside = normal[j] * rng.normal(0, 0.12, (k, 1))
    return np.stack([x, y, angle, length], 1) + np.c_[beside, np.zeros((k, 2))]


# =====================================================================
# CLOSED LINES
# =====================================================================


def mean_step(line: np.ndarray) -> float:
    """Returns the distance between two neighbouring points of a closed line (cm)."""
    return np.hypot(*(np.roll(line, -1, 0) - line).T).mean()


def even(line: np.ndarray) -> np.ndarray:
    """Returns the same closed line with a point every 0.5 cm."""
    closed = np.vstack([line, line[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    n = int(round(s[-1] / STEP))
    at = np.arange(n) * s[-1] / n
    return np.stack([np.interp(at, s, closed[:, 0]), np.interp(at, s, closed[:, 1])], 1)


def soft(values: np.ndarray, cm: float) -> np.ndarray:
    """Smooths numbers along the closed lane; cm says how strongly."""
    a = np.asarray(values, float).reshape(len(values), -1)
    f = np.fft.rfftfreq(len(a), STEP)[:, None]
    return np.fft.irfft(np.fft.rfft(a, axis=0) * np.exp(-2 * (np.pi * f * cm) ** 2), len(a), axis=0)


def wave(rng: np.random.Generator, n: int, size: float, cm: float) -> np.ndarray:
    """Returns the slow movement of an unsteady hand, one column of n numbers."""
    w = soft(rng.normal(size=n), cm)
    return size * w / w.std()


def frame(line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the driving direction at every point and the unit vector to the left of it."""
    t = np.roll(line, -2, 0) - np.roll(line, 2, 0)
    t /= np.hypot(*t.T)[:, None]
    return t, np.stack([-t[:, 1], t[:, 0]], 1)


def bend(line: np.ndarray) -> np.ndarray:
    """Returns how much the line bends at every point, measured over 6 cm (1/cm, + = to the left)."""
    t = np.roll(line, -3, 0) - np.roll(line, 3, 0)
    a = np.arctan2(t[:, 1], t[:, 0])
    return ((np.roll(a, -6) - np.roll(a, 6) + np.pi) % (2 * np.pi) - np.pi) / (12 * mean_step(line))
