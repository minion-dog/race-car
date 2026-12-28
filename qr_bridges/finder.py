"""Finds bridge cards in a 640 x 360 picture of the car's camera and reads them.

    finder = Finder()
    seen = finder.look(img)             [Seen(far, side, facing, corners, sure)], the nearest first
    bridge = finder.read(img, seen[0])  card.Bridge, or None: too far away or too blurred

From afar a card is a black square ring around something white with a grey middle: that is found in two brightness masks, then every side of the ring is measured to a part of a pixel.
How big the ring is says how far away the card stands. From near the QR code is read cell by cell: where every cell must be is known from the ring, so it can be read when a cell is
only two pixels wide. The lens bends straight lines, so all geometry is done with the directions in which the pixels look (LENS, measured on the real car for the race program)."""
import math
from collections import namedtuple

import cv2
import numpy as np

import card

# =====================================================================
# CONSTANTS
# =====================================================================

LENS = 290.0, 0.50, 322.0, 180.0, 0.05, -0.005      # zoom, bend, middle column and row, tilt up, roll (rad), as in race_car/lane.py
HORIZON = 194                        # about the row where the floor ends; it moves by 30 rows with the tilt of the camera
ROWS = 45                            # the middle of a card may be so many rows beside where it should be
WINDOWS = (13, 9), (35, 12), (101, 14)               # a pixel is black if it is so much darker than the mean of so many pixels around it: for far, middle and near cards
LEAST, MOST = 11, 330                # the ring is so many pixels high at least, and at most
HOLE = 0.36, 0.84                    # share of the ring that is its hole: 0.64 on paper, more or less with blur
SQUARE = 0.42, 1.45                  # width : height of the ring; a card that is seen from the side is narrow
CONTRAST = 28                        # so much darker than the white the ring has to be (of 255)
SURE = 0.60                          # so well it has to look like a card (1 = the same)
GRID = 30                            # the ring with a little white around it as a picture of so many pixels a side
BORDER = 0.6                         # this little white (cm)
TEXT = 0.22, 0.80                    # brightness in the middle of the code (0 = black, 1 = white)
LEAN, BEHIND = math.cos(math.radians(card.FOLD)), card.MIDDLE * math.sin(math.radians(card.FOLD))      # a card that leans back looks lower, and its middle is so far behind its lower edge (cm)
NEAR = 95.0                          # further away than this nobody has to try to read a card (cm)

Seen = namedtuple("Seen", "far side facing corners sure")      # cm from the lens; rad to the left of the car; how far the card is turned (0 = it looks straight at the camera, + = the car stands to the left of where it looks);
#                                                                corners of the ring in the picture: top left, top right, bottom right, bottom left; how sure (0 to 1)

# =====================================================================
# THE LENS
# =====================================================================


def ways(u, v) -> tuple[np.ndarray, np.ndarray]:
    """Column, row -> to the right and down for every cm ahead, as a lens without any bend would show it"""
    f, w, cx, cy, tilt, roll = LENS
    du, dv, c, s = np.asarray(u, float) - cx, np.asarray(v, float) - cy, math.cos(roll), math.sin(roll)
    du, dv = c * du + s * dv, -s * du + c * dv
    r = np.maximum(np.hypot(du, dv), 1e-6)
    a = np.arctan(w * r / f) / w
    right, down, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
    ahead = np.maximum(z * math.cos(tilt) + down * math.sin(tilt), 0.05)
    return right / ahead, (down * math.cos(tilt) - z * math.sin(tilt)) / ahead


def pixels(right, down) -> tuple[np.ndarray, np.ndarray]:
    """The other way round"""
    f, w, cx, cy, tilt, roll = LENS
    x, d = np.asarray(right, float), np.asarray(down, float)
    z, d = math.cos(tilt) - d * math.sin(tilt), math.sin(tilt) + d * math.cos(tilt)
    flat = np.maximum(np.hypot(x, d), 1e-9)
    r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.5)) * f / w
    du, dv, c, s = r * x / flat, r * d / flat, math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


# =====================================================================
# THE PATTERN
# =====================================================================


def pattern() -> np.ndarray:
    """A card without its text, GRID x GRID, from -1 (black) to 1 (white): the ring, the three corner marks of every QR code, and grey where the text is"""
    n, side = 12, card.FRAME + 2 * BORDER
    big = np.ones((GRID * n, GRID * n), np.float32)

    def box(x0: float, y0: float, x1: float, y1: float, value: float) -> None:
        a, b, c, d = (int(round((q + side / 2) / side * GRID * n)) for q in (y0, y1, x0, x1))
        big[a:b, c:d] = value

    half, inside, code, cell = card.FRAME / 2, card.FRAME / 2 - card.THICK, card.CODE / 2, card.CODE / card.CELLS
    box(-half, -half, half, half, -1)
    box(-inside, -inside, inside, inside, 1)
    box(-code, -code, code, code, 0)
    for x, y in ((-code, -code), (code - 7 * cell, -code), (-code, code - 7 * cell)):
        for k, value in ((0, -1), (1, 1), (2, -1)):
            box(x + k * cell, y + k * cell, x + (7 - k) * cell, y + (7 - k) * cell, value)
    return cv2.resize(cv2.GaussianBlur(big, (0, 0), 0.6 * n), (GRID, GRID), interpolation=cv2.INTER_AREA)


def known_cells() -> tuple[np.ndarray, np.ndarray]:
    """Which cells are the same in every code of this size, and are they black? (corner marks with their white edge, the two dotted lines, one black cell)"""
    known, black = np.zeros((21, 21), bool), np.zeros((21, 21), bool)
    known[6, :], known[:, 6] = True, True
    black[6, ::2], black[::2, 6] = True, True
    for a, b in ((0, 0), (0, 13), (13, 0)):
        known[a:a + 8, b:b + 8] = True
        black[a:a + 8, b:b + 8] = False
    for a, b in ((0, 0), (0, 14), (14, 0)):
        black[a:a + 7, b:b + 7] = True
        black[a + 1:a + 6, b + 1:b + 6] = False
        black[a + 2:a + 5, b + 2:b + 5] = True
    known[13, 8] = black[13, 8] = True
    return known, black


# =====================================================================
# THE FINDER
# =====================================================================


class Finder:
    """Looks for cards. It remembers nothing from one picture to the next."""

    def __init__(self) -> None:
        """Works out the patterns once."""
        self.pattern = pattern()
        self.pattern -= self.pattern.mean()
        self.pattern /= math.sqrt(float((self.pattern ** 2).sum()))
        side = card.FRAME + 2 * BORDER
        q = (np.arange(GRID) + 0.5) / GRID * side - side / 2
        self.places = np.stack(np.meshgrid(q, q), -1).reshape(-1, 2)                  # of the pixels of the pattern on the card (cm from its middle, down)
        self.ring = [np.abs(np.abs(self.places).max(1) - q) < 0.35 for q in (card.FRAME / 2 - card.THICK / 2, card.CODE / 2 + 0.6, card.FRAME / 2 + 0.35)]      # in the black ring, in the white inside it, in the white around it
        self.text = np.abs(self.places).max(1) < 0.2 * card.CODE
        self.known, self.black = known_cells()
        cell, k = card.CODE / card.CELLS, np.arange(card.CELLS * 3)
        q = ((k // 3) + 0.5 + (k % 3 - 1) * 0.22) * cell - card.CODE / 2                      # three by three points in every cell, near its middle
        self.cells = np.stack(np.meshgrid(q, q), -1).reshape(-1, 2)
        self.reader = cv2.QRCodeDetector()

    # ---- find

    def look(self, img: np.ndarray) -> list[Seen]:
        """All cards in this picture, the nearest first."""
        grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = []
        for window, darker in WINDOWS:
            mask = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, darker)
            lines, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if tree is None:
                continue
            for line, (_, _, child, _) in zip(lines, tree[0].tolist()):
                if child < 0 or len(line) < 3 * LEAST:
                    continue
                corners = self.square(line, lines, tree[0], child)
                if corners is None or any(np.abs(corners.mean(0) - q.corners.mean(0)).max() < 0.35 * np.ptp(q.corners[:, 1]) for q in out):
                    continue
                seen = self.measure(grey, corners)
                if seen is not None:
                    out.append(seen)
        return sorted(out, key=lambda q: q.far)

    @staticmethod
    def square(line: np.ndarray, lines: tuple, tree: np.ndarray, child: int) -> np.ndarray | None:
        """The four corners of a black ring with one big hole in it, or None"""
        x, y, w, h = cv2.boundingRect(line)
        if not LEAST <= h <= MOST or not SQUARE[0] * h <= w <= SQUARE[1] * h or x <= 1 or x + w >= 639 or y <= 1 or y + h >= 359 or abs(y + h / 2 - (HORIZON - 0.3 * h)) > ROWS:
            return None
        area = cv2.contourArea(line)
        if area < 0.55 * w * h:
            return None
        hole = 0.0
        while child >= 0:
            hole = max(hole, cv2.contourArea(lines[child]))
            child = tree[child][0]
        if not HOLE[0] * area < hole < HOLE[1] * area:
            return None
        hull = cv2.convexHull(line)
        if area < 0.86 * cv2.contourArea(hull):
            return None
        for share in (0.03, 0.05, 0.07, 0.09):
            four = cv2.approxPolyDP(hull, share * cv2.arcLength(hull, True), True)
            if len(four) <= 4:
                break
        if len(four) != 4:
            return None
        four = four[:, 0].astype(float)
        i = np.argsort(np.arctan2(*(four - four.mean(0)).T[::-1]))                          # round the middle: top left, top right, bottom right, bottom left
        return four[i]

    def measure(self, grey: np.ndarray, corners: np.ndarray) -> Seen | None:
        """Measures the ring to a part of a pixel, compares it with the pattern, and works out where the card stands"""
        flat = self.sharp(grey, corners)
        if flat is None:
            return None
        corners, spots = np.stack(pixels(*flat.T), 1), self.paint(grey, flat, self.places)
        if spots is None:
            return None
        ring, inside, around = (float(np.median(spots[q])) for q in self.ring)
        if min(inside, around) - ring < CONTRAST:
            return None
        text = (float(spots[self.text].mean()) - ring) / (inside - ring)                      # in the middle of the code black and white are about equally many; a corner mark of a code looks like a small card, but it is black there
        if not TEXT[0] < text < TEXT[1]:
            return None
        spots = np.clip(spots, ring, inside)
        spots = spots - spots.mean()
        sure = float((spots.reshape(GRID, GRID) * self.pattern).sum() / math.sqrt(max(float((spots ** 2).sum()), 1e-6)))
        if sure < SURE:
            return None
        left, right = flat[3, 1] - flat[0, 1], flat[2, 1] - flat[1, 1]                       # height of the left and right side for every cm ahead
        if min(left, right) < 1e-3:
            return None
        far = card.FRAME * LEAN / np.array([left, right]) - BEHIND                          # so far ahead both sides stand on the floor (cm)
        x = far * np.array([flat[[0, 3], 0].mean(), flat[[1, 2], 0].mean()])                # and so far to the right
        ahead, aside = float(far.mean()), float(x.mean())
        angle = math.atan2(-aside, ahead)
        turned = math.atan2(far[1] - far[0], max(x[1] - x[0], 1.0))                         # 0 = its face is square to the way of the car
        return Seen(math.hypot(ahead, aside), angle, turned - angle, corners, sure)

    @staticmethod
    def sharp(grey: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
        """Measures the four sides: on many places of each the step from black to white is searched, then a line is laid through them. That is done in the directions of ways(), because in
        the picture the lens bends the sides. Returns the corners as ways(), or None"""
        n, high = 17, float(np.ptp(corners[:, 1]))
        reach = min(max(0.05 * high, 2.0), 6.0)
        steps, k = np.linspace(-reach, reach, 25), np.linspace(0.12, 0.88, n)
        begin = np.stack(ways(*corners.T), 1)
        side = np.roll(begin, -1, 0) - begin
        long = np.hypot(*side.T)
        if long.min() < 1e-3:
            return None
        away = np.stack([side[:, 1], -side[:, 0]], 1) / long[:, None]                       # away from the middle of the ring
        place = begin[:, None] + k[None, :, None] * side[:, None]
        u, v = pixels(place[..., 0], place[..., 1])
        u2, v2 = pixels(*np.moveaxis(place + 1e-3 * away[:, None], -1, 0))
        out = np.stack([u2 - u, v2 - v], -1)
        out /= np.maximum(np.hypot(out[..., 0], out[..., 1]), 1e-9)[..., None]              # the same direction in the picture
        points = np.stack([u, v], -1)[:, :, None] + steps[None, None, :, None] * out[:, :, None]
        g = cv2.remap(grey, points[..., 0].reshape(4 * n, -1).astype(np.float32), points[..., 1].reshape(4 * n, -1).astype(np.float32), cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE).astype(float)
        inside, outside = g[:, :10].min(1), g[:, 13:].max(1)
        middle, i = 0.5 * (inside + outside), np.arange(4 * n)
        first = np.argmax((g >= middle[:, None]) & (np.arange(25) > np.argmin(g[:, :14], 1)[:, None]), 1)      # the first step outside of the black that is bright
        good = (first > 0) & (outside - inside > 12)
        x, y = g[i, first - 1], g[i, first]
        at = steps[first] - (y - middle) / np.maximum(y - x, 1e-6) * (steps[1] - steps[0])
        found = np.stack(ways(u.ravel() + at * out[..., 0].ravel(), v.ravel() + at * out[..., 1].ravel()), 1).reshape(4, n, 2)
        off, good, lines = ((found - place) * away[:, None]).sum(-1), good.reshape(4, n), []
        for j in range(4):
            q = good[j]
            for _ in range(2):                                                              # a second time without the places that lie beside the line
                if q.sum() < 6:
                    return None
                slope, base = np.polyfit(k[q], off[j][q], 1)
                wrong = np.abs(off[j] - base - slope * k)
                q = good[j] & (wrong < max(2.0 * np.median(wrong[good[j]]), 0.004 * long[j]))
            lines.append((begin[j] + away[j] * base, side[j] + away[j] * slope))
        new = []
        for j in range(4):                                                                  # corner j = where the side before it and the side after it cross
            (p, d), (q, e) = lines[j - 1], lines[j]
            cross = d[0] * e[1] - d[1] * e[0]
            if abs(cross) < 1e-9:
                return None
            new.append(p + d * ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / cross)
        new = np.array(new)
        return new if np.abs(new - begin).max() < max(0.25 * long.max(), 0.02) else None

    # ---- read

    @staticmethod
    def paint(grey: np.ndarray, flat: np.ndarray, places: np.ndarray) -> np.ndarray | None:
        """Brightness at these places of the card (cm from the middle of the ring, to the right and down). flat: its corners as ways()"""
        half = card.FRAME / 2
        H = cv2.getPerspectiveTransform(np.float32([(-half, -half), (half, -half), (half, half), (-half, half)]), flat.astype(np.float32))
        q = np.c_[places, np.ones(len(places))] @ H.T
        if (q[:, 2] <= 1e-6).any():
            return None
        u, v = pixels(q[:, 0] / q[:, 2], q[:, 1] / q[:, 2])
        return cv2.remap(grey, u.astype(np.float32).reshape(1, -1), v.astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE)[0].astype(float)

    def cell_picture(self, img: np.ndarray, seen: Seen) -> np.ndarray | None:
        """The code as 21 x 21 numbers: 0 = as black as the ring, 1 = as white as the paper inside it"""
        grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        flat = np.stack(ways(*seen.corners.T), 1)
        q, spots = self.paint(grey, flat, self.cells), self.paint(grey, flat, self.places)
        if q is None or spots is None:
            return None
        ring, inside = (float(np.median(spots[k])) for k in self.ring[:2])
        n = card.CELLS
        return (q.reshape(n, 3, n, 3).mean((1, 3)) - ring) / max(inside - ring, 1.0)

    def read(self, img: np.ndarray, seen: Seen) -> card.Bridge | None:
        """Reads the code of a card that was found in this picture"""
        if seen.far > NEAR:
            return None
        q = self.cell_picture(img, seen)
        return None if q is None else self.decode(q)

    def decode(self, q: np.ndarray) -> card.Bridge | None:
        """Turns the brightness of the cells into the text. The blur of the camera mixes every cell with its neighbours: that is taken out again, more or less of it.
        The three corner marks say how the card stands. Upside down its arrow points to the other side, and so it is understood"""
        light, dark = self.known & ~self.black, self.known & self.black
        turn = max(range(4), key=lambda k: float(np.rot90(q, k)[light].mean() - np.rot90(q, k)[dark].mean()))
        pad = np.pad(np.rot90(q, turn), 1, constant_values=1.0)
        q = pad[1:-1, 1:-1]
        around = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4
        done = set()
        for more in (0.0, 0.6, 1.3):
            fine = q + more * (q - around)
            low, high = float(np.median(fine[dark])), float(np.median(fine[light]))
            if high - low < 0.08:
                continue
            black = fine < 0.5 * (low + high)
            black[self.known] = self.black[self.known]
            key = black.tobytes()
            if key in done:
                continue
            done.add(key)
            bridge = card.understand(self.clean(black) or "?")
            if bridge:
                return bridge if turn == 0 else bridge._replace(way={"LEFT": "RIGHT", "RIGHT": "LEFT"}.get(bridge.way, bridge.way) if turn == 2 else "")
        return None

    def clean(self, black: np.ndarray) -> str:
        """Draws the cells big and sharp and lets OpenCV read them"""
        size, edge = 6, 24
        big = cv2.copyMakeBorder(cv2.resize(np.where(black, 0, 255).astype(np.uint8), None, fx=size, fy=size, interpolation=cv2.INTER_NEAREST), edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=255)
        a, b = float(edge), float(edge + size * card.CELLS - 1)
        try:
            return self.reader.decode(big, np.float32([[(a, a), (b, a), (b, b), (a, b)]]))[0]
        except cv2.error:
            return ""
