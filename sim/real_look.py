"""Paints a board as the pictures of the real car show it. Only for the tests: the program never gets anything from here.

    look = choose("long", rng)                      how this board of the lab looks. For every other name: something in between, by chance
    picture = paint(board, look, rng, 10)           the board from above in grey, 10 pixels a cm, with 40 cm of floor around it. Row 0 is the bottom
    height = hills(board, look, rng)                the paper is not flat: its height in cm, one number every 2 cm

All numbers were measured in the films of the real drives of 25 Dec 2026 (0 = black, 255 = white). The boards are drawn by hand: a line is
not equally wide and dark everywhere, a dash is not equally dark from end to end, and there is dirt that looks a bit like a dash."""

import math

import cv2
import numpy as np

from view2 import EDGE, shifted

# =====================================================================
# CONSTANTS
# =====================================================================

FINE = 4                            # a thin line is drawn with a quarter of a pixel
INK_BESIDE = 0.4                    # the middle of a solid line lies so far outside of its inner edge (cm)

# paper: how bright the board is. line, dash: width of the solid lines and of the dashes (cm). keep: share of a dash on the map that is really ink.
# line_ink, dash_ink: how bright they are, against the paper. beside: the floor of the room, against the paper. soft: how soft the pictures are (pixels).
# shutter: so long it is open, from and to (s). hills: the paper goes up and down by about so much (cm). dirt: dark specks on every 1000 cm2
LOOK = dict(
    long=dict(paper=152, line=0.29, dash=0.50, keep=1.00, line_ink=0.24, dash_ink=0.40, beside=0.53, soft=0.85, shutter=(0.005, 0.009), hills=0.23, dirt=0.6),
    pink=dict(paper=128, line=0.23, dash=0.50, keep=0.95, line_ink=0.30, dash_ink=0.44, beside=0.80, soft=1.30, shutter=(0.008, 0.014), hills=0.27, dirt=3.0),
    white1=dict(paper=152, line=0.30, dash=0.75, keep=0.78, line_ink=0.35, dash_ink=0.32, beside=0.61, soft=1.00, shutter=(0.003, 0.006), hills=0.36, dirt=1.7))
OTHERS = dict(paper=(125, 165), line=(0.23, 0.38), dash=(0.45, 0.80), line_ink=(0.24, 0.36), dash_ink=(0.32, 0.42), beside=(0.53, 0.80), soft=(0.85, 1.60),
              shutter=(0.005, 0.011))                               # any other board: something between these
OTHERS_SAME = dict(keep=1.0, hills=0.28, dirt=1.7)

SIGNS = dict(white1=[(41.5, 63.5, "#1", 4.0)])                      # what else is written on the board: x, y (cm), text, height (cm)
STRIPS = dict(white1=[(44.4, 5.0, 90, 12.0, 0.9, 0.65)],            # tape across the road, where it begins: x, y (cm), direction (degrees), length, width (cm), how bright
              long=[(54.0, 80.75, 0, 3.0, 0.35, 0.30), (54.0, 80.75, 90, 2.0, 0.50, 0.30)])            # a pen stroke across a dash: the eyes take it for a piece of a line
PALE = dict(pink=((0, 10, 15, 21, 30, 60), (1.0, 1.0, 0.93, 0.89, 0.84, 0.84)))         # on this board ink gets paler far away: so much of its darkness is left at so many cm
LIGHT = ((0, 64, 192, 320, 448, 576, 639), (0.88, 0.91, 1.06, 1.11, 1.03, 0.85, 0.80))  # at these columns the picture is so bright: darker at both sides

HILL = 26.0                         # so wide is a hill of the paper (cm)
CELL = 2.0                          # one number of the height every so many cm
PIECE = 1.5                         # every so many cm a solid line gets a new width and a new ink
WIDTH_VARIES, INK_VARIES = 0.25, 14.0                               # by about so much: share of the width; brightness
DASH_VARIES, PIECES = 0.16, 6       # so much does the ink vary within a dash (share of the brightness of the paper), in so many pieces
SPECK = 0.49                        # brightness of a small speck against the paper

# =====================================================================
# PUBLIC
# =====================================================================


def choose(name: str, rng: np.random.Generator) -> dict:
    """Returns the look of one of the boards in LOOK, or by chance one that lies between OTHERS. The shutter is one number (s), as it is in one drive."""
    look = dict(LOOK[name]) if name in LOOK else dict(OTHERS_SAME, **{what: between if what == "shutter" else rng.uniform(*between) for what, between in OTHERS.items()})
    look["shutter"] = rng.uniform(*look["shutter"])
    return look


def paint(board, look: dict, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Paints a sim.Board from above in grey. scale: pixels per cm."""
    return Painter(board, look, rng, scale).picture()


def hills(board, look: dict, rng: np.random.Generator) -> np.ndarray:
    """Returns the height of the paper (cm), one number every CELL cm, floor around the board included. The car nods and rolls over it, and what lies higher looks nearer."""
    wide, high = (int((q + 2 * EDGE) / CELL) + 2 for q in board.size)
    height = cv2.GaussianBlur(rng.normal(0, 1, (high, wide)).astype(np.float32), (0, 0), HILL / CELL / math.sqrt(2), borderType=cv2.BORDER_REFLECT)
    return height / height.std() * look["hills"]


def paler(name: str, cm: np.ndarray) -> np.ndarray | None:
    """Returns how much of the darkness of the ink is left at these distances from the camera (1 = all). None: on this board it is as dark everywhere."""
    return np.interp(cm, *PALE[name]) if name in PALE else None


def light() -> np.ndarray:
    """Returns how bright every column of the picture is (1 = as bright as the paper)."""
    return cv2.blur(np.interp(np.arange(640), *LIGHT)[None], (61, 1), borderType=cv2.BORDER_REPLICATE)


# =====================================================================
# THE PAINTER
# =====================================================================


class Painter:
    """Paints one board, layer by layer: floor, paper, lines, dashes, signs, dirt."""

    def __init__(self, board, look: dict, rng: np.random.Generator, scale: float):
        self.board, self.look, self.rng, self.scale = board, look, rng, scale
        self.paper, self.beside = int(look["paper"]), int(look["beside"] * look["paper"])
        wide, high = (int((q + 2 * EDGE) * scale) for q in board.size)
        self.out = np.full((high, wide), self.beside, np.uint8)

    def picture(self) -> np.ndarray:
        """Returns the finished picture."""
        self.paint_joint()
        wide, high = self.board.size
        self.fill([[0, 0], [wide, 0], [wide, high], [0, high]], self.paper)
        self.paint_line(self.board.left, INK_BESIDE)
        self.paint_line(self.board.right, -INK_BESIDE)
        for stroke in self.board.strokes:
            self.paint_stroke(stroke)
        for x, y, angle, length in self.board.dash[:, :4]:
            self.paint_dash(np.array([x, y]), angle, length)
        for sign in SIGNS.get(self.board.name, ()):
            self.write(*sign)
        for strip in STRIPS.get(self.board.name, ()):
            self.paint_strip(*strip)
        self.paint_dirt()
        return cv2.GaussianBlur(self.out, (0, 0), 0.5)

    # ---- helpers

    def pixels(self, points) -> np.ndarray:
        """cm on the board -> column, row in the picture, in steps of 1 / FINE pixel"""
        return np.round((np.asarray(points, float) + EDGE) * self.scale * FINE).astype(np.int32)

    def fill(self, corners, grey: float) -> None:
        """Paints an area. corners in cm."""
        cv2.fillPoly(self.out, [self.pixels(corners)], int(min(max(grey, 0), 255)), cv2.LINE_AA, 2)

    # ---- the layers

    def paint_joint(self) -> None:
        """Paints the joint between two rows of tiles somewhere on the floor of the room."""
        (x, y), angle = self.rng.uniform(-25, self.board.size + 25), self.rng.choice((0.0, math.pi / 2)) + 0.3
        far = 300 * np.array([math.cos(angle), math.sin(angle)])
        begin, end = self.pixels([(x, y) - far, (x, y) + far]).tolist()
        cv2.line(self.out, begin, end, int(0.8 * self.beside), 3, cv2.LINE_AA, 2)

    def paint_line(self, line: np.ndarray, beside: float) -> None:
        """Paints a solid line. line: its inner edge. beside: so far to the left of that is the middle of the ink (cm)."""
        middle, n = shifted(line, beside), len(line)
        some = max(int(PIECE / self.board.step), 2)
        hand = self.rng.normal(0, 1, (2, n // some + 1))
        wider, brighter = (np.convolve(np.r_[q[-1], q, q[0]], [0.25, 0.5, 0.25], "valid") for q in hand)
        for k, begin in enumerate(range(0, n, some)):
            piece = self.pixels(middle[np.arange(begin, begin + some + 1) % n]).reshape(-1, 1, 2)
            width = max(int(round(self.look["line"] * self.scale * (1 + WIDTH_VARIES * wider[k]))), 2)
            grey = int(min(max(self.look["line_ink"] * self.paper + INK_VARIES * brighter[k], 15), 110))
            cv2.polylines(self.out, [piece], False, grey, width, cv2.LINE_AA, 2)

    def paint_stroke(self, ends: np.ndarray) -> None:
        """Paints a straight pen stroke with the pen of the solid lines. ends: where it begins and ends (cm)."""
        width = max(int(round(self.look["line"] * self.scale)), 2)
        cv2.polylines(self.out, [self.pixels(ends).reshape(-1, 1, 2)], False, int(self.look["line_ink"] * self.paper), width, cv2.LINE_AA, 2)

    def paint_dash(self, middle: np.ndarray, angle: float, length: float) -> None:
        """Paints one dash: a pen stroke with straight ends, in PIECES pieces, each a little lighter or darker than the one before."""
        along = 0.5 * self.look["keep"] * length * np.array([math.cos(angle), math.sin(angle)])
        across = 0.5 * self.look["dash"] * self.rng.uniform(0.85, 1.15) * np.array([-math.sin(angle), math.cos(angle)])
        ink = np.cumsum(self.rng.normal(0, 1, PIECES)) / 2.2
        ink = self.paper * (self.look["dash_ink"] + DASH_VARIES * (ink - ink.mean()))
        for k in range(PIECES):
            begin, end = middle + (2 * k / PIECES - 1) * along, middle + (2 * (k + 1) / PIECES - 1) * along
            self.fill([begin - across, end - across, end + across, begin + across], min(max(ink[k], 15), 0.8 * self.paper))

    def write(self, x: float, y: float, text: str, high: float) -> None:
        """Writes a sign on the board: lower left corner and height in cm."""
        letters = np.zeros((int(1.6 * high * self.scale), int(3 * high * self.scale)), np.uint8)
        cv2.putText(letters, text, (4, int(1.3 * high * self.scale)), 0, high * self.scale / 21, 255, int(0.45 * self.scale), cv2.LINE_AA)
        letters = letters[np.ix_(letters.any(1), letters.any(0))][::-1]
        row, column = int((y + EDGE) * self.scale), int((x + EDGE) * self.scale)
        part = self.out[row:row + letters.shape[0], column:column + letters.shape[1]]
        ink = int(self.look["line_ink"] * self.paper)
        part[:] = np.minimum(part, 255 - letters.astype(np.int32) * (255 - ink) // 255)

    def paint_strip(self, x: float, y: float, degrees: float, length: float, width: float, bright: float) -> None:
        """Paints a strip of tape or a pen stroke, in short pieces that are not equally bright."""
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        for g in np.arange(-length / 2, length / 2, 0.5):
            corners = [(x + c * (g + i) - s * j, y + s * (g + i) + c * j) for i, j in ((0, -width / 2), (0.5, -width / 2), (0.5, width / 2), (0, width / 2))]
            self.fill(corners, self.paper * (bright + self.rng.uniform(-0.2, 0.2) if bright > 0.5 else bright))

    def paint_dirt(self) -> None:
        """Paints dark specks: a few round ones on the board, longer ones on the board and beside it."""
        rng, size = self.rng, self.board.size
        for _ in range(4):
            self.speck(rng.uniform(3, size - 3), (rng.uniform(0.15, 0.45),) * 2, SPECK * self.paper)
        much = self.look["dirt"] / 1000
        for _ in range(rng.poisson(much * size[0] * size[1])):
            self.speck(rng.uniform(1, size - 1), (rng.uniform(0.3, 1.5), rng.uniform(0.1, 0.4)), rng.uniform(0.35, 0.72) * self.paper)
        for _ in range(rng.poisson(0.5 * much * 50 * size.sum())):                          # the floor is half as dirty; it is painted 25 cm around the board
            place = rng.uniform(-25, size + 25)
            if (place < -2).any() or (place > size + 2).any():
                self.speck(place, (rng.uniform(0.3, 1.5), rng.uniform(0.1, 0.4)), rng.uniform(0.35, 0.72) * self.beside)

    def speck(self, place: np.ndarray, half: tuple, grey: float) -> None:
        """Paints one speck: its middle, half of its length and width (cm), how bright it is. It lies in any direction."""
        middle, axes = self.pixels(place), (np.array(half) * self.scale * FINE).astype(int)
        cv2.ellipse(self.out, middle.tolist(), axes.tolist(), float(self.rng.uniform(0, 180)), 0, 360, int(grey), -1, cv2.LINE_AA, 2)
