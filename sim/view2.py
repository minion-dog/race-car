"""Paints a made-up board as it could lie in a real room: colour of the board, pen, floor, light, shadow, signs. Only for the tests.

    look = choose(7)                    a whole look from a seed (the same seed = the same look)
    look = dict(PLAIN, road="lane")     the plain look with one change; all names: PLAIN, BOARD, PEN, FLOOR, ROAD
    picture = paint(board, look, 10)    the board from above, 10 pixels a cm, with 40 cm of floor around it. Row 0 is the bottom

board is a sim.Board. Who only wants to see one: cv2.imwrite("board.png", picture[::-1])."""

import math

import cv2
import numpy as np

# =====================================================================
# CONSTANTS
# =====================================================================

EDGE = 40                                               # floor around the board (cm)
BOARD = dict(white=(212, 210, 206), pink=(196, 166, 226), green=(172, 220, 184),
             yellow=(138, 212, 230), grey=(166, 164, 162))                                  # blue, green, red
PEN = dict(black=(42, 40, 40), blue=(112, 48, 30), red=(38, 30, 120), white=(228, 230, 230))
FLOOR = ("plain", "tiles", "wood", "carpet")
ROAD = ("", "lane", "board")                            # night colours: only the lane is dark, or the whole board
SIGNS = ("", "#1", "#2", "START", "A3")                 # written beside the road; the eyes must not take them for dashes

# pale 0..1: how much of the board shines through the ink. line: width of the pen (cm). light, shadow: how strong. sheet: made of two sheets
PLAIN = dict(seed=0, board="white", pen="black", pale=0.0, line=0.45, floor="plain", bright=125, light=0.0, shadow=0.0,
             sheet=False, text="", road="", blur=0.7, noise=2.5)

# =====================================================================
# PUBLIC
# =====================================================================


def choose(seed: int) -> dict:
    """Chooses a whole look from a seed. Every fifth board has night colours."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    look = dict(seed=int(seed), board=str(rng.choice(list(BOARD))), pen=str(rng.choice(["black", "blue", "red"])))
    look["pale"] = u(0.2, 0.55) if rng.random() < 0.3 else 0.0
    look["line"] = u(0.4, 1.2)
    look["floor"] = str(rng.choice(FLOOR))
    look["bright"] = u(70, 205)
    look["light"] = u(0, 0.3)
    look["shadow"] = u(0.15, 0.45) if rng.random() < 0.5 else 0.0
    look["sheet"] = rng.random() < 0.5
    look["text"] = str(rng.choice(SIGNS))
    look["road"] = ""
    look["blur"] = u(0.6, 1.3)
    look["noise"] = u(1.5, 5)
    if rng.random() < 0.2:
        look.update(road=str(rng.choice(ROAD[1:])), pen="white", pale=u(0, 0.2))
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in look.items()}


def paint(board, look: dict, scale: float) -> np.ndarray:
    """Paints the board from above. scale: pixels per cm. Returns a colour picture (blue, green, red)."""
    if set(look) != set(PLAIN):
        raise KeyError("no such look: %s" % sorted(set(look) ^ set(PLAIN)))
    if look["road"]:
        look["pen"] = "white"                                       # a dark road always has bright lines
    return Painter(board, look, scale).picture()


def shifted(line: np.ndarray, cm: float) -> np.ndarray:
    """Returns a closed line moved cm to its left."""
    t = np.roll(line, -2, 0) - np.roll(line, 2, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return line + cm * np.stack([-t[:, 1], t[:, 0]], 1)


# =====================================================================
# THE PAINTER
# =====================================================================


class Painter:
    """Paints one board, layer by layer: floor, board, ink, light."""

    def __init__(self, board, look: dict, scale: float):
        self.board, self.look, self.scale = board, look, scale
        self.rng = np.random.default_rng([look["seed"], 1])
        self.wide, self.high = (int((q + 2 * EDGE) * scale) for q in board.size)
        self.grain = self.rng.normal(0, 1, (256, 256)).astype(np.float32)
        self.x = np.arange(self.wide, dtype=np.float32)[None] / scale
        self.y = np.arange(self.high, dtype=np.float32)[:, None] / scale
        (x0, y0), (x1, y1) = self.pixels([[0, 0], board.size])
        self.corners = (int(x0), int(y0)), (int(x1), int(y1))
        self.on_board = np.s_[y0:y1, x0:x1]
        self.lane = self.paint_lane()

    def picture(self) -> np.ndarray:
        """Returns the finished picture."""
        out = self.paint_floor()
        self.paint_board(out)
        self.paint_ink(out)
        return np.clip(out * self.light()[..., None], 0, 255).astype(np.uint8)

    # ---- helpers

    def pixels(self, points) -> np.ndarray:
        """cm on the board -> column, row in the picture"""
        return np.round((np.asarray(points, float) + EDGE) * self.scale).astype(np.int32)

    def spots(self, across: float, along: float, angle: float = 0.0) -> np.ndarray:
        """Returns random spots of about across x along cm, turned by an angle."""
        c, s = math.cos(angle) / self.scale, math.sin(angle) / self.scale
        turn = np.float32([[c / across, s / across, 99], [-s / along, c / along, 99]])
        return cv2.warpAffine(self.grain, turn, (self.wide, self.high), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)

    def paint_lane(self) -> np.ndarray:
        """Returns a mask: 255 on the road and a little past its lines."""
        mask = np.zeros((self.high, self.wide), np.uint8)
        left, right = self.pixels(self.board.left), self.pixels(self.board.right)
        cv2.fillPoly(mask, [left], 255)
        cv2.fillPoly(mask, [right], 0)
        cv2.polylines(mask, [left, right], True, 255, int(2 * (self.look["line"] + 0.8) * self.scale))
        return mask

    # ---- the layers

    def paint_floor(self) -> np.ndarray:
        """Paints the floor of the room, at some angle to the board."""
        u, bright = self.rng.uniform, self.look["bright"]
        angle = u(0, math.pi / 2)
        shade = self.rng.normal(0, 1, 64).astype(np.float32)
        tint = (1.0, 1.0, 1.0)
        a = self.x * math.cos(angle) + self.y * math.sin(angle) + 400
        b = self.y * math.cos(angle) - self.x * math.sin(angle) + 400
        if self.look["floor"] == "tiles":
            size = u(30, 60)
            a, b = a / size, b / size
            p, q = a.astype(np.int32), b.astype(np.int32)
            grey = bright + 3 * self.spots(5, 5) + 5 * shade[(p * 7 + q * 13) & 63]
            joint = np.minimum(a - p.astype(np.float32), b - q.astype(np.float32)) < u(0.2, 0.5) / size
            grey[joint] -= u(25, 55)
        elif self.look["floor"] == "wood":
            size = u(8, 15)
            b = b / size
            q = b.astype(np.int32)
            grey = bright + 9 * self.spots(12, 0.4, angle) + 10 * shade[q & 63]
            grey[b - q.astype(np.float32) < 0.2 / size] -= 40
            tint = (0.68, 0.88, 1.08)
        elif self.look["floor"] == "carpet":
            grey = min(bright, 70) + 11 * self.spots(0.3, 0.3)
            tint = tuple(u(0.85, 1.15, 3))
        else:
            grey = bright + 3 * self.spots(5, 5)
        return cv2.merge([grey * q for q in tint])

    def paint_board(self, out: np.ndarray) -> None:
        """Paints the board, the dark road of a night board and the edge between two sheets."""
        u, board, look = self.rng.uniform, self.board, self.look
        paper = out[self.on_board]
        paper[:] = np.float32(BOARD[look["board"]]) + 1.5 * self.spots(3, 3)[self.on_board][..., None]
        if look["road"]:
            dark = self.lane[self.on_board] > 0 if look["road"] == "lane" else np.ones(paper.shape[:2], bool)
            paper[dark] = u(52, 82) + 5 * self.spots(0.3, 0.3)[self.on_board][dark][:, None]
        if look["sheet"]:                                           # their edge passes 1-4 cm beside the lane
            i = self.rng.integers(board.n)
            sign = self.rng.choice([1, -1])
            at = (board.left if sign > 0 else board.right)[i] + sign * (look["line"] + u(1, 4)) * board.normal[i] + EDGE
            angle = self.rng.choice([0, math.pi / 2]) + u(-0.05, 0.05)
            (x0, y0), (x1, y1) = self.corners
            far = (self.x[:, x0:x1] - at[0]) * math.sin(angle) - (self.y[y0:y1] - at[1]) * math.cos(angle)
            paper[far > 0] *= u(0.88, 0.96)
            paper[np.abs(far) < u(0.06, 0.13)] -= u(25, 60)
            cv2.rectangle(out, *self.corners, tuple(float(q) * 0.75 for q in BOARD[look["board"]]), 3)

    def paint_ink(self, out: np.ndarray) -> None:
        """Draws everything that is drawn with the pen: two lines, the dashes, a sign."""
        board, look = self.board, self.look
        line = look["line"]
        thick = int(line * self.scale)
        ink = np.zeros((self.high, self.wide), np.uint8)
        for edge, beside in ((board.left, line / 2), (board.right, -line / 2)):      # the board has the inner edge of the lines
            cv2.polylines(ink, [self.pixels(shifted(edge, beside))], True, 255, thick, cv2.LINE_AA)
        for x, y, angle, length in board.dash[:, :4]:
            half = 0.5 * max(min(length, 5) - line, 0.1) * np.array([math.cos(angle), math.sin(angle)])
            p, q = self.pixels(np.array([(x, y) - half, (x, y) + half])).tolist()
            cv2.line(ink, p, q, 255, thick, cv2.LINE_AA)
        if look["text"] and look["road"] != "lane":
            self.write_sign(ink)
        (x0, y0), (x1, y1) = self.corners
        part = np.s_[y0 - 50:y1 + 50, x0 - 50:x1 + 50]
        cover = cv2.GaussianBlur(ink, (0, 0), 0.8)[part].astype(np.float32) / 255 * (1 - look["pale"])
        cover = (cover * np.clip(0.96 + (0.02 + 0.1 * look["pale"]) * self.spots(0.5, 0.5)[part], 0, 1))[..., None]
        out[part] = out[part] * (1 - cover) + np.float32(PEN[look["pen"]]) * cover

    def write_sign(self, ink: np.ndarray) -> None:
        """Writes the sign beside the road, as big as there is room for, never on the lane."""
        free = np.zeros((self.high, self.wide), np.uint8)
        free[self.on_board] = 255
        free[self.lane > 0] = 0
        for h in (self.rng.uniform(7, 11), 6, 4):                   # height of the letters (cm)
            sign = np.zeros((int(3 * h * self.scale), int(8 * h * self.scale)), np.uint8)
            at, thick = (int(h * self.scale), int(2 * h * self.scale)), int(min(self.look["line"], h / 8) * self.scale)
            cv2.putText(sign, self.look["text"], at, 0, h * self.scale / 21, 255, thick, cv2.LINE_AA)
            sign = np.rot90(sign[np.ix_(sign.any(1), sign.any(0))][::-1], self.rng.integers(4))
            room = np.argwhere(cv2.erode(free, np.ones(sign.shape, np.uint8), borderValue=0)[::5, ::5] > 0) * 5
            if len(room):
                y, x = room[self.rng.integers(len(room))] - np.array(sign.shape) // 2
                ink[y:y + sign.shape[0], x:x + sign.shape[1]] |= sign
                return

    def light(self) -> np.ndarray:
        """Returns the brightness of every pixel: brighter to one side, a lamp, a shadow with a soft or sharp edge."""
        u, look, size = self.rng.uniform, self.look, self.board.size
        angle = u(0, 2 * math.pi)
        far = np.hypot(*size) / 2
        x, y = self.x[:, ::4] - EDGE - size[0] / 2, self.y[::4] - EDGE - size[1] / 2
        lamp = u(-0.4, 0.4, 2) * size
        spot = 0.6 * np.exp(-((x - lamp[0]) ** 2 + (y - lamp[1]) ** 2) / 1200)
        out = 1 + look["light"] * ((x * math.cos(angle) + y * math.sin(angle)) / far + spot)
        if look["shadow"]:
            angle = u(0, 2 * math.pi)
            inside = (x * math.cos(angle) + y * math.sin(angle) - u(-0.4, 0.4) * far) / u(0.2, 3)
            out = out * (1 - look["shadow"] / (1 + np.exp(np.clip(inside, -30, 30))))
        return cv2.resize(out.astype(np.float32), (self.wide, self.high))
