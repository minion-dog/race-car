"""The toy car as the camera of another car sees it: a yellow SUV of 7 cm with the black camera box on its roof, drawn face by face into a camera picture. After photos of the real one.

    painter = Painter("yellow")                     how it looks
    shape = painter.shapes(moments, lens, mount)    where its points are in the picture
    colour, cover = painter.sprite(shape, ...)      that piece of the picture
    corners(x, y, heading)                          where it stands on the board: for two cars that touch

Coordinates of a car: x forward, y to the left, cm. Ours begin at the rear axle, those of the drawn one at its middle."""
import math

import cv2
import numpy as np

LONG, WIDE = 7.0, 3.3                                             # a car from above (cm)
AHEAD, MIDDLE = 3.0, 1.9                                          # from the rear axle to the lens, to the middle of the car (as in sim.py)


def corners(x, y, th, more=0.0, size=(LONG, WIDE)):
    """The four corners of a car (complex), its middle at x, y"""
    a = 0.5 * size[0] + more, 0.5 * size[1] + more
    return complex(x, y) + np.array([a[0] + 1j * a[1], -a[0] + 1j * a[1], -a[0] - 1j * a[1], a[0] - 1j * a[1]]) * complex(math.cos(th), math.sin(th))


def project(X, Y, Z, lens, mount=(0.0, 0.0, 0.0)):
    """Coordinates of our car (cm ahead of the rear axle, left, above the floor) -> column, row of the picture. The way back of sim.floor(). mount = the lens sits so far ahead and left and looks so far to the left"""
    f, w, cx, cy, p, roll, h = lens[:7]
    a, b = X - AHEAD - mount[0], Y - mount[1]
    c, s = math.cos(mount[2]), math.sin(mount[2])
    x, y, down = c * a + s * b, -s * a + c * b, h - Z
    z, dn = x * math.cos(p) - down * math.sin(p), down * math.cos(p) + x * math.sin(p)
    q = np.maximum(np.hypot(y, dn), 1e-9)
    r = f / w * np.tan(w * np.minimum(np.arctan2(q, z), 2.2)) / q       # what is behind the lens lies far outside the picture
    du, dv = -y * r, dn * r
    c, s = math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


# how much of the light every colour gives back (blue, green, red)
PAINT = dict(yellow=(0.07, 0.50, 0.80), black=(0.045, 0.045, 0.045), red=(0.07, 0.055, 0.52), white=(0.80, 0.80, 0.80), blue=(0.42, 0.16, 0.05), pink=(0.77, 0.66, 1.06), brown=(0.16, 0.30, 0.45), grey=(0.30, 0.30, 0.30), paper=(0.85, 0.85, 0.85))
GLASS, PLASTIC, TYRE, RIM, LAMP = (0.045, 0.04, 0.035), (0.065, 0.06, 0.058), (0.035, 0.035, 0.035), (0.50, 0.50, 0.50), (0.05, 0.05, 0.30)
PAPER = 0.85                                                      # and the white board
OUTLINE = np.array([(-1.0, 0.72), (-0.84, 1.0), (0.78, 1.0), (1.0, 0.66), (1.0, -0.66), (0.78, -1.0), (-0.84, -1.0), (-1.0, -0.72)])      # a car from above: along, across


def ring(x0, x1, half, z, slope=0.0):
    """The outline of a car from above at height z, from x0 to x1; slope = the front is so much lower"""
    x = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * OUTLINE[:, 0]
    return np.stack([x, half * OUTLINE[:, 1], z - slope * np.clip((x - 1.2) / 2.2, 0, 1)], 1)


def skin(a, b):
    """The faces between two rings"""
    return [np.array([a[i], a[j], b[j], b[i]]) for i, j in ((i, (i + 1) % len(a)) for i in range(len(a)))]


def inset(q, sides, low, high):
    """A window in a face: smaller by these shares"""
    a, b, c, d = q
    at = lambda u, v: (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
    return np.array([at(sides, low), at(1 - sides, low), at(1 - sides, high), at(sides, high)])


def toy(kind="suv"):
    """The car as faces: [(layer = in this order they are drawn, points, colour name or numbers, shine, middle of the part it belongs to)]. Origin = its middle on the floor. After the pictures of the real one: 7 cm long, black box with the lens on the roof, antenna"""
    F, roof = [], 2.45 if kind == "suv" else 2.05
    hull, cabin, case, eye = (0, 0, 0.9), (-1.0, 0, 1.9), (-1.1, 0, roof + 0.55), (0.76, 0, roof + 0.62)
    base, low, belt, top = ring(-3.45, 3.4, 1.50, 0.42), ring(-3.5, 3.5, 1.62, 0.80), ring(-3.42, 3.35, 1.52, 1.45, 0.30), ring(-2.75, 0.35, 1.18, roof)
    foot = ring(-3.3, 1.55, 1.46, 1.45)
    F += [(1, base, TYRE, 0, hull)]
    for a, b in ((base, low), (low, belt)):
        F += [(2, q, "body", 1, hull) for q in skin(a, b)]
    F += [(2, belt, "body", 1, hull)]
    F += [(3, inset(q, 0.06, 0.45, 0.95), LAMP, 0, hull) for q in (skin(low, belt)[0], skin(low, belt)[6])]      # tail lights around the corners at the back
    F += [(3, inset(skin(base, low)[7], 0.15, 0.0, 0.45), TYRE, 0, hull), (3, inset(skin(base, low)[3], 0.1, 0.1, 0.6), TYRE, 0, hull)]
    side = skin(foot, top)
    F += [(4, q, "body", 1, cabin) for q in side] + [(4, top, "body", 1, cabin)]
    F += [(5, inset(q, 0.10 if i in (3, 7) else 0.04, 0.12, 0.86), GLASS, 1, cabin) for i, q in enumerate(side)]
    a, b = ring(-2.65, 0.45, 0.98, roof + 0.02), ring(-2.6, 0.40, 0.92, roof + 1.10)
    F += [(7, q, PLASTIC, 0, case) for q in skin(a, b)] + [(7, b, PLASTIC, 0, case)]
    g = np.arange(8) * math.pi / 4 + math.pi / 8
    c0, c1 = (np.stack([np.full(8, x), 0.52 * np.cos(g), roof + 0.62 + 0.52 * np.sin(g)], 1) for x in (0.42, 1.1))
    F += [(8, np.array([c0[i], c0[(i + 1) % 8], c1[(i + 1) % 8], c1[i]]), PLASTIC, 0, eye) for i in range(8)] + [(8, c1, GLASS, 1, eye)]
    for x in (-MIDDLE, 2.35):
        for y in (1, -1):
            g, hub = np.arange(12) * math.pi / 6, (x, 1.33 * y, 0.55)
            disc = lambda r, w: np.stack([x + r * np.cos(g), np.full(12, y * w), 0.55 + r * np.sin(g)], 1)
            i, o = disc(0.55, 1.02), disc(0.55, 1.64)
            F += [(1, np.array([i[j], i[(j + 1) % 12], o[(j + 1) % 12], o[j]]), TYRE, 0, hub) for j in range(12)] + [(1, i, TYRE, 0, hub)]
            F += [(3, o, TYRE, 0, hub), (3.5, disc(0.36, 1.65), RIM, 0, hub)]
    wire = np.array([(-2.2, 0.25, roof + 1.05), (-2.35, 0.25, roof + 2.0), (-2.6, 0.2, roof + 2.8), (-3.0, 0.1, roof + 3.5)])
    return F, wire


def cuboid(long, wide, high):
    """A plain box as faces, as toy()"""
    a = np.array([(-long / 2, wide / 2, 0.0), (long / 2, wide / 2, 0.0), (long / 2, -wide / 2, 0.0), (-long / 2, -wide / 2, 0.0)])
    b, mid = a + (0, 0, high), (0, 0, high / 2)
    wire = np.array([(0.0, 0.0, 0.5 * high), (0.0, 0.0, 0.6 * high)])      # it has no antenna: this is inside the box
    return [(2, q, "body", 0, mid) for q in skin(a, b)] + [(2, b, "body", 0, mid)], wire


def finer(p, most=1.2):
    """The outline of a face with more points: a wide lens bends straight lines"""
    out = []
    for a, b in zip(p, np.roll(p, -1, 0)):
        n = max(int(math.ceil(np.linalg.norm(b - a) / most)), 1)
        out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out)


class Painter:
    """Draws the toy car into a camera picture. light = how bright the white board is in the picture (0..255); lamp = direction of the light along the floor (world, rad)"""
    def __init__(self, look="yellow", kind="suv", light=150.0, lamp=0.7, veil=10.0, rng=None, size=None):
        F, wire = cuboid(*size) if size else toy(kind)
        body = np.array(PAINT[look] if isinstance(look, str) else look, float)
        pts, self.faces, at, N, M, C, S, L = [], [], 0, [], [], [], [], []

        def more(p):
            nonlocal at
            pts.append(p)
            at += len(p)
            return at - len(p), len(p)

        for layer, p, c, shine, inside in F:
            n, mid = np.cross(p[1] - p[0], p[2] - p[0]), p.mean(0)
            n = n / max(np.linalg.norm(n), 1e-9)
            N.append(n if np.dot(n, mid - inside) > 0 else -n)       # every face looks away from the inside of its part
            M.append(mid), C.append(body if isinstance(c, str) else c), S.append(shine), L.append(layer)
            self.faces.append(more(finer(p)))
        l, w = (0.5 * size[0], 0.5 * size[1]) if size else (3.5, 1.62)
        self.floor = [more(ring(-l - e, l + e, w + e, 0.0)) for e in (0.75, 0.55, 0.38, 0.22, 0.08, -0.12)]
        self.wire = more(wire)
        self.A = np.vstack(pts)                                      # all points of the car, of the shadow, of the antenna (its own coordinates, cm)
        self.N, self.M, self.C, self.S, self.L = np.array(N), np.array(M), np.array(C, float), np.array(S, float), np.array(L, float)
        self.dark = (0.10, 0.22, 0.36, 0.50, 0.62, 0.72)
        self.light, self.lamp, self.veil = light, lamp, veil

    def shapes(self, moments, lens, mount, up=0.0):
        """The car at several moments while the shutter is open. moments = [(us, them), ...]: us = x, y, th of our rear axle, them = x, y, th of its middle (both in the world).
        -> dict: at = all points in the picture (moment, point, 2), faces = [(from, to, colour)] the visible ones, far ones first; order and light are those of the middle moment"""
        us, them = moments[len(moments) // 2]
        z, a = complex(them[0] - us[0], them[1] - us[1]) * complex(math.cos(us[2]), -math.sin(us[2])), them[2] - us[2]
        eye = (complex(AHEAD + mount[0], mount[1]) - z) * complex(math.cos(a), -math.sin(a))      # our lens, seen from the other car
        eye = np.array([eye.real, eye.imag, lens[6] - up])
        to = eye - self.M
        seen = np.nonzero((to * self.N).sum(1) > 0)[0]
        g = self.lamp - them[2]
        shade = 0.44 + 0.50 * np.maximum(self.N[:, 2], 0) + 0.20 * np.maximum(self.N[:, 0] * math.cos(g) + self.N[:, 1] * math.sin(g), 0) - 0.18 * np.maximum(-self.N[:, 2], 0)
        colours = self.C / PAPER * self.light * shade[:, None] + self.veil * (1.0 + self.S[:, None])
        layer = np.where((self.L == 7) & (eye[0] <= 0.45), 8.5, self.L)      # seen from behind its box hides the lens barrel, seen from the front the barrel is nearer
        order = seen[np.lexsort((-(to[seen] ** 2).sum(1), layer[seen]))]
        way = []
        for us, them in moments:
            z, a = complex(them[0] - us[0], them[1] - us[1]) * complex(math.cos(us[2]), -math.sin(us[2])), them[2] - us[2]
            way.append((z.real, z.imag, math.cos(a), math.sin(a)))
        x, y, c, s = (np.array(q)[:, None] for q in zip(*way))
        A = self.A
        at = np.stack(project(x + c * A[:, 0] - s * A[:, 1], y + s * A[:, 0] + c * A[:, 1], np.broadcast_to(A[:, 2] + up, (len(moments), len(A))), lens, mount), 2)
        far = max(math.hypot(z.real - AHEAD, z.imag), 1.0)
        return dict(at=at, faces=[(self.faces[i][0], self.faces[i][0] + self.faces[i][1], np.minimum(colours[i], 255).tolist()) for i in order], thick=0.13 * lens[0] / far)

    def box(self, shape):
        """x0, y0, x1, y1 of the car and the dark part of its shadow in the picture (without the antenna), or None: not in the picture"""
        if not shape["faces"]:
            return None
        at = shape["at"][len(shape["at"]) // 2]
        i, n = self.floor[3]
        x0, y0 = np.minimum(np.min([at[a:b].min(0) for a, b, _ in shape["faces"]], 0), at[i:i + n].min(0))
        x1, y1 = np.maximum(np.max([at[a:b].max(0) for a, b, _ in shape["faces"]], 0), at[i:i + n].max(0))
        if x1 <= 0 or x0 >= 639 or y1 <= 0 or y0 >= 359:
            return None
        return [float(max(x0, 0)), float(max(y0, 0)), float(min(x1, 639)), float(min(y1, 359))]

    def around(self, shape):
        """x0, y0, x1, y1 of everything that is drawn, with the antenna and the shadow"""
        at = shape["at"].reshape(-1, 2)
        return (*at.min(0), *at.max(0))

    def sprite(self, shape, x0, y0, x1, y1, fine=3):
        """The car alone in the piece x0..x1, y0..y1 of the picture: colour times cover (float 0..255), cover (0..1)"""
        h, w = (y1 - y0) * fine, (x1 - x0) * fine
        P = np.round(((np.clip(shape["at"], -4000, 4000) - (x0, y0) + 0.5) * fine - 0.5) * 16).astype(np.int32)
        dark = [float(min(PLASTIC[i] / PAPER * self.light * 0.6 + self.veil, 255)) for i in range(3)] + [255.0]
        i, n = self.wire
        thick, whole = max(int(round(shape["thick"] * fine)), 1), None
        for p in P:
            A = np.zeros((h, w, 4), np.uint8)
            for (k, m), a in zip(self.floor, self.dark):
                cv2.fillConvexPoly(A, p[k:k + m], (0, 0, 0, int(255 * a)), cv2.LINE_8, 4)
            cv2.polylines(A, [p[i:i + n].reshape(-1, 1, 2)], False, dark, thick, cv2.LINE_8, 4)
            for a, b, colour in shape["faces"]:
                cv2.fillPoly(A, [p[a:b]], (*colour, 255.0), cv2.LINE_8, 4)
            A = cv2.resize(A, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            whole = A.astype(np.float32) if whole is None else cv2.add(whole, A, dtype=cv2.CV_32F)
        whole *= 1.0 / len(P)
        return whole[:, :, :3], whole[:, :, 3] / 255.0
