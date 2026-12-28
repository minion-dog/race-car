"""The yellow car as a small model of flat faces, and the camera that looks at it.

All lengths are cm. In the car's own system x points to the front (0 = rear axle), y to its left, z up (0 = ground).
The left half is built and mirrored. The sizes come from the film of the real car: 7 cm long, 3.3 cm wide, camera box on the roof."""
import math

import cv2
import numpy as np

import ui

PAINT, GLASS, BLACK, SILVER, BOX, LAMP, HEAD = (30, 188, 252), (24, 15, 18), (20, 17, 18), (214, 208, 206), (62, 55, 56), (38, 24, 120), (150, 138, 132)      # BGR
WHEELS = [(0.0, 1.36), (0.0, -1.36), (4.46, 1.36), (4.46, -1.36)]                       # where the wheels are: two behind, two in front (these turn)
RADIUS, BELT = 0.60, ([-1.1, -0.8, 0.5, 3.6, 4.9, 5.6, 5.95], [1.50, 1.56, 1.60, 1.60, 1.44, 1.27, 1.12])      # of a wheel; height of the lower edge of the windows along the car
BODY, CABIN, LENS, CASE = range(4)                                                        # parts, in the order in which they are drawn
TAIL, WINDOW = 1, 2                                                                      # faces that get a light of their own


class Eye:
    """A camera over the board: place, direction (rad), how far it looks down (rad), focal length and middle of the picture (pixels)"""

    def __init__(self, x, y, z, yaw, down, f, cx=640.0, cy=360.0):
        c, s, a, b = math.cos(yaw), math.sin(yaw), math.cos(down), math.sin(down)
        self.at, self.turn = np.array([x, y, z], float), np.array([[s, -c, 0], [-c * b, -s * b, -a], [c * a, s * a, -b]])      # to the right, down, ahead
        self.yaw, self.f, self.cx, self.cy = yaw, f, cx, cy

    def see(self, P):
        """Points (n, 3), or (n, 2) on the ground -> places in the picture (n, 2) and how far ahead they are (n)"""
        x, y, z = P[:, 0] - self.at[0], P[:, 1] - self.at[1], (P[:, 2] if P.shape[1] > 2 else 0.0) - self.at[2]
        (a, b, _), (c, d, e), (f, g, h) = self.turn
        ahead = f * x + g * y + h * z
        k, out = self.f / np.maximum(ahead, 0.5), np.empty((len(P), 2))
        out[:, 0], out[:, 1] = (a * x + b * y) * k + self.cx, (c * x + d * y + e * z) * k + self.cy
        return out, ahead


def outline(rear, front, wide, r_rear, r_front, side, bow=0.0):
    """The left half of a rounded rectangle seen from above, from the middle of the rear to the middle of the front"""
    a = np.radians([22.5, 45, 67.5])
    p = [(rear + bow * (y / wide) ** 2, y) for y in np.array([0, 0.33, 0.66, 1]) * (wide - r_rear)]
    p += [(rear + bow + r_rear * (1 - math.cos(t)) * 0.8, wide - r_rear * (1 - math.sin(t))) for t in a]
    p += [(rear + bow + r_rear + (front - bow - r_front - rear - r_rear) * q, wide) for q in side]
    p += [(front - bow - r_front * (1 - math.sin(t)), wide - r_front * (1 - math.cos(t))) for t in a]
    return np.array(p + [(front - bow * (y / wide) ** 2, y) for y in np.array([1, 0.66, 0.33, 0]) * (wide - r_front)])


class Car:
    """Car().draw(img, eye, x, y, th, ...) draws the car into the picture"""

    def __init__(self):
        self.faces, self.colors, self.shine, self.part, self.lamp, self.over = [], [], [], [], [], []
        self.body()
        self.cabin()
        self.case()
        Q = np.array(self.faces)
        part, color, shine, lamp = np.array(self.part), np.array(self.colors, float), np.array(self.shine), np.array(self.lamp)
        Q, part, color, shine, lamp, self.closer = np.concatenate([Q, Q[:, ::-1] * (1, -1, 1)]), np.tile(part, 2), np.tile(color, (2, 1)), np.tile(shine, 2), np.tile(lamp, 2), np.tile(self.over, 2)
        n = np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])
        middle = np.array([(2.4, 0, 0.8), (1.4, 0, 1.6), (3.6, 0, 3.5), (1.6, 0, 3.3)])[part]
        inside = np.sum(n * (Q.mean(1) - middle), 1) < 0                                 # every face is seen from outside only
        Q[inside], n[inside] = Q[inside][:, ::-1], -n[inside]
        self.middle = Q.mean(1)
        self.Q, self.n, self.P, self.color, self.shiny, self.lamps = Q, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9), part, color, shine, lamp
        self.slits, self.letters = self.lid()

    # ---- building
    def add(self, part, four, color, shine=0.0, lamp=0, over=0):
        """One face. lamp: TAIL, WINDOW or 0. over: so much closer (cm) it counts when the faces are sorted: for details that lie on another face"""
        self.faces.append(np.array(four, float)), self.colors.append(color), self.shine.append(shine), self.part.append(part), self.lamp.append(lamp), self.over.append(over)

    def skin(self, part, low, high, paint, shine):
        """The faces between two outlines; paint(k) gives the colour (and the kind of lamp) of the k-th"""
        for k in range(len(low) - 1):
            color, lamp = paint(k)
            self.add(part, (low[k], low[k + 1], high[k + 1], high[k]), color, shine if color == PAINT else 0.25, lamp)

    def lid_faces(self, part, edge, paint, shine, crown, hidden):
        """Closes an outline on top, a little higher in the middle. Nothing is needed between the two x of hidden: something stands there"""
        inner = [np.array([(x, y * q, z + crown * (1 - q * q)) for x, y, z in edge]) for q in (1, 0.8, 0.45, 0)]
        for i in range(3):
            for k in range(len(edge) - 1):
                if i == 0 or not hidden[0] < min(edge[k][0], edge[k + 1][0]) <= max(edge[k][0], edge[k + 1][0]) < hidden[1]:
                    self.add(part, (inner[i][k], inner[i][k + 1], inner[i + 1][k + 1], inner[i + 1][k]), paint(k, edge), shine)

    def body(self):
        """The lower half: bumpers, doors, bonnet, lamps, wheel arches"""
        side = (0, 0.10, 0.45, 0.80, 1)
        levels = [(0.28, -0.92, 5.70, 1.46), (0.42, -1.08, 5.90, 1.57), (0.50, -1.10, 5.94, 1.60), (0.74, -1.10, 5.95, 1.62), (0.80, -1.02, 5.93, 1.61), (0.98, -1.00, 5.86, 1.62), (1.34, -0.95, 5.66, 1.60), (1.50, -0.90, 5.48, 1.55), (1.58, -0.84, 5.36, 1.46)]
        rings = []
        for z, rear, front, wide in levels:
            p = outline(rear, front, wide, 0.5, 1.0, side, 0.10)
            rings.append(np.column_stack([p, 0.28 + (np.interp(p[:, 0], *BELT) - 0.28) * (z - 0.28) / 1.30]))
        n = len(rings[0])

        def paint(level):
            def color(k):
                if level == 5 and 2 <= k <= 6:
                    return LAMP, TAIL                                                    # round the corner
                if level == 5 + (k < n - 7) and n - 8 <= k <= n - 6:
                    return HEAD, 0                                                       # headlamp
                if level in (2, 3, 4) and k >= n - 6 and k != n - 4:
                    return BLACK, 0                                                      # grille
                if level == 3 and k <= 5:
                    return (14, 118, 188), 0                                             # joint over the bumpers
                return (PAINT if level else (12, 90, 140)), 0
            return color
        for i in range(len(rings) - 1):
            self.skin(BODY, rings[i], rings[i + 1], paint(i), 0.8)
        self.lid_faces(BODY, rings[-1], lambda k, a: PAINT, 0.9, 0.10, (-1, 3.4))
        y = 1.625
        self.add(BODY, ((3.72, y, 0.66), (0.78, y, 0.66), (0.78, y, 0.73), (3.72, y, 0.73)), BLACK, over=3)      # the black stripe on the doors
        for x in (3.25, 1.92, 0.72):
            self.add(BODY, ((x, y, 0.45), (x + 0.045, y, 0.45), (x + 0.045, y - 0.03, 1.48), (x, y - 0.03, 1.48)), (14, 118, 188), over=3)      # joints of the doors
        for x in (2.15, 0.95):
            self.add(BODY, ((x, y + 0.01, 1.24), (x + 0.32, y + 0.01, 1.24), (x + 0.32, y + 0.01, 1.31), (x, y + 0.01, 1.31)), (120, 225, 255), 0.5, over=3)      # handles
        self.add(BODY, ((-1.09, 0, 0.86), (-1.04, 0.60, 0.86), (-1.02, 0.60, 1.08), (-1.07, 0, 1.08)), (16, 128, 200), 0.2, over=3)      # where the number plate goes

    def cabin(self):
        """Windows, pillars, roof, mirrors"""
        side = (0, 0.05, 0.25, 0.31, 0.58, 0.63, 1)
        rings = []
        for z, rear, front, wide, r1, r2 in ((1.54, -0.84, 3.92, 1.50, 0.35, 0.80), (1.66, -0.78, 3.74, 1.44, 0.32, 0.75), (2.32, -0.46, 2.86, 1.16, 0.26, 0.45), (2.44, -0.50, 2.70, 1.07, 0.25, 0.40)):
            p = outline(rear, front, wide, r1, r2, side, 0.06)
            rings.append(np.column_stack([p, np.full(len(p), z)]))
        m = len(rings[0])
        windows = {0, 1, 2, 8, 10, 12, m - 5, m - 4, m - 3, m - 2, m - 6}
        self.skin(CABIN, rings[0], rings[1], lambda k: (PAINT, 0), 0.8)
        steps = [rings[1] + (rings[2] - rings[1]) * q for q in (0, 0.33, 0.66, 1)]          # three rows, so that the glass is lighter on top
        for i in range(3):
            self.skin(CABIN, steps[i], steps[i + 1], lambda k: ((tuple(c + 10 * i for c in GLASS), WINDOW) if k in windows else (PAINT, 0)), 0.8)
        self.skin(CABIN, rings[2], rings[3], lambda k: (PAINT, 0), 0.8)
        self.lid_faces(CABIN, rings[3], lambda k, a: (10, 96, 150) if a[k][0] > 0.0 else PAINT, 0.5, 0.08, (0.2, 2.9))
        self.add(CABIN, ((3.10, 1.50, 1.70), (3.10, 1.80, 1.74), (3.10, 1.80, 1.92), (3.10, 1.50, 1.92)), PAINT, 0.6)      # mirror, from behind
        self.add(CABIN, ((3.10, 1.80, 1.74), (3.30, 1.76, 1.74), (3.30, 1.76, 1.92), (3.10, 1.80, 1.92)), PAINT, 0.6)      # and from the side

    def case(self):
        """The black camera box with its lens"""
        rings = []
        for z, rear, front, wide in ((2.52, 0.0, 3.24, 1.12), (2.66, -0.08, 3.32, 1.22), (3.90, -0.08, 3.32, 1.22), (4.08, 0.08, 3.18, 1.08)):
            p = outline(rear, front, wide, 0.16, 0.16, (0, 0.5, 1))
            rings.append(np.column_stack([p, np.full(len(p), z)]))
        for i in range(3):
            self.skin(CASE, rings[i], rings[i + 1], lambda k: (tuple(c + 34 * (i == 2) for c in BOX), 0), 0.3)
        for a, b in zip(rings[3][:-1], rings[3][1:]):
            self.add(CASE, (a, b, b * (1, 0, 1), a * (1, 0, 1)), BOX, 0.2)
        self.add(CASE, ((-0.09, 0, 3.02), (-0.09, 0.62, 3.02), (-0.09, 0.62, 3.24), (-0.09, 0, 3.24)), (16, 14, 14), over=3)
        self.add(CASE, ((-0.095, 0, 3.24), (-0.095, 0.66, 3.24), (-0.095, 0.66, 3.30), (-0.095, 0, 3.30)), (96, 88, 90), over=3)
        a = np.linspace(-math.pi / 2, math.pi / 2, 9)
        circle = lambda x, r: np.column_stack([np.full(9, x), r * np.cos(a), 3.46 + r * np.sin(a)])
        for x0, r0, x1, r1, color in ((3.30, 0.66, 3.95, 0.66, BOX), (3.95, 0.66, 4.05, 0.60, (104, 96, 98)), (4.05, 0.60, 4.02, 0.50, (30, 26, 28)), (4.02, 0.50, 4.03, 0.30, (24, 14, 18)), (4.03, 0.30, 4.04, 0.0, (110, 50, 60))):
            p, q = circle(x0, r0), circle(x1, r1)
            for k in range(8):
                self.add(LENS, (p[k], p[k + 1], q[k + 1], q[k]), color, 0.4)

    def lid(self):
        """What is on top of the camera box: the slits, and the outlines of the golden letters, as lists of shapes on it (cm)"""
        slits = [np.array([(1.78 - 0.3 * i + a, y, 4.085) for a, y in ((-0.05, 0.62), (0.05, 0.62), (0.05, -0.62), (-0.05, -0.62))]) for i in range(5)]
        t = np.zeros((1240, 864, 3), np.uint8)                                          # 400 pixels a cm, the front is on top
        ui.text(t, "FPV", 400, 328, 264, ui.WHITE, 900, "center", ui.ITALIC)
        ui.text(t, "CAR", 512, 440, 124, ui.WHITE, 800, "center", ui.ITALIC)
        edges, _ = cv2.findContours((t[:, :, 0] > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        edges = [cv2.approxPolyDP(e, 4, True)[:, 0] for e in edges]
        return slits, [np.column_stack([3.18 - e[:, 1] / 400, 1.08 - e[:, 0] / 400, np.full(len(e), 4.085)]) for e in edges if len(e) > 2]

    # ---- drawing
    def wheel(self, number, steer, r, a, side):
        """Points of a wheel: r and a = distance and angle around its axle, side = how far out (cm). The front wheels turn with the steering"""
        x, y = WHEELS[number]
        turn, side = -steer * 0.50 if number > 1 else 0.0, side * math.copysign(1, y)
        c, s, u = math.cos(turn), math.sin(turn), r * np.cos(a)
        return np.column_stack([x + c * u - s * side, y + s * u + c * side, RADIUS + r * np.sin(a)])

    def rims(self, number, steer, roll):
        """The round faces of a wheel seen from outside: points of all of them, and (first, last + 1, colour) of each"""
        a, m = np.linspace(0, 2 * math.pi, 17)[:-1], (-roll + 2 * math.pi * np.arange(5) / 5)[:, None]
        r = np.concatenate([np.full(16, RADIUS), np.full(16, 0.45), np.full(16, 0.38), np.tile([0.05, 0.40, 0.40, 0.05], 5), np.full(8, 0.11)])
        a = np.concatenate([a, a, a, (m + (-0.9, -0.24, 0.24, 0.9)).ravel(), a[::2]])
        shapes = [(0, 16, BLACK), (16, 32, (150, 144, 142)), (32, 48, (44, 38, 40))] + [(48 + 4 * k, 52 + 4 * k, SILVER) for k in range(5)] + [(68, 76, (240, 236, 235))]
        return self.wheel(number, steer, r, a, 0.28), shapes

    def draw(self, img, eye, x, y, th, steer=0.0, roll=0.0, red=0.0, big=1.0):
        """big = how much larger than in reality; red = how bright the tail lamps are (0 to 1). Gives the places of the tail lamps in the picture (none when they are not seen)"""
        c, s = math.cos(th) * big, math.sin(th) * big
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, big]])

        def world(P):
            P, out = P.reshape(-1, 3), np.empty((P.size // 3, 3))
            out[:, 0], out[:, 1], out[:, 2] = c * P[:, 0] - s * P[:, 1] + x, s * P[:, 0] + c * P[:, 1] + y, big * P[:, 2]
            return out
        here = (turn / big) @ (eye.at - (x, y, 0))                                      # the camera in the car's system
        seen = np.flatnonzero(np.sum(self.n * (here - self.middle), 1) > 0)              # only the faces that look at the camera
        p, far = eye.see(world(self.Q[seen]))
        wire, far2 = eye.see(world(np.array([(0.55, -0.36, 4.05), (0.58, -0.36, 4.7), (0.70, -0.35, 5.3), (0.98, -0.33, 5.85), (1.40, -0.30, 6.3), (1.85, -0.27, 6.6)])))
        if not len(seen) or min(far.min(), far2.min()) < 1.0:                           # the camera is inside the car, or too close to it
            return []
        a, side = np.tile(np.arange(12) * math.pi / 6, 2), np.repeat([0.27, -0.27], 12)
        treads = eye.see(world(np.concatenate([self.wheel(i, steer, RADIUS, a, side) for i in range(4)])))[0]
        u, v = np.concatenate([p, wire, treads]).T
        lo, hi = np.array([int(u.min()) - 4, int(v.min()) - 4]), np.array([int(u.max()) + 4, int(v.max()) + 4])
        if (hi - lo).max() > 1500 or hi[0] <= 0 or hi[1] <= 0 or lo[0] >= img.shape[1] or lo[1] >= img.shape[0]:
            return []
        k = 2 if (hi - lo).max() > 150 else 4                                          # drawn larger, then made small: smooth edges without gaps
        part = np.zeros((k * (hi[1] - lo[1]), k * (hi[0] - lo[0]), 4), np.uint8)
        fit = lambda q: np.round((q - lo) * k).astype(np.int32)
        # wheels: first the treads (the body covers most of them)
        for one in fit(treads).reshape(4, -1, 2):                                       # one shape for every wheel is enough: they are black
            cv2.fillConvexPoly(part, cv2.convexHull(one), (26, 22, 24, 255))
        # body, cabin, box, each part from far to near
        rank = self.P[seen] + 1.5 * (self.P[seen] == LENS) * (here[0] > 3.3)            # from the front the lens is before the box
        order = np.lexsort((self.closer[seen] - far.reshape(-1, 4).mean(1), rank))
        q, colors, cut = fit(p.reshape(-1, 4, 2)[order]), self.light(eye, turn / big, seen[order], red), int(np.sum(rank < CABIN))
        for one, color in zip(q[:cut], colors[:cut]):
            cv2.fillConvexPoly(part, one, color)
        for i, (X, Y) in enumerate(WHEELS):
            if here[1] * Y > 0 and abs(here[1]) > 1.7:                                  # this side is seen
                a = np.linspace(-0.12, math.pi + 0.12, 13)
                arch = np.column_stack([X + 0.73 * np.cos(a), np.full(13, math.copysign(1.63, Y)), RADIUS + 0.73 * np.sin(a)])
                cv2.fillConvexPoly(part, fit(eye.see(world(arch))[0]), (12, 10, 11, 255))
                places, shapes = self.rims(i, steer, roll)
                places = fit(eye.see(world(places))[0])
                for first, last, color in shapes:
                    cv2.fillConvexPoly(part, places[first:last], color + (255,))
        for one, color in zip(q[cut:], colors[cut:]):
            cv2.fillConvexPoly(part, one, color)
        self.stick_on(part, fit, eye, world)
        w = max(int(round(0.12 * big * k * eye.f / far2.mean())), 1)
        cv2.polylines(part, [fit(wire)], False, (24, 20, 22, 255), w, cv2.LINE_AA)
        if w > 4:
            cv2.polylines(part, [fit(wire) - (w // 5, 0)], False, (84, 74, 80, 255), max(w // 5, 1), cv2.LINE_AA)
        paste(img, cv2.resize(part, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA), lo)
        lamps, _ = eye.see(world(np.array([(-1.0, 1.28, 1.16), (-1.0, -1.28, 1.16)])))
        return lamps if here[0] < -1.0 else []

    def light(self, eye, turn, seen, red):
        """The colours of the faces: evening light from the sky, a warm lamp behind the camera, pink light from the horizon ahead"""
        a = eye.yaw
        rays = [np.array([math.cos(b) * math.cos(h), math.sin(b) * math.cos(h), math.sin(h)]) for b, h in ((a + 2.55, 0.85), (a - 0.5, 0.35), (a + 2.9, 0.5))]
        key, rim, half = (turn @ r for r in rays)                                        # in the car's system
        n = self.n[seen]
        bright = np.minimum(0.42 + 0.16 * n[:, 2] + 0.62 * np.maximum(n @ key, 0), 1.03)
        out = self.color[seen] * bright[:, None] * (1.0, 0.98, 1.0)
        out += np.maximum(n @ rim, 0)[:, None] * (0.25 + self.shiny[seen])[:, None] * (70, 26, 62)
        out += (np.maximum(n @ half, 0) ** 14 * self.shiny[seen])[:, None] * (105, 62, 40)
        glass = self.lamps[seen] == WINDOW
        out[glass] += np.maximum(n[glass, 2:3], 0) * (58, 26, 40)                       # the sky in the windows
        lamp = self.lamps[seen] == TAIL
        out[lamp] = out[lamp] * (1 - red) + np.array((64, 44, 255)) * red
        out += 0.7 * np.maximum(out.max(1, keepdims=True) - 255, 0)                     # very bright paint gets whiter
        return [(b, g, r, 255) for b, g, r in np.clip(out, 0, 255).astype(int).tolist()]

    def stick_on(self, part, fit, eye, world):
        """Slits and letters on the box"""
        for shapes, color in ((self.slits, (18, 14, 16, 255)), (self.letters, (150, 205, 232, 255))):
            p = fit(eye.see(world(np.concatenate(shapes)))[0])
            cv2.fillPoly(part, np.split(p, np.cumsum([len(s) for s in shapes])[:-1]), color)


def paste(img, part, lo):
    """Puts a picture with 4 channels (the colours already times the alpha) at the place lo, cut at the edges"""
    x0, y0 = max(lo[0], 0), max(lo[1], 0)
    x1, y1 = min(lo[0] + part.shape[1], img.shape[1]), min(lo[1] + part.shape[0], img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    part, q = part[y0 - lo[1]:y1 - lo[1], x0 - lo[0]:x1 - lo[0]], img[y0:y1, x0:x1]
    keep = cv2.cvtColor(255 - part[:, :, 3], cv2.COLOR_GRAY2BGR)
    cv2.add(cv2.multiply(q, keep, scale=1 / 255), cv2.cvtColor(part, cv2.COLOR_BGRA2BGR), dst=q)
