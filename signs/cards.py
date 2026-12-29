"""The traffic signs as drawings. One drawing for everything: the page for the phone, the cards to print, and the pictures from which the reader learns and with which it is tested.

    parts("stop")     what the sign is made of: discs, areas, thick lines (numbers from 0 to 1 of its side, y goes down)
    face("stop")      the sign as a picture, and which part of the square is the sign
    svg("stop")       the same for a web page

    see = Eye(lens)                                                       the camera of the car (lane.LENS)
    see.put(img, (x, y, heading), [sign("stop", 40, 12, facing)])         the picture with this sign in it; places in cm on the floor, angles in rad

Every sign has much red or much blue in it: by that the reader finds it. The colour never says what a sign means: that is said by its shape, its word or number, and for the light by the lamp that shines."""
import math

import cv2
import numpy as np

AHEAD = 3.0                                            # the lens is so far ahead of the rear axle (cm)
SIDE = 400                                             # pixels of one side of a drawing
CARD, LIFT = 6.0, 0.8                                  # a sign is so wide and so high, and its lower edge is so far above the floor (cm)
PERCENT = 20, 30, 40, 50, 60, 70, 80, 90, 100          # the speed limits: so many percent of the top speed of the car
LIMITS = tuple("limit_%d" % q for q in PERCENT)
CLOSED = dict(closed_60="b0", closed_90="q0")          # in many typefaces the 6 and the 9 are nearly closed: only for the reader, they mean limit_60 and limit_90
NAMES = "stop", "no_entry", *LIMITS, "end", "people", "bump", "parking", "light_red", "light_yellow", "light_green"
WORDS = dict({q: "SPEED " + q[6:] for q in LIMITS}, stop="STOP", no_entry="NO ENTRY", end="END OF SPEED LIMIT", people="PEOPLE CROSS HERE", bump="BUMP AHEAD", parking="PARKING", light_red="RED LIGHT", light_yellow="YELLOW LIGHT", light_green="GREEN LIGHT")
MEANS = dict({"limit_%d" % q: "at most %d %% of the top speed" % q if q < 100 else "100 %: as fast as you can" for q in PERCENT},
             stop="stand 2 seconds, then go on", no_entry="stand until the sign is gone", end="100 % again: as fast as you can",
             people="slow; if somebody stands beside this sign: wait until they have crossed", bump="slow until 30 cm behind the sign", parking="park between the two cars, if there is room",
             light_red="stand (top lamp)", light_yellow="stand (middle lamp)", light_green="go (bottom lamp)")
RED, BLUE, WHITE, BLACK, DARK = "#d21419", "#0046c8", "#f5f5f5", "#141414", "#2d2d2d"
LAMPS = dict(light_red="#ff3228", light_yellow="#ffe13c", light_green="#50ff6e")
FRAME, LAMP_AT = (0.17, 0.02, 0.83, 0.98), (0.24, 0.50, 0.76)      # the traffic light: its frame (left, top, right, bottom), and how far down its lamps are
EDGE, BACK = 24, dict(paper="#ffffff", phone="#0c1016")      # what is around a sign on a card or on the screen of a phone: how much (pixels of a drawing) and which colour


# ---- the drawings
def arc(x, y, a, b, begin, end):
    """A piece of an ellipse around x, y as points; degrees, 0 = right, 90 = down"""
    n = max(int(abs(end - begin) / 12), 2)
    return [(x + a * math.cos(math.radians(begin + (end - begin) * i / n)), y + b * math.sin(math.radians(begin + (end - begin) * i / n))) for i in range(n + 1)]


LETTERS = dict(                                        # thick lines in a box from 0 to 1
    S=[arc(0.5, 0.27, 0.5, 0.27, 330, 90) + arc(0.5, 0.77, 0.5, 0.23, 270, 510)],
    T=[[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]],
    O=[arc(0.5, 0.5, 0.5, 0.5, 0, 360)],
    P=[[(0, 1), (0, 0)] + arc(0.5, 0.29, 0.5, 0.29, 270, 450) + [(0, 0.58)]])
LETTERS.update({"3": [arc(0.45, 0.26, 0.5, 0.26, 205, 450) + arc(0.45, 0.76, 0.55, 0.24, 270, 515)], "6": [arc(0.55, 0.42, 0.55, 0.42, 285, 180) + [(0, 0.68)], arc(0.5, 0.69, 0.5, 0.31, 0, 360)], "0": LETTERS["O"],
                "1": [[(0.12, 0.24), (0.62, 0), (0.62, 1)]], "2": [arc(0.5, 0.28, 0.5, 0.28, 190, 385) + [(0, 1), (1, 1)]], "4": [[(0.76, 1), (0.76, 0), (0, 0.68), (1, 0.68)]],
                "5": [[(0.92, 0), (0.14, 0), (0.07, 0.46)] + arc(0.47, 0.68, 0.53, 0.32, 230, 505)], "7": [[(0, 0), (1, 0), (0.36, 1)]], "8": [arc(0.5, 0.25, 0.44, 0.25, 0, 360), arc(0.5, 0.74, 0.5, 0.26, 0, 360)]})
LETTERS["9"] = [[(1 - x, 1 - y) for x, y in line] for line in LETTERS["6"]]
LETTERS["b"] = [[(0.93, 0.13)] + arc(0.5, 0.42, 0.5, 0.42, 300, 180) + [(0, 0.68)], LETTERS["6"][1]]          # a 6 and a 9 that are nearly closed
LETTERS["q"] = [[(1 - x, 1 - y) for x, y in line] for line in LETTERS["b"]]


def write(text, x, y, wide, high, gap, thick, color):
    """Letters side by side, their middle at x, y; wide, high = one letter"""
    left, out = x - (len(text) * wide + (len(text) - 1) * gap) / 2, []
    for i, q in enumerate(text):
        out += [("line", color, thick, [(left + i * (wide + gap) + a * wide, y - high / 2 + b * high) for a, b in line]) for line in LETTERS[q]]
    return out


def triangle(k):
    """A warning triangle with its tip at the top, k = how big (1 = as wide as the drawing), always around the same middle"""
    return [(0.5, 0.62 - 0.56 * k), (0.5 + 0.485 * k, 0.62 + 0.28 * k), (0.5 - 0.485 * k, 0.62 + 0.28 * k)]


def octagon(r):
    return [(0.5 + r * math.cos(math.pi * (k + 0.5) / 4), 0.5 + r * math.sin(math.pi * (k + 0.5) / 4)) for k in range(8)]


def block(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def parts(name):
    """What a sign is made of, from the back to the front. The coloured edge is broad on purpose (on a real sign it is thinner): the camera sees colours only half as sharp as light and dark, and a thin edge fades away 40 cm from the car"""
    middle = 0.5, 0.5
    if name == "stop":                                 # the letters are as high as on the real sign, a third of it: small letters look like the white bar of "no entry" from afar
        return [("area", WHITE, octagon(0.535)), ("area", RED, octagon(0.51)), *write("STOP", 0.5, 0.5, 0.12, 0.29, 0.066, 0.058, WHITE)]
    if name == "stop_hand":                            # the STOP sign of Israel: a white hand instead of the word
        fingers = [("line", WHITE, 0.062, [(0.392 + 0.072 * k, top + 0.03), (0.392 + 0.072 * k, 0.6)]) for k, top in enumerate((0.27, 0.22, 0.23, 0.30))]
        return [("area", WHITE, octagon(0.535)), ("area", RED, octagon(0.51)), ("area", WHITE, block(0.365, 0.5, 0.64, 0.76)), *fingers, ("line", WHITE, 0.065, [(0.61, 0.7), (0.71, 0.52)])]
    if name == "no_entry":
        return [("disc", WHITE, middle, 0.495), ("disc", RED, middle, 0.475), ("area", WHITE, block(0.18, 0.415, 0.82, 0.585))]
    if name in LIMITS or name in CLOSED:
        number = CLOSED.get(name, name[6:])
        size = (0.18, 0.33, 0.11, 0.068) if len(number) < 3 else (0.12, 0.29, 0.085, 0.058)         # three digits are narrower
        return [("disc", WHITE, middle, 0.495), ("disc", RED, middle, 0.475), ("disc", WHITE, middle, 0.335), *write(number, 0.5, 0.5, *size, BLACK)]
    if name == "end":
        return [("disc", WHITE, middle, 0.495), ("disc", BLUE, middle, 0.475), ("disc", WHITE, middle, 0.335), ("line", BLUE, 0.13, [(0.26, 0.74), (0.74, 0.26)])]
    if name in ("people", "bump"):                     # the warning triangles: somebody on a crossing, and a hump on the road
        out = [("area", WHITE, triangle(1.0)), ("area", RED, triangle(0.965)), ("area", WHITE, triangle(0.60))]
        if name == "bump":
            return out + [("area", BLACK, arc(0.5, 0.755, 0.15, 0.135, 180, 360)), ("line", BLACK, 0.035, [(0.29, 0.757), (0.71, 0.757)])]
        legs = [("line", BLACK, 0.042, [(0.505, 0.60), (x, 0.725)]) for x in (0.435, 0.57)]
        arms = [("line", BLACK, 0.03, [(0.50, 0.50), (x, y)]) for x, y in ((0.43, 0.575), (0.57, 0.565))]
        return out + [("disc", BLACK, (0.51, 0.435), 0.034), ("line", BLACK, 0.062, [(0.505, 0.50), (0.505, 0.60)]), *legs, *arms, *[("area", BLACK, block(x, 0.745, x + 0.055, 0.785)) for x in (0.29, 0.38, 0.47, 0.56, 0.65)]]
    if name == "parking":
        return [("area", WHITE, block(0.01, 0.01, 0.99, 0.99)), ("area", BLUE, block(0.035, 0.035, 0.965, 0.965)), *write("P", 0.52, 0.5, 0.30, 0.56, 0.0, 0.13, WHITE)]
    if name in LAMPS:                                  # black box in a blue frame, three lamps, one shines
        a, b, c, d = FRAME
        out = [("area", WHITE, block(a - 0.02, b - 0.02, c + 0.02, d + 0.02)), ("area", BLUE, block(*FRAME)), ("area", BLACK, block(a + 0.115, b + 0.09, c - 0.115, d - 0.09))]
        return out + [("disc", LAMPS[name] if k == name else DARK, (0.5, y), 0.115) for k, y in zip(LAMPS, LAMP_AT)]
    raise ValueError("no sign with the name " + name)


def bgr(color):
    return tuple(int(color[k:k + 2], 16) for k in (5, 3, 1))


def draw(img, things):
    """The parts into a square picture"""
    n = img.shape[0]
    dots = lambda P: np.round(np.asarray(P) * n * 16 - 8).astype(np.int32)
    for q in things:
        color = bgr(q[1]) if img.ndim == 3 else 255
        if q[0] == "area":
            cv2.fillPoly(img, [dots(q[2])], color, cv2.LINE_AA, 4)
        elif q[0] == "disc":
            cv2.circle(img, tuple(int(v) for v in dots(q[2])), int(q[3] * n * 16), color, -1, cv2.LINE_AA, 4)
        else:
            cv2.polylines(img, [dots(q[3])], False, color, int(round(q[2] * n)), cv2.LINE_AA, 4)
    return img


def face(name):
    """The sign as a picture, and what of the square belongs to it (0 = nothing: one sees what is behind it)"""
    return draw(np.zeros((SIDE, SIDE, 3), np.uint8), parts(name)), draw(np.zeros((SIDE, SIDE), np.uint8), parts(name)[:1])


def svg(name):
    """The same parts for a web page"""
    out = []
    for q in parts(name):
        if q[0] == "disc":
            out.append('<circle cx="%.3f" cy="%.3f" r="%.3f" fill="%s"/>' % (*q[2], q[3], q[1]))
        else:
            points = " ".join("%.3f,%.3f" % p for p in q[-1])
            out.append('<polygon points="%s" fill="%s"/>' % (points, q[1]) if q[0] == "area" else
                       '<polyline points="%s" fill="none" stroke="%s" stroke-width="%.3f" stroke-linecap="round" stroke-linejoin="round"/>' % (points, q[1], q[2]))
    return '<svg viewBox="0 0 1 1" xmlns="http://www.w3.org/2000/svg">%s</svg>' % "".join(out)


# ---- a sign in a picture of the car's camera
def pixel(lens, ahead, left, up):
    """Where a point is in the picture: cm ahead of the lens, to its left, above the floor -> column, row (nan behind the camera)"""
    f, w, cx, cy, p, roll, h, yaw = lens
    x, y, d = np.broadcast_arrays(*(np.asarray(q, float) for q in (ahead, left, h - np.asarray(up, float))))
    x, y = math.cos(yaw) * x + math.sin(yaw) * y, math.cos(yaw) * y - math.sin(yaw) * x
    z, dn, rt = x * math.cos(p) - d * math.sin(p), x * math.sin(p) + d * math.cos(p), -y
    flat = np.maximum(np.hypot(rt, dn), 1e-9)
    a = np.arctan2(flat, z)
    r = np.where(a < 1.45, np.tan(np.minimum(a * w, 1.5)) * f / w, np.nan)
    du, dv, c, s = r * rt / flat, r * dn / flat, math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


class Plate:
    """A flat upright thing: the middle of its lower edge (cm), the direction it shows to (rad), its size (cm), its lower edge above the floor (cm) and its drawing"""

    def __init__(self, x, y, facing, wide, high, up, drawing):
        self.x, self.y, self.facing, self.wide, self.high, self.up, (self.img, self.there) = x, y, facing, wide, high, up, drawing


def sign(name, x, y, facing, size=CARD, up=LIFT, back=None):
    """back = what it is on: "paper" (white around it), "phone" (dark around it) or None (cut out)"""
    if not back:
        return Plate(x, y, facing, size, size, up, face(name))
    img, there = (cv2.copyMakeBorder(q, EDGE, EDGE, EDGE, EDGE, cv2.BORDER_CONSTANT) for q in face(name))
    m = there[..., None] / 255.0
    img = (img * m + np.array(bgr(BACK[back])) * (1 - m)).astype(np.uint8)
    size *= 1 + 2 * EDGE / SIDE
    return Plate(x, y, facing, size, size, max(up - EDGE / SIDE * CARD, 0.0), (img, np.full_like(there, 255)))


class Eye:
    """The camera of the car. It knows for every pixel into which direction it looks (ahead, left, up), so a sign is set in exactly, also at the edge where this lens bends straight lines"""

    def __init__(self, lens, ahead=AHEAD, aside=0.0):
        """lens = zoom, bend, middle column and row, tilt, roll, height (cm), yaw, as lane.LENS; ahead, aside = where it sits: cm before the rear axle and left of it"""
        self.ahead, self.aside = ahead, aside
        f, w, cx, cy, p, roll, self.high, yaw = self.lens = list(lens)
        v, u = np.mgrid[0:360, 0:640].astype(np.float64)
        du, dv, c, s = u - cx, v - cy, math.cos(roll), math.sin(roll)
        du, dv = c * du + s * dv, -s * du + c * dv
        r = np.maximum(np.hypot(du, dv), 1e-6)
        a = np.arctan(w * r / f) / w
        rt, dn, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
        ahead, left, up = z * math.cos(p) + dn * math.sin(p), -rt, z * math.sin(p) - dn * math.cos(p)
        c, s = math.cos(yaw), math.sin(yaw)
        self.ways = np.stack([c * ahead - s * left, s * ahead + c * left, up], 2).astype(np.float32)

    def put(self, img, car, things, blur=0.8, light=1.0):
        """The picture with all things in it, what stands nearer hides what is behind it. car = (x, y, heading) of its rear axle; light = how bright they are, a number or a function that changes their colours.
        Returns the picture and for every thing (column, row, width, height, cm away), or None if it cannot be seen"""
        out, seen = img.copy(), [None] * len(things)
        c, s = math.cos(car[2]), math.sin(car[2])
        lx, ly = car[0] + self.ahead * c - self.aside * s, car[1] + self.ahead * s + self.aside * c
        far = [math.hypot(q.x - lx, q.y - ly) for q in things]
        for i in sorted(range(len(things)), key=lambda i: -far[i]):
            q = things[i]
            dx, dy, turn = q.x - lx, q.y - ly, q.facing - car[2]
            at = np.array([c * dx + s * dy, -s * dx + c * dy, q.up - self.high])       # the middle of the lower edge, as the lens sees it: ahead, left, up
            show = np.array([math.cos(turn), math.sin(turn), 0.0])
            if at @ show > -0.2:                                                        # it shows its back, or stands beside us
                continue
            side = np.array([-show[1], show[0], 0.0])                                   # to the right in the drawing (who looks at it has its left hand there)
            low, top, k = at - side * q.wide / 2, np.array([0, 0, q.high]), np.linspace(0, 1, 9)
            edge = np.concatenate([low + np.outer(k, side * q.wide), low + top + np.outer(k, side * q.wide), low + np.outer(k, top), low + side * q.wide + np.outer(k, top)])
            if (edge[:, 0] < 0.8).any():
                continue
            u, v = pixel(self.lens, edge[:, 0], edge[:, 1], edge[:, 2] + self.high)
            if not (np.isfinite(u).all() and np.isfinite(v).all()) or u.max() < 0 or u.min() > 639 or v.max() < 0 or v.min() > 359:
                continue
            a, b = max(int(u.min()) - 2, 0), min(int(u.max()) + 3, 640)
            e, g = max(int(v.min()) - 2, 0), min(int(v.max()) + 3, 360)
            if b - a < 2 or g - e < 2:
                continue
            ways = self.ways[e:g, a:b]
            deep = (at @ show) / np.minimum(ways @ show.astype(np.float32), -1e-6)
            spot = ways * deep[..., None] - at.astype(np.float32)
            p, o = spot @ side.astype(np.float32) / q.wide + 0.5, spot[..., 2] / q.high
            h, w = q.img.shape[:2]
            shrink = max(1.0, 0.7 * min(w / max(u.max() - u.min(), 1), h / max(v.max() - v.min(), 1)))    # a drawing much bigger than its place in the picture would flicker
            small = [cv2.resize(m, (max(int(w / shrink), 2), max(int(h / shrink), 2)), interpolation=cv2.INTER_AREA) if shrink > 1 else m for m in (q.img, q.there)]
            h, w = small[1].shape
            mx, my = (p * w - 0.5).astype(np.float32), ((1 - o) * h - 0.5).astype(np.float32)
            inside = np.clip(np.minimum(np.minimum(mx + 1, w - mx), np.minimum(my + 1, h - my)), 0, 1)
            color = cv2.remap(small[0], mx, my, cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE).astype(np.float32)
            color = light(color) if callable(light) else color * light
            there = cv2.remap(small[1], mx, my, cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE).astype(np.float32) / 255 * inside
            if blur:
                there, color = cv2.GaussianBlur(there, (0, 0), blur), cv2.GaussianBlur(color, (0, 0), blur)
            part = out[e:g, a:b]
            part[:] = np.clip(part + (color - part) * there[..., None], 0, 255).astype(np.uint8)
            seen[i] = (a, e, b - a, g - e, float(far[i]))
        return out, seen
