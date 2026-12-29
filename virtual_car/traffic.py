"""Traffic signs, a traffic light, a cone and a person for the virtual car, as things that stand on the floor: a plate on a post with a foot. One drawing for everybody: the shapes of signs/cards.py.

    plate("stop", x, y, facing, wide)     what the camera of the car sees: a flat picture of the whole sign, with its post (cards.Plate)
    solid("stop", wide)                   the same sign as a solid thing for the 3D world: (corners, order, unit) for world3d.Mesh. It stands at 0, 0 and shows along +x; everything in cm
    head("stop", size)                    only its face, cut out: (picture, how solid every pixel is)

The colour never says alone what a sign means: every sign has its own shape and its word or picture, and of the light the PLACE of the shining lamp counts: top = stand, bottom = go."""
import math
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [q for q in (str(HERE.parent / "signs"),) if q not in sys.path]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import cards  # noqa: E402

LIFT = 1.6                                             # the lower edge of a sign is so far above the floor (cm)
POST, FOOT, FOOT_HIGH = 0.13, 0.85, 0.28               # half as wide are the post and the foot; so high is the foot (cm)
STEEL, RUBBER = (126, 122, 118), (44, 42, 42)          # their colours in a picture (blue, green, red)
STRONG = 0.2, 1.25                                     # the same two for the solid sign: a thicker post and a heavier foot (cm)
THICK = 0.16                                           # so thick is the plate (cm)
LAYER = 0.02                                           # every part of the drawing lies so much before the one behind it (cm)
DEEP, HOOD = 0.6, 0.20                                 # so deep is the box of the traffic light, and so far its hoods stand out (cm)
GLOW = 2.6                                             # a lamp that is on: so much brighter than its colour
SHORT = dict(stop="STOP", no_entry="NO ENTRY", end="END", people="PEOPLE", bump="BUMP", parking="PARKING", light_red="RED: STAND", light_yellow="YELLOW: STAND", light_green="GREEN: GO", cone="CONE", person="PERSON")
THINGS = dict(cone=(1.6, 2.0), person=(2.9, 7.5))      # what is no sign: so wide and so high (cm), as the race program knows them (tests/test_small.py)
RED, WHITE, CLOTH, SKIN, SHOES = (45, 40, 190), (225, 225, 225), (110, 50, 30), (130, 165, 215), (40, 36, 34)      # their colours in a picture
BAND = 1.35, 1.7                                       # the white band of the cone, from here to there (cm). In the middle of the cone it hides it: the race program then sees two small red spots, and nothing (measured)
LEG, GAP, HIP, NECK = 1.1, 0.7, 2.8, 5.9               # the person: one leg, the gap between both, and how high the legs and the body reach (cm)


def short(name):
    """The word under a sign in the view from above"""
    return SHORT.get(name) or cards.WORDS[name]


# ---- flat: for the camera of the car, and for the view from above
@lru_cache(64)
def drawing(name, wide):
    """The whole sign as a picture: its face, the post and the foot below it"""
    face, there = cards.face(name)
    n = cards.SIDE
    more = int(round(LIFT * n / wide))
    img, solid_ = np.zeros((n + more, n, 3), np.uint8), np.zeros((n + more, n), np.uint8)
    cm = n / wide
    for half, top, color in ((POST, n // 2, STEEL), (FOOT, n + more - int(FOOT_HIGH * cm), RUBBER)):
        a, b = (int(round(n / 2 + s * half * cm)) for s in (-1, 1))
        img[top:, a:b], solid_[top:, a:b] = color, 255
    m = there[..., None] / 255.0
    img[:n], solid_[:n] = (img[:n] * (1 - m) + face * m).astype(np.uint8), np.maximum(solid_[:n], there)
    return img, solid_


def plate(name, x, y, facing, wide):
    q = cards.Plate(x, y, facing, wide, wide + LIFT, 0.0, drawing(name, wide))
    q.name = name
    return q


@lru_cache(4)
def drawing_of(name):
    """The cone or the person from the front, cut out: (picture, how solid every pixel is)"""
    k = 60                                             # pixels for a centimetre
    wide, high = THINGS[name]
    w, h = round(wide * k), round(high * k)
    img, there = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)

    def area(points, color):
        P = np.round([((x + wide / 2) * k * 16, (high - z) * k * 16) for x, z in points]).astype(np.int32)
        cv2.fillPoly(img, [P], color, cv2.LINE_AA, 4)
        cv2.fillPoly(there, [P], 255, cv2.LINE_AA, 4)

    if name == "cone":
        half = lambda z: 0.8 - 0.55 * z / high         # 0.8 cm at the foot, 0.25 at the top
        for low, top, color in ((0.0, high, RED), (*BAND, WHITE)):
            area([(-half(low), low), (half(low), low), (half(top), top), (-half(top), top)], color)
    else:
        for side in (-1, 1):
            a = side * (GAP / 2 + LEG / 2)
            area([(a - LEG / 2, 0), (a + LEG / 2, 0), (a + LEG / 2, HIP), (a - LEG / 2, HIP)], CLOTH)
            area([(a - LEG / 2, 0), (a + LEG / 2, 0), (a + LEG / 2, 0.4), (a - LEG / 2, 0.4)], SHOES)
        area([(-wide / 2, HIP), (wide / 2, HIP), (wide / 2, NECK - 0.4), (wide / 2 - 0.5, NECK), (-wide / 2 + 0.5, NECK), (-wide / 2, NECK - 0.4)], CLOTH)
        a, r = np.linspace(0, 2 * math.pi, 40), (high - NECK) / 2
        area(np.stack([r * np.cos(a), NECK + r + r * np.sin(a)], 1), SKIN)
    return img, there


def thing(name, x, y, facing):
    """The cone or the person for the camera of the car"""
    q = cards.Plate(x, y, facing, *THINGS[name], 0.0, drawing_of(name))
    q.name = name
    return q


def solid_of(name, who=0, pose=None):
    """The cone or the person for the 3D world. who: 0 = somebody with a school bag, 1 = a guard in a bright vest. pose: see figures.person"""
    import figures
    return figures.cone() if name == "cone" else figures.person(figures.KINDS[who % 2], pose)


def ready(who):
    """Reads and builds every picture of this person"""
    import figures
    for pose in (None, *range(2 * figures.STEPS)):
        solid_of("person", who, pose)


def walking(thing, t):
    """Which way the person looks in second t, and which picture of the walk it is (None = stands). thing: function of the time, see game.Plan.things"""
    import figures
    now, x, y, moves = thing(t), 0.0, 0.0, 0.0
    for k in range(-4, 5):                             # they turn round within half a second
        a, b = thing(max(t + 0.06 * k, 0.0)), thing(max(t + 0.06 * k, 0.0) + 0.02)
        dx, dy = b.x - a.x, b.y - a.y
        fast = math.hypot(dx, dy)
        goes = fast > 1e-4
        x += dx / fast if goes else math.cos(now.facing)
        y += dy / fast if goes else math.sin(now.facing)
        moves = fast / 0.02 if goes and k == 0 else moves
    return math.atan2(y, x), figures.pose_after(moves * t) if moves else None


@lru_cache(64)
def head(name, size):
    img, there = drawing_of(name) if name in THINGS else cards.face(name)
    if name in THINGS:                                 # it is not a square: room beside it
        n = max(there.shape)
        a, b = ((n - q) // 2 for q in there.shape)
        img, there = (cv2.copyMakeBorder(q, a, n - there.shape[0] - a, b, n - there.shape[1] - b, cv2.BORDER_CONSTANT) for q in (img, there))
    return tuple(cv2.resize(q, (size, size), interpolation=cv2.INTER_AREA) for q in (img, there))


# ---- solid: for the 3D world
def paint_of(color):
    """A colour of the drawings as light (red, green, blue)"""
    b, g, r = cards.bgr(color)
    return tuple((q / 255.0) ** 2.2 for q in (r, g, b))


def outline(part):
    """An area or a disc of a drawing as its corners, in the order of the hands of a clock"""
    if part[0] == "disc":
        a = np.linspace(0, 2 * math.pi, 41)[:-1]
        return np.stack([part[2][0] + part[3] * np.cos(a), part[2][1] + part[3] * np.sin(a)], 1)
    P = np.asarray(part[2], float)
    P = P[:-1] if len(P) > 3 and np.allclose(P[0], P[-1]) else P
    x, y = P.T
    return P if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else P[::-1]


@lru_cache(64)
def solid(name, wide, shines=False, who=0, pose=None):
    """shines: at night its face can be seen without the sun, as real signs throw back the lamps of the car"""
    if name in THINGS:
        return solid_of(name, who, pose)
    import build3d
    light = name in cards.LAMPS
    b = build3d.Builder(wide + LIFT + 1.0)
    place = lambda P, x: np.stack([np.full(len(P), x), (P[:, 0] - 0.5) * wide, LIFT + (1 - P[:, 1]) * wide], 1)          # a place of the drawing -> in the room; who looks at the sign has +y at the right

    def flat(P, x, color, back=False, glow=0.0, **k):
        """A convex area with its middle, seen from the front (or from the back)"""
        Q = np.vstack([P.mean(0), P])
        n = len(P)
        I = [(0, 1 + (i + 1) % n, 1 + i) if not back else (0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
        N = np.tile((-1.0 if back else 1.0, 0, 0), (n + 1, 1))
        if glow:
            k.update(pattern=255)
        b.add(place(Q, x), N, I, np.array(color) * (glow or 1.0), **k)

    def body(P, x0, x1, color, **k):
        """The rim between back and front"""
        A, B = place(P, x0), place(P, x1)
        for i in range(len(P)):
            j = (i + 1) % len(P)
            b.quad([A[i], B[i], B[j], A[j]], color, **k)

    steel, dark = (0.42, 0.43, 0.45), (0.025, 0.025, 0.028)
    post, foot = STRONG
    b.cylinder((-0.12, 0, 0), foot, FOOT_HIGH, dark, 32, r2=foot * 0.8, rough=0.85)
    b.lathe((-0.12, 0, 0), [(foot - 0.01, 0.10), (foot - 0.05, 0.22)], (0.95, 0.58, 0.004), 32, rough=0.5)      # a yellow ring around the foot
    b.lathe((-THICK - post, 0, 0), [(0.42, FOOT_HIGH), (0.34, 0.7), (post, 0.78)], dark, 24, rough=0.6)
    b.cylinder((-THICK - post, 0, FOOT_HIGH), post, LIFT + wide * 0.8 - FOOT_HIGH, steel, 16, rough=0.35, metal=1.0)
    parts = cards.parts(name)
    P = outline(parts[0])
    body(P, -THICK, 0.0, steel, rough=0.4, metal=1.0)
    flat(P, -THICK, (0.30, 0.31, 0.33), back=True, rough=0.5, metal=1.0)
    x, glow = 0.0, 0.42 if shines else 0.0
    for q in parts:
        x += LAYER
        if light and q[0] == "disc":                   # the lamps, each in its hood
            on = q[1] != cards.DARK
            flat(outline(q), x, paint_of(q[1]) if on else (0.012, 0.012, 0.014), glow=GLOW if on else 0.0, rough=0.25, coat=0.8)
            r = q[3] * 1.10
            a = np.radians(np.linspace(180 - 8, 360 + 8, 15))
            H = np.stack([q[2][0] + r * np.cos(a), q[2][1] + r * np.sin(a)], 1)
            A, B = place(H, x - LAYER), place(H, x + HOOD)
            for i in range(len(H) - 1):
                b.quad([A[i], A[i + 1], B[i + 1], B[i]], dark, rough=0.6)
                b.quad([A[i], B[i], B[i + 1], A[i + 1]], dark, rough=0.8)
            x -= LAYER
            continue
        color = paint_of(q[1])
        k = dict(rough=0.35, coat=0.5, glow=glow if max(color) > 0.05 else 0.0)
        if light and q[1] == cards.BLACK:              # the box stands out of the board
            box = outline(q)
            body(box, x - LAYER, x + DEEP, dark, rough=0.5)
            x += DEEP
            flat(box, x, dark, rough=0.5)
        elif q[0] == "line":
            half = q[2] / 2
            for c in q[3]:                             # round ends and corners
                flat(outline(("disc", "", c, half)), x, color, **k)
            for c, d in zip(np.asarray(q[3], float), np.asarray(q[3], float)[1:]):
                t = d - c
                if np.hypot(*t) > 1e-6:
                    n = np.array([-t[1], t[0]]) / np.hypot(*t) * half
                    flat(outline(("area", "", [c + n, d + n, d - n, c - n])), x, color, **k)
        else:
            flat(outline(q), x, color, **k)
    return b.mesh()
