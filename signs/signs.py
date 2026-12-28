"""Reads the traffic signs of cards.py in a picture of the car's camera.

    r = Reader(lens)                 lens = lane.LENS
    r.read(img)                      [Seen(name, sure, clear, box, ahead, left, up)]: every sign in this picture, the nearest first

How it works, without any network:
1. Every sign has a red or a blue edge. So look for red and blue patches of the size and at the height above the floor that a sign has. Nothing else in the picture is looked at.
2. Cut the patch out and stretch it to a square: now it does not matter from which side we look at the sign.
3. Compare it with the drawings of all signs. The best one must fit well.
4. Two signs can look alike (30 and 60, or from afar STOP and NO ENTRY). So look once more only at the places where the two drawings differ: which of the two is it there? If that is not clear, nothing is read. The same with a card that is upside down or half covered.
5. Its inside must fit by itself: a red ring without the number is no speed limit.
6. The traffic light: which of its three lamps shines, the top, the middle or the bottom one? The place says it. The colour only may not contradict.
One look can still be wrong: rules.py waits until several pictures agree.
A sign that is not read costs a second. A sign that is not there and is read stops the car in the middle of a race: in doubt nothing is read."""
import math
from collections import namedtuple

import cv2
import numpy as np

import cards

Seen = namedtuple("Seen", "name sure clear box ahead left up")      # sure = how well it fits, clear = how clearly it is this one and not another one; box = column, row, width, height in the picture; ahead, left = cm from the lens; up = its middle above the floor (cm)
N, MARGIN = 36, 0.08                                       # a patch is compared in so many pixels a side; so much around it belongs to it
LEVELS = 0.28, 0.42, 0.56                                  # so red or so blue is an edge of a sign: a pale one 0.3, a good one 0.6 and more. The pink boards have up to 0.42: a sign in front of them is found with the last one
TOP, LOW = 84, 330                                         # rows of the picture in which signs can stand
LEAST = 13                                                 # a sign of fewer pixels cannot be read
SHAPE = 0.55, 1.35                                         # width : height of a round sign seen from the side, and from the front
UP = 1.5, 8.5                                              # the middle of a sign is so high above the floor (cm)
FARTHEST = 85.0                                            # and it stands at most so far away (cm)
SURE = dict(stop=0.76, no_entry=0.76, limit_30=0.72, limit_60=0.72, end=0.74, light=0.56)      # so well it has to fit (1 = the same picture). In 105 000 pictures of real drives without signs the best was 0.65, for NO ENTRY. The frame of the traffic light may fit worse: one of its lamps has to shine too
LEAST_FIT = 0.34                                           # a patch that fits worse than this at the first look is not looked at again
CLEAR = 0.20                                               # and so clearly it must be this sign and not another one (1 = as clear as the drawings, 0 = in the middle between both)
INSIDE = 0.50                                              # the middle of the sign alone (number, letters, bar) has to fit so well. Drawn signs: nearly always 0.6 and more. Red rings and blue frames with nothing in them: up to 0.37, with other things in them: up to 0.44
LAMP, OFF = 90, 0.62                                       # the lamp that shines is at least so bright (of 255), and the others have at most this part of it
SIZES = 24, 36, 60                                         # the drawings as they look from far, from the middle and from near (pixels in the picture)
MOVES = (1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0), (0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)      # to the side, up and down, wider and narrower, higher and lower
STEPS = 0.06, 0.03                                         # by such a part of the box, first more, then less
CLOSE = np.ones((5, 3), np.uint8)                          # white letters or a white bar can cut a small sign into an upper and a lower half: such a gap is closed (pixels of the half-size picture)
ROUND, INNER = (np.hypot(*(np.mgrid[0:N, 0:N] - (N - 1) / 2)) < q * N for q in (0.44, 0.267))       # a patch without its corners; what lies inside the coloured ring
RED, BLUE = ("stop", "no_entry", "limit_30", "limit_60"), ("end", "light")
LIGHTS = "light_red", "light_yellow", "light_green"        # the top, the middle, the bottom lamp
ODD = dict(limit_60=("turned_30",))                         # what looks like this sign and is not: a 30 upside down
WIDEST = 0.82                                              # width : height of the frame of a whole traffic light is 0.69, seen from the side less. If something stands before its lower part it seems wider, and its yellow lamp is where the green one should be


def paint(img, is_red, where, part):
    """How red (or how blue) every pixel is: 1 = as the most colourful part of the places in where, 0 = not at all. And how light its darkest colour is (steps of 255).
    Two measures, and the smaller one counts: the plain difference (white paper in bluish light is a bit blue compared with nothing) and the difference compared with how bright the pixel is (a dark pixel beside a blue one catches some of its blue)"""
    b, g, r = cv2.split(img.astype(np.float32))
    more, most = r - cv2.max(g, b) if is_red else b - r, cv2.max(cv2.max(b, g), r)
    return cv2.min(more / max(top(more[where], part), 20.0), more / (most + 12) / max(top((more / (most + 12))[where], part), 0.2)), cv2.min(cv2.min(b, g), r)


def top(values, part):
    """The value that only this part of them is above"""
    q, k = values.ravel(), int((1 - part) * (values.size - 1))
    return float(np.partition(q, k)[k])


def boxes(img, is_red, level):
    """All patches that are at least so red (or so blue), compared with how bright they are: column, row, width, height, area"""
    b, g, r = cv2.split(img)
    most = cv2.max(cv2.max(b, g), r)
    more = cv2.subtract(r, cv2.max(g, b)) if is_red else cv2.subtract(b, r)
    mask = cv2.compare(more, cv2.addWeighted(most, level, most, 0, 12 * level), cv2.CMP_GT)          # more > level * (most + 12), in whole numbers: ten times as fast
    if not cv2.countNonZero(mask):
        return []
    n, _, facts, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE), connectivity=8)
    return facts[1:n]


def exact(img, box, is_red):
    """The box to a part of a pixel: a side is where the colour falls to half of what it is inside"""
    a, b, w, h = box
    x, y = max(int(a) - 4, 0), max(int(b) - 4, 0)
    color, _ = paint(img[y:int(b + h) + 4, x:int(a + w) + 4], is_red, ..., 0.15)
    sides = []
    for q in (color, color.T):                             # columns, then rows: the three strongest pixels of each
        line = np.sort(q, 0)[-3:].mean(0)
        on = np.flatnonzero(line > 0.5)
        if len(on) < 5:
            return None
        i, k = int(on[0]), int(on[-1])
        sides += [i - (line[i] - 0.5) / (line[i] - line[i - 1]) if i else 0.0, k + (line[k] - 0.5) / (line[k] - line[k + 1]) if k + 1 < len(line) else float(k)]
    return x + sides[0], y + sides[2], sides[1] - sides[0], sides[3] - sides[2]


def piece(img, box):
    """The part of the picture with this box in it, and a big one made smaller first: that is quicker, and it does not flicker. Returns it, the box in it, and what turns a box in it back into one of the picture"""
    a, b, w, h = box
    x, y = max(int(a - w / 4) - 4, 0), max(int(b - h / 4) - 4, 0)
    part, f = img[y:int(b + 1.25 * h) + 5, x:int(a + 1.25 * w) + 5], min(1.5 * N / max(w, h), 1.0)
    if f < 1:
        part = cv2.resize(part, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return part, ((a - x + 0.5) * f - 0.5, (b - y + 0.5) * f - 0.5, w * f, h * f), lambda q: ((q[0] + 0.5) / f - 0.5 + x, (q[1] + 0.5) / f - 0.5 + y, q[2] / f, q[3] / f)


def square(img, box):
    """The box with a little around it, stretched to N x N pixels"""
    a, b, w, h = box
    kx, ky = w * (1 + 2 * MARGIN) / N, h * (1 + 2 * MARGIN) / N
    M = np.array([[kx, 0, a - MARGIN * w + 0.5 * kx], [0, ky, b - MARGIN * h + 0.5 * ky]], np.float32)
    return cv2.warpAffine(img, M, (N, N), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def look(cut, is_red):
    """What is compared: the color of the sign and light and dark, both from 0 to 1 within this patch, so it does not matter how bright the room is or how pale the camera makes the colours"""
    color, light = paint(cut, is_red, ROUND, 0.1)
    dark, white = top(light[ROUND], 0.95), top(light[ROUND], 0.05)
    return np.dstack([np.clip(color, 0, 1), np.clip((light - dark) / max(white - dark, 80.0), 0, 1)])


def ready(drawn, where):
    """What alike() needs of a drawing, worked out only once: which places count, and how much each of them differs from the mean"""
    at = np.flatnonzero(where)
    q = drawn.reshape(-1, 2)[at]
    q = q - q.mean(0)
    return at, q / math.sqrt((q * q).sum())


def alike(p, known):
    """How well a patch fits a drawing (what ready() made of it): 1 = the same, 0 = nothing in common"""
    q = p.reshape(-1, 2)[known[0]]
    a, b = q.sum(0)
    return float(np.vdot(q, known[1])) / math.sqrt(max(float(np.vdot(q, q)) - float(a * a + b * b) / len(q), 1e-9))


def rather(p, one, other):
    """Is the patch rather this drawing or rather the other one? Only the places count where the two differ. 1 = just like the first, 0 = in the middle, -1 = just like the other"""
    both = one[1] & other[1]
    a, b = one[0][both], other[0][both]
    d = a - b
    return float(((p[both] - (a + b) / 2) * d).sum() / max((d * d).sum() / 2, 1e-6))


def drawing(name, size):
    """How a sign looks that is so many pixels high in the camera's picture: its square, which part of it counts, how high its coloured edge is (1 = the whole sign), and for alike() the whole sign and only its inside"""
    img, there = cards.face(dict(light="light_red", turned_30="limit_30").get(name, name))
    is_red = name not in BLUE
    m = there[..., None] / 255.0
    img = (img * m + 128 * (1 - m)).astype(np.uint8)
    if name == "light":                                    # only its frame and its dark box count here, the lamps are looked at by themselves
        there = cards.draw(np.zeros_like(there), [("area", cards.WHITE, cards.block(*cards.FRAME))])
        for y in cards.LAMP_AT:
            cv2.circle(there, (cards.SIDE // 2, int(y * cards.SIDE)), int(0.16 * cards.SIDE), 0, -1)
    if name == "turned_30":
        img, there = cv2.rotate(img, cv2.ROTATE_180), cv2.rotate(there, cv2.ROTATE_180)
    rim = 2 * (size // 5)
    img, there = (cv2.copyMakeBorder(cv2.resize(q, (size, size), interpolation=cv2.INTER_AREA), rim, rim, rim, rim, cv2.BORDER_CONSTANT, value=v) for q, v in ((img, (128, 128, 128)), (there, 0)))
    img = cv2.cvtColor(cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.0), cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)       # not quite sharp, and the colours half as sharp: as in the car's video
    box = exact(img, max(boxes(img, is_red, LEVELS[1]), key=lambda q: q[4])[:4], is_red)
    part, at, _ = piece(img, box)
    p, there = look(square(part, at), is_red), square(there, box) > 128
    return p, there, box[3] / size, ready(p, there), ready(p, INNER)


class Reader:
    def __init__(self, lens):
        self.lens = list(lens)
        self.known = {size: {name: drawing(name, size) for name in (*RED, *BLUE, *sum(ODD.values(), ()))} for size in SIZES}
        x0, y0, x1, y1 = cards.FRAME
        self.lamp_at = [((0.5 - x0) / (x1 - x0), (y - y0) / (y1 - y0)) for y in cards.LAMP_AT]                        # the middles of the lamps in the box of the blue frame

    def place(self, box, high):
        """Where a sign stands whose coloured edge fills this box and is so high (cm): ahead, left and up from the lens and the floor (cm)"""
        a, b, w, h = box
        (x0, y0, z0), (x1, y1, z1) = self.way(a + w / 2, b), self.way(a + w / 2, b + h)
        top, low = z0 / math.hypot(x0, y0), z1 / math.hypot(x1, y1)                     # how steep the ways to its upper and its lower edge are
        far = high / max(top - low, 1e-3)
        side = math.atan2(y0 + y1, x0 + x1)
        return far * math.cos(side), far * math.sin(side), self.lens[6] + far * (top + low) / 2

    def way(self, col, row):
        """Into which direction a pixel looks: ahead, left, up"""
        f, w, cx, cy, p, roll, _, yaw = self.lens
        du, dv, c, s = col - cx, row - cy, math.cos(roll), math.sin(roll)
        du, dv = c * du + s * dv, -s * du + c * dv
        r = max(math.hypot(du, dv), 1e-6)
        a = math.atan(w * r / f) / w
        rt, dn, z = math.sin(a) * du / r, math.sin(a) * dv / r, math.cos(a)
        ahead, left, up = z * math.cos(p) + dn * math.sin(p), -rt, z * math.sin(p) - dn * math.cos(p)
        return math.cos(yaw) * ahead - math.sin(yaw) * left, math.sin(yaw) * ahead + math.cos(yaw) * left, up

    def patches(self, img):
        """Red and blue patches that could be a sign by their size, their shape and their height above the floor: [(is it red, box)]"""
        out = []
        small = cv2.resize(img[TOP:LOW], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)         # colours are only half as sharp as light and dark in this video, and it is four times as fast
        for is_red in (True, False):
            slim = SHAPE[0] * (1 if is_red else 0.62)                                               # the frame of the traffic light is narrower than a round sign
            for level in LEVELS:
                for a, b, w, h, area in boxes(small, is_red, level):
                    if h < LEAST / 2 or not 0.8 * slim < w / h < 1.2 * SHAPE[1] or area < 0.2 * w * h:
                        continue
                    box = exact(img, (2 * a, 2 * b + TOP, 2 * w, 2 * h), is_red)
                    if not box or box[3] < LEAST or not slim < box[2] / box[3] < SHAPE[1] or box[0] < 1 or box[0] + box[2] > 638 or box[1] < TOP or box[1] + box[3] > LOW:
                        continue
                    if any(red == is_red and max(abs(u - v) for u, v in zip(box, q)) < 1.5 for red, q in out):     # we have it already
                        continue
                    ahead, left, high = self.place(box, 0.95 * cards.CARD)
                    if math.hypot(ahead, left) < FARTHEST and UP[0] < high < UP[1]:
                        out.append((is_red, box))
        return out

    def read(self, img):
        """Every sign in this picture, the nearest first"""
        looks, out = [], []
        for is_red, box in self.patches(img):
            names = RED if is_red else BLUE
            known = self.known[min(SIZES, key=lambda q: abs(math.log(box[3] / 0.95 / q)))]
            part, at, _ = piece(img, box)
            p = look(square(part, at), is_red)
            looks.append((max(alike(p, known[k][3]) for k in names), box, is_red, known))
        for fit, box, is_red, known in sorted(looks, key=lambda q: -q[0]):
            if fit < LEAST_FIT or any(q.box[0] < box[0] + box[2] and box[0] < q.box[0] + q.box[2] for q in out):                     # nothing like a sign, or here is one already
                continue
            got = self.which(img, box, is_red, known)
            if got:
                name, sure, clear, box = got
                ahead, left, up = self.place(box, cards.CARD * known["light" if name in LIGHTS else name][2])
                out.append(Seen(name, round(sure, 2), round(clear, 2), tuple(int(round(v)) for v in box), round(ahead, 1), round(left, 1), round(up, 1)))
        return sorted(out, key=lambda q: math.hypot(q.ahead, q.left))

    def which(self, img, box, is_red, known):
        """Which of these signs is in the box: its name, how well it fits, how clearly it is this one, and its box; or None"""
        names, wide, (img, box, back) = RED if is_red else BLUE, box[2] / box[3], piece(img, box)
        cut = square(img, box)
        p = look(cut, is_red)
        two = sorted(names, key=lambda k: -alike(p, known[k][3]))[:2]                   # the two best ones are followed
        best = max(alike(p, known[k][3]) for k in two), cut, box, p
        for step in STEPS:                                 # the box may sit a bit beside the sign: move and stretch it as long as it fits better
            a, b, w, h = best[2]
            for da, db, dw, dh in MOVES:
                near = a + w * step * (da - dw / 2), b + h * step * (db - dh / 2), w * (1 + step * dw), h * (1 + step * dh)
                cut = square(img, near)
                p = look(cut, is_red)
                fit = max(alike(p, known[k][3]) for k in two)
                if fit > best[0]:
                    best = fit, cut, near, p
        sure, cut, box, p = best
        name = max(names, key=lambda k: alike(p, known[k][3]))
        clear = min(rather(p, known[name], known[other]) for other in (*names, *ODD.get(name, ())) if other != name)
        if sure < SURE[name] or clear < CLEAR or name != "light" and alike(p, known[name][4]) < INSIDE:
            return None
        if name == "light":
            name = self.lamp(cut) if wide < WIDEST else None
        return name and (name, sure, clear, back(box))

    def lamp(self, cut):
        """Which lamp shines? The place decides. None if none or more than one is clearly on, or if it clearly has the colour of another place (a lamp that is too bright for the camera is white: that is all right)"""
        bright, places = cut.max(2), []
        for x, y in self.lamp_at:
            c, r = (MARGIN + x) / (1 + 2 * MARGIN) * N, (MARGIN + y) / (1 + 2 * MARGIN) * N
            places.append((slice(int(round(r - 2.5)), int(round(r + 2.5))), slice(int(round(c - 3.5)), int(round(c + 3.5)))))     # a lamp is wider than high here: the narrow box was stretched
        shine = [float(bright[q].mean()) for q in places]
        k = int(np.argmax(shine))
        if shine[k] < LAMP or max(q for i, q in enumerate(shine) if i != k) > OFF * shine[k]:
            return None
        b, g, r = cut[places[k]].reshape(-1, 3).astype(float).mean(0)
        most = max(b, g, r) + 12
        color = "light_red" if r - g > 0.4 * most else "light_green" if g - r > 0.15 * most else "light_yellow" if min(r, g) - b > 0.3 * most else LIGHTS[k]
        return LIGHTS[k] if color == LIGHTS[k] else None
