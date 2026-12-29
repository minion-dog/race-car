"""Finds two hands in the pictures of the laptop's camera, with OpenCV and numpy only. No camera is opened here: pictures go in, places come out.

1. EMPTY: it looks at the picture without hands for a moment.
2. HOLD: both fists are held in two circles for 2 s. It learns their colours (any skin, gloves too), and the colours of everything else.
3. FOLLOW: in every picture it asks each pixel near the last place: do you have a colour of this hand, and are you different from the picture without hands? The middle of the thickest
   spot is the middle of the fist, and its middle distance to the edge is the size. A hand that comes closer gets bigger.
The HEAD has the colour of the hands. When the person leans over, it is in a new place, and there it looks like a hand. So the head is found in the picture without hands, followed by what it looks like
(hair, eyes, beard), and nothing inside it can be a hand. How big it is also says how close the person sits: the hands are that much bigger too.
Second way, for bad light: a printed marker in the hand. When a hand is learned with a marker, only this marker counts for it.

All lengths are shares of the width of the picture. x and y are those of the mirrored picture, as the person sees it: 0, 0 = upper left corner."""
import math
from typing import NamedTuple

import cv2
import numpy as np

WIDE = 320                                               # so wide is the small picture in which it searches
CIRCLES = (0.29, 0.345), (0.71, 0.345)                   # where the fists are held while they are learned: wheel, gear stick
SPOT, NEAR = 0.030, 0.075                                # this part of the circle must be covered by the hand; so far from the middle of the circle may the fist be
SMALL, BIG = 0.034, 0.095                                # radius of a fist: smaller = too far away, bigger = too close
EMPTY_S, HOLD_S, FIRST_S = 1.0, 2.0, 1.0                 # so long without hands, so long hands in the circles, and so long the camera gets used to the light
CALM = 9.0                                               # brightness of a rough field may change so much while the picture without hands is taken
HANDS_UP = 25.0                                          # something round stands out so much in both circles: the hands are not down yet
STILL = 0.018                                            # and the middle of a hand may move so far in 0.25 s: a trembling hand is still, a moving one not
MARKERS = 1, 2                                           # numbers of the printed markers (DICT_4X4_50): wheel, gear stick
MARKER_R = 0.667                                         # a marker of 6 cm counts like a fist with a radius of 4 cm
PRIOR = 1.1                                              # so much more likely it must be "hand" than "something else" (logarithm)
REACH = 0.33                                             # about 25 cm, from N to the box of R and a little more: what is further away from the place where the hand was learned is not this hand (cards that were swapped)
READ_S, WERE_THERE = 3.0, "YOUR HANDS WERE THERE TOO EARLY: take them down"      # so long it shows why learning did not succeed
LIFT = 2.5                                               # so many times its own radius (10 cm) a hand may be higher than it was learned if it also came to the middle: that is where the head is
FAR_UP, INWARD, AGAIN = 4.0, 1.0, 5.0                    # in radii: beside the wheel it may be so much higher or lower (16 cm: who turns a wheel in the air lifts the hand); so far to the middle; a lost hand is looked for so far around (20 cm)
SIDE = 0.55, 0.54                                        # the wheel hand is never further right than this, the stick hand never further left: in the middle there is the face
BOXES = 0.15, 0.20                                       # the stick hand may go so far up (also to the middle: gear 1) and down, in shares of the picture, however small it is: there are the boxes of the gears
LIGHTS = 0.72, 0.82, 0.91, 1.0, 1.1, 1.22                # the learned colours also count when they are so much darker or brighter
PART, SWAY = 4, 2                                        # is something new here? That is asked in a picture that is 4 times smaller; the head may move so many pixels of it and is still nothing new
SIZES = (0.70, 1.45), (0.55, 1.5)                        # a fist may get so much smaller and bigger than it was learned. A face is 1.75 times as big as a fist
UP = 0.4                                                 # the hand is the upper end of the arm: so much more a place counts that lies one radius higher
ANGLES, STEPS = 48, 26                                   # rays from the middle of the fist to its edge, points on each
HEAD = 0.05, 0.13                                        # radius of a face: smaller or bigger is something else, a wall for example
OVAL, OVAL_NEAR = (0.5, 0.280, 0.085), 0.09              # here the face belongs while it learns: x, y, radius. A spot of skin counts as the face only when it is so near to it
HEAD_AT, HEAD_FIRST = 0.55, 0.40                         # so alike a place must be to count as the head, and so alike to the face as it was learned
HEAD_LOST, HEAD_WAY = 0.3, 0.05                          # not sure for so long (0.5 s) = lost; so far it may move between two pictures
HEAD_DOWN = 0.12                                         # the head never sinks lower than this: there is the shirt
HEAD_FAR = 0.9, 1.6                                      # and the head may get so much smaller and bigger (the person moves back or comes closer)
RAYS = np.stack([np.cos(np.arange(ANGLES) * 2 * math.pi / ANGLES), np.sin(np.arange(ANGLES) * 2 * math.pi / ANGLES)], 1).astype(np.float32)
OUT = np.linspace(0.30, 2.0, STEPS, dtype=np.float32)


class Place(NamedTuple):
    """Where a hand is"""
    x: float
    y: float
    r: float                                             # radius of the fist
    by: str                                              # "hand" or "marker"


def bins(img):
    """The number of the colour of every pixel: 32 steps each of blue, green and red"""
    q = (img >> 3).astype(np.int32)
    return (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]


def cube(colors, lights):
    """How often each colour comes (sum 1), a little smeared. lights: the same colours in more or less light count too"""
    out = np.zeros(32768, np.float64)
    for k in lights:
        out += np.bincount(bins(np.clip(colors.astype(np.float32) * k, 0, 255).astype(np.uint8)), minlength=32768)
    out = out.reshape(32, 32, 32).astype(np.float32)
    for axis in range(3):                                # a soft step of one bin in every direction
        q = np.moveaxis(out, axis, 0)
        out = np.moveaxis(0.5 * q + 0.25 * np.concatenate([q[:1], q[:-1]]) + 0.25 * np.concatenate([q[1:], q[-1:]]), 0, axis)
    return out.ravel() / max(float(out.sum()), 1.0)


def weigh(mine, rare):
    """How much each colour speaks for the hand (above 0) or against it"""
    return np.clip(np.log((mine + 1.5e-5) / (rare + 1.5e-5)), -5, 5).astype(np.float32)


def edge(E, x, y, r):
    """From a point in the fist in 48 directions: where does the hand end? Returns the middle and the radius that fit to it, and on how many rays an edge was found"""
    x, y, r = float(x), float(y), float(r)               # a number of numpy would make all of it 64 bits long, and OpenCV does not take that
    for _ in range(3):
        way = OUT * r
        q = cv2.remap(E, x + RAYS[:, :1] * way, y + RAYS[:, 1:] * way, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-3.0)
        no = q < 0
        i = no.argmax(1)
        found = no.any(1)
        a, b = q[np.arange(ANGLES), np.maximum(i - 1, 0)], q[np.arange(ANGLES), i]
        far = np.where(found, way[np.maximum(i - 1, 0)] + (way[1] - way[0]) * np.where(i > 0, a / np.maximum(a - b, 1e-3), 0.0), way[-1])
        r_new = float(np.median(far))
        if r_new < 2.0:
            return None
        push = 2 * (np.where(far > 1.3 * r_new, r_new, np.maximum(far, 0.5 * r_new))[:, None] * RAYS).mean(0)      # a ray that finds no edge runs along the arm: it must not pull
        x, y, r = x + float(push[0]), y + float(push[1]), r_new
    return x, y, r, float(found.mean())


def rim(img, x, y):
    """How much a round thing, as big as a fist, stands out from what is around it. x, y: its middle (shares of the width). Where a hand is, that is a lot"""
    out = []
    for r in (0.04 * WIDE, 0.052 * WIDE, 0.07 * WIDE):
        a, b = (cv2.remap(img, float(x) * WIDE + RAYS[:, :1] * q * r, float(y) * WIDE + RAYS[:, 1:] * q * r, cv2.INTER_LINEAR).astype(np.float32) for q in (0.75, 1.3))
        out.append(float(np.median(np.abs(a - b).max(-1))))
    return max(out)


def fist(E, x, y, r, reach):
    """The fist near (x, y) in the map E (above 0 = hand), about as big as r. Returns (x, y, r, share of the edge that was seen) or None. All in pixels"""
    h, w = E.shape
    m = reach * r + 1.6 * r
    x0, y0, x1, y1 = max(int(x - m), 0), max(int(y - m), 0), min(int(x + m) + 1, w), min(int(y + m) + 1, h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    mask = cv2.copyMakeBorder((E[y0:y1, x0:x1] > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.drawContours(mask, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)       # a hole in a fist (too bright there, or a deep shadow) is fist too
    E = E.copy()
    E[y0:y1, x0:x1][(mask[1:-1, 1:-1] > 0) & (E[y0:y1, x0:x1] <= 0)] = 0.5
    thick = cv2.distanceTransform(mask, cv2.DIST_L2, 3)[1:-1, 1:-1]
    gx, gy = np.arange(x0, x1, dtype=np.float32)[None, :] - x, np.arange(y0, y1, dtype=np.float32)[:, None] - y
    good = np.minimum(thick, 1.2 * r) * np.exp(-(gx * gx + gy * gy) / (2 * (0.55 * reach * r) ** 2) - UP * gy / r)      # thick, but not thicker than a fist, and near. A bare arm is as thick everywhere: there the upper end counts
    j, i = divmod(int(good.argmax()), good.shape[1])
    return edge(E, float(x0 + i), float(y0 + j), max(float(thick[j, i]), 0.6 * r)) if thick[j, i] > 0.45 * r else None


class HandEyes:
    """see() takes the next picture. Then: state = EMPTY, HOLD or FOLLOW; done = how much of this step is done (0 to 1); hint = what the person should do; hands = the places of wheel hand and stick hand, None = not seen"""

    def __init__(self):
        self.markers = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
        self.view, self.last = None, None
        self.learn_again()

    def learn_again(self):
        self.state, self.done, self.hint = "EMPTY", 0.0, ""
        self.hands, self.rest, self.found, self.speed = [None, None], [None, None], [None, None], [(0.0, 0.0), (0.0, 0.0)]
        self.begin, self.since, self.keep, self.t = None, None, [], [None, None]
        self.ref, self.noise, self.gain, self.table, self.mine, self.late, self.rare, self.count = None, 2.0, np.ones(3), [None, None], [None, None], [None, None], None, 0
        self.head, self.near = None, 1.0                 # the face: x, y, radius (pixels of the small picture), how sure; and how much bigger it is than it was learned
        self.ways, self.sure, self.wait = ["hand", "hand"], 0.0, 0.0

    # ---------------------------------------------------------------- every picture

    def see(self, img, t):
        """img: as it comes from the camera, not mirrored. t: when it was taken (s). Returns False when it is the same picture again (a camera that hangs), then nothing has changed"""
        few = img[::16, ::16].copy()
        if self.last is not None and few.shape == self.last.shape and np.array_equal(few, self.last):
            return False
        self.last, self.view = few, cv2.flip(img, 1)
        self.high = img.shape[0] / img.shape[1]
        small = cv2.blur(cv2.resize(self.view, (WIDE, int(round(WIDE * self.high))), interpolation=cv2.INTER_AREA), (3, 3))
        cards = self.find_markers(img) if self.state != "FOLLOW" or "marker" in self.ways else [None, None]
        self.begin = t if self.begin is None else self.begin
        if t >= self.wait:                               # else the person is still reading what went wrong
            (self.look_empty if self.state == "EMPTY" else self.look_hold if self.state == "HOLD" else self.follow)(small, cards, t)
        return True

    def find_markers(self, img):
        """The markers in the picture as places. They cannot be read in a mirrored picture"""
        corners, ids, _ = self.markers.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        out, w = [None, None], img.shape[1]
        for q, i in zip(corners, [] if ids is None else ids.ravel()):
            if i in MARKERS:
                q = q.reshape(4, 2)
                sides = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
                side = max(sides[0] + sides[2], sides[1] + sides[3]) / 2      # a card that is turned a little gets narrow, but not in both directions
                out[MARKERS.index(i)] = Place(1.0 - float(q[:, 0].mean()) / w, float(q[:, 1].mean()) / w, MARKER_R * float(side) / w, "marker")
        return out

    # ---------------------------------------------------------------- the head

    def find_head(self):
        """The face in the picture without hands. The person put it into the oval. When a spot with the colours of the hands is there and as big as a face, its exact place and size count.
        In a real room hair, coat and shadows often have these colours too: then it is the oval"""
        ref, spot = self.ref.astype(np.uint8), None
        mask = np.zeros(ref.shape[:2], np.uint8)
        for q, way in zip(self.mine, self.ways):
            if way == "hand" and q is not None:          # the colours that make up 9/10 of a hand
                order = np.sort(q)[::-1]
                mask |= (q[bins(ref)] >= max(order[np.searchsorted(np.cumsum(order), 0.9 * order.sum())], 1e-6)).astype(np.uint8)
        mask = cv2.copyMakeBorder(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        cv2.drawContours(mask, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)       # eyes, mouth and beard are face too
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))[1:-1, 1:-1]      # thin lines are no face
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
            i, r = x + w / 2, w / 2
            j = y + min(h / 2, 1.1 * r)                  # below that is the neck
            if HEAD[0] < r / WIDE < HEAD[1] and 0.7 * w < h < 2.2 * w and math.hypot(i / WIDE - OVAL[0], j / WIDE - OVAL[1]) < OVAL_NEAR and (spot is None or r > spot[2]):
                spot = i, j, r
        self.take_head(ref, *(spot or [q * WIDE for q in OVAL]))

    def take_head(self, ref, i, j, r):
        """From now on this is the face: a grey picture from the hair to the chin"""
        x0, y0, x1, y1 = max(int(i - 1.25 * r), 0), max(int(j - 1.7 * r), 0), min(int(i + 1.25 * r), WIDE), min(int(j + 1.5 * r), ref.shape[0])
        self.face = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
        self.late_face, self.face_at = self.face.copy(), ((i - x0) / (x1 - x0), (j - y0) / (y1 - y0))
        self.face_y = float(j)
        self.face_r, self.head, self.near = r, (float(i), float(j), float(r), 1.0), 1.0

    def match(self, grey, face, x, y, way, sizes):
        """Where near (x, y) does the picture look most like this face? (how alike, left, top, wide, high, size)"""
        best, high, wide = None, *self.face.shape
        for size in sizes:
            q = cv2.resize(face, (max(int(wide * size), 8), max(int(high * size), 8)), interpolation=cv2.INTER_AREA)
            h, w = q.shape
            left, top, m = x - self.face_at[0] * w, y - self.face_at[1] * h, w // 2      # the head may be half outside the picture
            a, b = int(max(left - way, -m)), int(max(top - way, -m))
            c, d = int(min(left + way, grey.shape[1] + m - w)) + w + 1, int(min(top + way, self.face_y + HEAD_DOWN * WIDE - self.face_at[1] * h)) + h + 1
            if c - a <= w or d - b <= h:
                continue
            part = cv2.copyMakeBorder(grey[max(b, 0):d, max(a, 0):c], max(-b, 0), max(d - grey.shape[0], 0), max(-a, 0), max(c - grey.shape[1], 0), cv2.BORDER_REPLICATE)
            _, like, _, at = cv2.minMaxLoc(cv2.matchTemplate(part, q, cv2.TM_CCOEFF_NORMED))
            if best is None or like > best[0]:
                best = like, a + at[0], b + at[1], w, h, size
        return best

    def follow_head(self, now):
        """Where is the head now? First what it looked like when the hands were learned, then what it looked like just now, in three sizes, near the last place. Lost: the first face, in the whole picture"""
        if self.head is None:
            return
        grey, (x, y, r, sure) = cv2.cvtColor(now, cv2.COLOR_BGR2GRAY), self.head
        sizes = [min(max(self.near * k, HEAD_FAR[0]), HEAD_FAR[1]) for k in (0.94, 1.0, 1.06)]
        if sure < HEAD_LOST and self.count % 4 == 0:     # four times rarer, because it takes four times as long
            best = self.match(grey, self.face, WIDE / 2, OVAL[1] * WIDE, 0.4 * WIDE, (0.95, 1.1, 1.3))
            late = None
        else:
            best, late = (self.match(grey, face, x, y, HEAD_WAY * WIDE, sizes) for face in (self.face, self.late_face))
        first = best[0] if best else 0.0
        if late and late[0] > first + 0.03:              # when both fit the same, the first one counts
            best = late
        if best is None or best[0] < HEAD_AT or first < HEAD_FIRST:      # the last seconds alone do not count: so it cannot wander off to a shirt
            self.head = x, y, r, 0.93 * sure             # not sure: the last place still counts
            return
        like, left, top, w, h, size = best
        self.near += 0.4 * (size - self.near)
        self.head = left + self.face_at[0] * w, top + self.face_at[1] * h, self.face_r * self.near, 1.0
        a, b = max(left, 0), max(top, 0)
        if like > 0.7 and left >= 0 and top >= 0 and grey[b:b + h, a:a + w].shape == (h, w):      # it turns and laughs: a little of it is learned all the time
            q = cv2.resize(grey[b:b + h, a:a + w], self.face.shape[::-1], interpolation=cv2.INTER_AREA)
            self.late_face = cv2.addWeighted(self.late_face, 0.85, q, 0.15, 0)

    def no_head(self, new):
        """What lies in the face or the neck is never a hand"""
        if self.head is not None:
            x, y, r, _ = self.head
            cv2.ellipse(new, (int(x), int(y + 0.35 * r)), (int(1.15 * r), int(1.75 * r)), 0, 0, 360, -12.0, -1)
        return new

    # ---------------------------------------------------------------- 1. without hands

    def look_empty(self, small, cards, t):
        self.hint = "FACE INTO THE OVAL, BOTH HANDS DOWN"
        self.keep = [q for q in self.keep if t - q[0] < EMPTY_S] + [(t, small)]
        a, b = (cv2.resize(q, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32) + 6 for q in (self.keep[0][1], small))
        moves = self.near_circles(np.abs(a - b * np.median(a / b, (0, 1))).max(2)) > CALM                      # a camera that gets brighter as a whole does no harm
        if t - self.begin < FIRST_S or (moves or min(rim(small, *at) for at in CIRCLES) > HANDS_UP) and t - self.begin < 8.0:
            self.keep, self.done = self.keep[-1:], 0.0   # not longer than 8 s: perhaps two round things hang on the wall there
            return
        self.done = min((t - self.keep[0][0]) / (0.93 * EMPTY_S), 1.0)
        if self.done >= 1.0:
            q = np.stack([k[1] for k in self.keep]).astype(np.float32)
            self.ref, self.noise = q.mean(0), float(np.sqrt(np.median(q.var(0)))) if len(q) > 3 else 2.0
            self.remember()
            self.start_hold()

    def remember(self):
        """The empty picture, smaller, and moved a little to every side: a head that sways is nothing new"""
        q = cv2.resize(self.ref.astype(np.uint8), None, fx=1 / PART, fy=1 / PART, interpolation=cv2.INTER_AREA)
        h, w = q.shape[:2]
        q = cv2.copyMakeBorder(q, SWAY, SWAY, SWAY, SWAY, cv2.BORDER_REPLICATE)
        self.moved = [q[j:j + h, i:i + w].copy() for j in range(2 * SWAY + 1) for i in range(2 * SWAY + 1)]

    def near_circles(self, field):
        """The biggest value of a rough field (18 x 32) in the two circles"""
        x, y = (np.arange(32) + 0.5) / 32, (np.arange(18) + 0.5) / 18 * self.high
        return max(float(field[np.hypot(x[None, :] - a, y[:, None] - b) < NEAR].max()) for a, b in CIRCLES)

    # ---------------------------------------------------------------- 2. learn the hands

    def start_hold(self):
        self.state, self.done, self.keep, self.since = "HOLD", 0.0, [], None

    def look_hold(self, small, cards, t):
        """Both circles must be covered by something new that stands still"""
        now = self.normal(small)
        new = self.differs(now) > -1.0
        x, y = np.arange(WIDE)[None, :] / WIDE, np.arange(small.shape[0])[:, None] / WIDE
        full, middle = [], []
        for i, (a, b) in enumerate(CIRCLES):
            far = np.hypot(x - a, y - b)
            card = cards[i] or next((q[3][i] for q in reversed(self.keep) if q[3][i] and t - q[0] < 0.5), None)      # a marker is not read in every picture
            if card:
                full.append(math.hypot(card.x - a, card.y - b) < NEAR)
                middle += [card.x, card.y]
            else:
                spot = far < SPOT                        # what is new here and has the colour of the middle of the circle: where is its middle? Somebody who walks behind has other colours
                color = np.median(now[spot], 0)
                q = new & (far < 0.1) & (cv2.transform(cv2.absdiff(now, np.full_like(now, color.astype(np.uint8))), np.float32([[1, 1, 1]])) < 75 + 6 * self.noise)
                full.append(float(new[spot].mean()) > 0.8)
                middle += [float((q * x).sum() / max(q.sum(), 1)), float((q * y).sum() / max(q.sum(), 1))]
        self.keep = [q for q in self.keep if t - q[0] < HOLD_S + 0.1] + [(t, now, np.array(middle), cards)]
        old = next((q for q in reversed(self.keep) if t - q[0] > 0.25), self.keep[0])
        calm = float(np.abs(old[2] - self.keep[-1][2]).max()) < STILL
        if not all(full) or not calm:
            self.since, self.done = None, 0.0
            self.hint = "HOLD STILL" if all(full) else "BOTH FISTS INTO THE CIRCLES" if not any(full) else "THE LEFT CIRCLE IS EMPTY" if not full[0] else "THE RIGHT CIRCLE IS EMPTY"
            return
        self.since = t if self.since is None else self.since
        self.done, self.hint = min((t - self.since) / HOLD_S, 1.0), "HOLD STILL"
        if self.done >= 1.0:
            why = self.learn([q for q in self.keep if q[0] >= self.since])
            if why == WERE_THERE:                        # then the picture "without hands" is wrong
                self.learn_again()
            if why:
                self.keep, self.since, self.done, self.hint, self.wait = [], None, 0.0, why, t + READ_S
            else:
                self.state, self.done, self.hint = "FOLLOW", 0.0, ""

    def learn(self, keep):
        """The colours of the two hands, from the pictures of the last 2 s. Returns "" or what is wrong"""
        few = keep[::max(len(keep) // 12, 1)]
        new = [self.differs(q[1]) for q in few]
        shape = few[0][1].shape[:2]
        x, y = np.arange(WIDE)[None, :], np.arange(shape[0])[:, None]
        self.ways = ["marker" if sum(q[3][i] is not None for q in keep) > 0.6 * len(keep) else "hand" for i in (0, 1)]
        if any(way == "hand" and rim(self.ref, *at) > 1.5 * rim(few[-1][1], *at) for way, at in zip(self.ways, few[-1][2].reshape(2, 2))):
            return WERE_THERE                            # something was here in the picture without hands, and now it is gone
        spots = [np.hypot(x - a * WIDE, y - b * WIDE) < 0.8 * SPOT * WIDE for a, b in CIRCLES]
        rest, self.sure = [None, None], 1.0
        for turn in range(2):                            # first from the middle of the circle, then from the whole fist that was found with it
            away = np.ones(shape, bool)
            for i, (a, b) in enumerate(CIRCLES):
                away &= np.hypot(x - a * WIDE, y - b * WIDE) > 0.1 * WIDE if rest[i] is None else np.hypot(x - rest[i][0], y - rest[i][1]) > 1.25 * rest[i][2]
            other = np.concatenate([q[1][away] for q in few])
            if turn:                                     # a bare arm has the colour of the hand: it must not teach that this colour is "something else". A face that was there before may
                like = np.maximum(*(self.table[i][bins(other)] if self.ways[i] == "hand" else np.full(len(other), -9.0, np.float32) for i in (0, 1)))
                fresh = np.concatenate([q[away] for q in new])
                other = other[~((like > PRIOR) & (fresh > 0))]
            rare = cube(other, (0.93, 1.0, 1.08))
            for i in (0, 1):
                if self.ways[i] == "marker":
                    continue
                self.mine[i], self.rare = cube(np.concatenate([q[1][spots[i]] for q in few]), LIGHTS), rare
                self.table[i] = weigh(self.mine[i], rare)
                a, b = CIRCLES[i]
                E = [self.evidence(q[1], n, i) for q, n in list(zip(few, new))[-5:]]
                got = [q for q in (fist(e, a * WIDE, b * WIDE, 0.052 * WIDE, 1.6) for e in E) if q]
                if len(got) < 4:
                    return "I CANNOT TELL YOUR HANDS FROM THE REST: more light, another shirt, or the markers"
                rest[i] = tuple(np.median(np.array(got), 0))
                spots[i] = np.hypot(x - rest[i][0], y - rest[i][1]) < 0.8 * rest[i][2]
                if turn:                                 # how well do hand and surroundings differ?
                    ring = np.hypot(x - rest[i][0], y - rest[i][1])
                    top = y < rest[i][1] + 0.3 * rest[i][2]                          # below is the arm
                    self.sure = min(self.sure, float(np.mean([(e[ring < 0.7 * rest[i][2]] > 0).mean() - (e[(ring > 1.5 * rest[i][2]) & (ring < 2.3 * rest[i][2]) & top] > 0).mean() for e in E])))
        for i in (0, 1):
            if self.ways[i] == "marker":
                q = np.median(np.array([k[3][i][:3] for k in keep if k[3][i] is not None]), 0)
                self.rest[i] = Place(*map(float, q), "marker")
            else:
                self.rest[i] = Place(rest[i][0] / WIDE, rest[i][1] / WIDE, rest[i][2] / WIDE, "hand")
            if self.rest[i].r < SMALL:
                return "TOO FAR AWAY: come closer to the camera"
            if self.rest[i].r > BIG:
                return "TOO CLOSE: move back a little"
            if math.hypot(self.rest[i].x - CIRCLES[i][0], self.rest[i].y - CIRCLES[i][1]) > NEAR:
                return "PUT THE FISTS INTO THE MIDDLE OF THE CIRCLES"
        if self.sure < 0.5 and "hand" in self.ways:
            return "YOUR HANDS LOOK LIKE WHAT IS BEHIND THEM: more light, another shirt, or the markers"
        self.find_head()
        self.hands, self.t = list(self.rest), [keep[-1][0]] * 2
        self.speed = [(0.0, 0.0), (0.0, 0.0)]
        return ""

    # ---------------------------------------------------------------- 3. follow them

    def normal(self, small):
        """The picture in the light in which the empty picture was taken: a camera changes brightness and white by itself"""
        a, b = small[4::8, 4::8].reshape(-1, 3).astype(np.float32), self.ref[4::8, 4::8].reshape(-1, 3)
        ok = (a.max(1) < 250) & (b.max(1) < 250)
        if ok.sum() > 50:
            q = np.clip(np.median((b[ok] + 6) / (a[ok] + 6), axis=0), 0.5, 2.0)
            self.gain = 0.7 * self.gain + 0.3 * q
        steps = np.arange(256, dtype=np.float32)[:, None]
        return cv2.LUT(small, np.clip(steps * self.gain[None, :], 0, 255).astype(np.uint8)[:, None, :].reshape(1, 256, 3))

    def differs(self, now):
        """How much speaks for "this is new here": from -2 (the empty picture has this colour here or close by) to +0.7"""
        q, d = cv2.resize(now, (self.moved[0].shape[1], self.moved[0].shape[0]), interpolation=cv2.INTER_AREA), None
        for old in self.moved:
            e = cv2.transform(cv2.absdiff(q, old), np.float32([[0.5, 0.5, 0.5]]))
            d = e if d is None else cv2.min(d, e)
        d = cv2.resize(d.astype(np.float32), (now.shape[1], now.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip((d - 1.5 * self.noise - 1) / 12.0, 0, 1) * 2.7 - 2.0

    def evidence(self, now, new, i, cut=(slice(None), slice(None))):
        """The map for one hand: above 0 = hand. new: from differs()"""
        E = self.table[i][bins(now[cut])] + new[cut] - PRIOR
        return cv2.GaussianBlur(cv2.morphologyEx(E, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), (0, 0), 1.3)

    def search(self, now, new, i, x, y, r, reach):
        """The fist of hand i near a place, in pixels. Only this part of the picture is looked at"""
        m = int((reach + 2.6) * r)
        x0, y0 = max(int(x) - m, 0), max(int(y) - m, 0)
        cut = slice(y0, int(y) + m), slice(x0, int(x) + m)
        if now[cut].shape[0] < 12 or now[cut].shape[1] < 12:
            return None
        q = fist(self.evidence(now, new, i, cut), x - x0, y - y0, r, reach)
        return q and (q[0] + x0, q[1] + y0, *q[2:])

    def follow(self, small, cards, t):
        now = self.normal(small) if "hand" in self.ways else None
        new = self.differs(now) if "hand" in self.ways else None
        if now is not None:
            self.follow_head(now)
            new = self.no_head(new)
        found = [None, None]
        for i in (0, 1):
            old, rest = self.hands[i], self.rest[i]
            lost = t - self.t[i]
            if self.ways[i] == "marker":
                found[i] = cards[i]
            else:
                at = old or rest
                dt = min(lost, 0.1)
                x, y = at.x + self.speed[i][0] * dt, at.y + self.speed[i][1] * dt
                q = self.search(now, new, i, x * WIDE, y * WIDE, at.r * WIDE * (1.0 if old else self.near), min(1.6 + 6 * lost, 3.0) if old else min(1.6 + 3 * lost, AGAIN))
                if q and not old and (q[0] / WIDE > (self.rest[0].x + self.rest[1].x) / 2) != (i == 1):
                    q = None                             # that is the other hand's side
                if q and q[3] > 0.55 and SIZES[i][0] * rest.r < q[2] / WIDE / self.near < SIZES[i][1] * rest.r and (not old or 0.7 < q[2] / WIDE / old.r < 1.4):
                    found[i] = Place(q[0] / WIDE, q[1] / WIDE, q[2] / WIDE, "hand")
        found = [q if q and self.at_its_place(q, rest, i) else None for i, (q, rest) in enumerate(zip(found, self.rest))]
        if None not in found and math.hypot(found[0].x - found[1].x, found[0].y - found[1].y) < 0.8 * (found[0].r + found[1].r):
            found = [None, None]                         # both have the same hand
        self.count += 1
        for i in (0, 1):
            if found[i]:
                if self.ways[i] == "hand" and self.count % 8 == 4 * i and found[i].r > 0.8 * self.rest[i].r:
                    self.learn_more(now, i, found[i])
                if self.hands[i] and t > self.t[i]:
                    k = 0.5 / (t - self.t[i])
                    self.speed[i] = tuple(0.5 * v + k * (b - a) for v, a, b in zip(self.speed[i], self.hands[i], found[i]))
                self.hands[i], self.t[i] = found[i], t
            elif t - self.t[i] > 0.3:                    # gone: it is searched for around the place where it was learned, further and further
                self.hands[i], self.speed[i] = None, (0.0, 0.0)
        self.found = found

    def at_its_place(self, q, rest, i):
        """A hand that is lifted or lowered by more than 16 cm has let go of the wheel or the stick, even when it can still be seen. On its way to the head already at 10 cm"""
        if q.x > SIDE[0] if i == 0 else q.x < SIDE[1]:
            return False
        lifted = (q.y - self.high / 2) / q.r - (rest.y - self.high / 2) / rest.r
        inward = ((q.x - 0.5) / q.r - (rest.x - 0.5) / rest.r) * (1 if rest.x < 0.5 else -1)
        up, down = (max(LIFT, BOXES[0] / q.r), max(FAR_UP, BOXES[1] / q.r)) if i else (LIFT, FAR_UP)
        return abs(lifted) < (up if lifted < 0 and inward > INWARD else down) and math.hypot(q.x - rest.x, q.y - rest.y) < REACH

    def learn_more(self, now, i, at):
        """The light changes, and the colours of the hand with it: 1/3 of what it knows comes from the last seconds. The other 2/3 always stay as they were learned"""
        x, y, r = at.x * WIDE, at.y * WIDE, 0.6 * at.r * WIDE
        q = now[max(int(y - r), 0):int(y + r) + 1, max(int(x - r), 0):int(x + r) + 1]
        far = np.hypot(np.arange(q.shape[1])[None, :] - q.shape[1] / 2, np.arange(q.shape[0])[:, None] - q.shape[0] / 2)
        new = cube(q[far < r], LIGHTS)
        self.late[i] = new if self.late[i] is None else 0.8 * self.late[i] + 0.2 * new
        self.table[i] = weigh(0.67 * self.mine[i] + 0.33 * self.late[i], self.rare)
