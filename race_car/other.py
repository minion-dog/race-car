"""Sees another car, or anything else that stands on our road, in the picture of our own camera.
    others = Others();  things = others.look(img, t, floor, known);  img = others.hide(img, things)
How: the picture is unrolled, so that a column is one direction and a row is one height of the line of sight. In it everything that stands is upright: from the place where it
touches the floor it covers the paper in its column up to the horizon. Lines and dashes lie flat: behind them the paper goes on. So for each direction we look how far the
paper goes. Where it ends much earlier than on both sides next to it, and on our own road, there a thing stands."""
import math
import os
import cv2
import numpy as np

COLUMN = math.radians(0.6)                                    # one column of the unrolled picture
ROW = 1.0 / 290.0                                             # one row of it: one pixel in the middle of the camera picture
UP, DOWN, SIDE = 4, 175, 94                                   # rows above and below the horizon, columns to each side
AHEAD = 3.0                                                   # the lens is so far in front of the rear axle (cm)
DARK = 0.67                                                   # less than this part of the paper's light, in any colour: ink, or the dark foot of a thing
ODD = 0.86, 1.18                                              # outside of this, in any colour: it does not look like paper
TALL, LOW = 0.68, 0.36                                        # as part of the height of our lens: 2.3 cm for a thing, 1.2 cm at its sides
SLIM, BROAD, LONG = 1.5, 10.0, 16.0                           # cm: a thing is not narrower and not broader; what we see of its foot is not longer
FAR = 50.0                                                    # cm: further away a line on the board is too thin to say on which side of it a thing stands
EDGE = 32.0                                                   # cm: so near a thing may stand right at the edge of the board
TWICE, NEAR_CM = 2, 17.0                                      # when another car was met a moment ago: seen so often is enough, so near before our rear axle (cm)
WINDOW, NEEDED, KEEP = 5, 3, 0.35                             # seen in 3 of 5 pictures; kept for 0.35 s when it is not seen
FOUR, LEGS_S = 4, 0.45                                        # a slim body with two legs is a person after so many looks in so many seconds: a line that ends right below the shoe of somebody behind the board looks like that, too, but only once or twice
BACK, LATER = 1.5, 8.0                                        # a thing that was sure and is seen again within so many seconds (in a tight bend it is beside the picture for a while) is sure after two pictures; the second: as long as the program knows that it is there
SIGHT = 0.5                                                   # so well (lane.quality) must we see our own road before we look for things on it
STRIP, STRIP_CM, OURS = 5.0, 30.0, 2.4                        # no road is known: half the width of the strip before our car that is looked at instead, how long it is; a thing that reaches so near to the middle of our way is in our way (cm)
VOTES = 3, 0.5                                                # a person: seen with legs so often, and at least so many times for every look that saw a car
LAMPS = 1.0, 10.0, 5.0                                        # the lamps of a car colour the paper around it: for so long (s) after it was seen there are no small things and no people so near to it (cm along the road, sideways)
INSIDE = 1.0                                                  # so far (cm) before both lines of our road the paper has to end in the second look: what ends at a line or beyond it is the floor beside the board


class View:
    """The unrolled picture for one lens"""
    def __init__(self, lens):
        self.lens = tuple(lens)
        f, w, cx, cy, p, roll, high, yaw = lens
        b, s = np.meshgrid((SIDE - np.arange(2 * SIDE + 1)) * COLUMN - yaw, (np.arange(UP + DOWN + 1) - UP) * ROW)
        x, y = np.cos(b), np.sin(b)
        z, down = x * math.cos(p) - s * math.sin(p), x * math.sin(p) + s * math.cos(p)
        flat = np.maximum(np.hypot(y, down), 1e-9)
        r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.5)) * f / w / flat
        u, v, c, q = -y * r, down * r, math.cos(roll), math.sin(roll)
        u, v = cx + c * u - q * v, cy + q * u + c * v
        self.top = max(int(v.min()) - 2, 0)
        self.seen = ((u >= 0) & (u <= 639) & (v >= 0) & (v <= 359)).astype(np.uint8)
        self.last = np.where(self.seen[UP:].any(0), DOWN - np.argmax(self.seen[::-1], 0), 0)        # the lowest row that the camera still sees
        self.maps = cv2.convertMaps(u.astype(np.float32), (v - self.top).astype(np.float32), cv2.CV_16SC2)
        self.high = high

    def unroll(self, img):
        return cv2.remap(img[self.top:], self.maps[0], self.maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


Q = np.arange(DOWN + 1)                                       # row below the horizon; the floor there is high / (Q * ROW) away
BEAR = (SIDE - np.arange(2 * SIDE + 1)) * COLUMN              # direction of each column, + = left
XS, YS = np.linspace(1, -1, 2 * SIDE + 1), (np.arange(UP + DOWN + 1) - UP) / DOWN
XB, YB = np.stack([XS ** 0, XS, XS * XS]), np.stack([YS ** 0, YS, YS * YS], 1)
TERMS = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]      # powers of row and column: the light on the paper changes slowly
BASIS = np.stack([YB[::6, i][:, None] * XB[j][None, ::4] for i, j in TERMS], 2).astype(np.float32)           # at the cells that are looked at: every 6th row, every 4th column
WHITE = np.full((UP + DOWN + 1, 2 * SIDE + 1, 3), 255, np.uint8)


def windows(part, least, share):
    """For each row as the foot of a thing: the row where the window above it begins, and how many dark cells it needs"""
    n = np.maximum(np.round(Q * part), least).astype(int)
    return np.maximum(UP + Q - n + 1, 0), np.ceil(np.minimum(n, UP + Q + 1) * share)[:, None]


FULL, FOOT, SHORT = windows(TALL, 6, 0.65), windows(0.20, 3, 0.70), windows(LOW, 4, 0.65)
SIZES = [(w, np.ones((1, w), np.uint8)) for w in (3, 5, 7, 9, 13, 17, 25, 35, 49, 69, 97, 137, 187)]


class Others:
    def __init__(self):
        self.view, self.paper, self.sure, self.tracks, self.raw, self.why = None, None, False, [], [], []
        self.expected = True                                                                       # a thing may be cut by the edge of the picture: behind a tight turn it is seen like that first
        self.small, self.clear = None, False                                                       # the eyes for small things and people; clear: in this picture there was paper enough to compare with
        if os.environ.get("RACE_SMALL") == "1":                                                    # only when the program was started for that
            from small import Small                                                                # here and not above: small.py takes its tools from this file
            self.small = Small()
        self.met = False                                                                           # another car was seen a moment ago: it is somewhere on this road (rival.py says so)

    def look(self, img, t, floor, known, strip=None):
        """The things on our road that are sure by now: [dict(ahead, left, right, sure, box, ...)]. floor = the numbers of the lens (lane.LENS), known = near_road(...) or None; strip = straight_on(...): there it looks too when nothing was found on the road"""
        v = self.view
        if v is None or max(abs(a - b) for a, b in zip(v.lens[4:], floor[4:])) > 0.0012:
            v = self.view = View(floor)
        self.sure = any(k["sure"] and not k["away"] and t - k["t"] < KEEP for k in self.tracks)                      # was something there just now?
        ready = known is not None and (known.get("sight", 1.0) > SIGHT or self.sure)               # in a hand or beside the board there is no road on which anything could stand
        self.clear = False
        self.raw = self.find(v, img, known) if ready else []
        if self.clear and self.small is not None:
            self.raw = self.with_small(self.raw, self.small.find(self, v, known))
        if strip is not None and not self.raw:
            self.raw = [z for z in self.find(v, img, strip) if z["left"] > -OURS and z["right"] < OURS]
            known = strip if self.raw or known is None else known
        return self.follow(t, known)

    @staticmethod
    def with_small(found, small):
        """Cars and other broad things (found), and what small.py sees. In the same direction it is the same thing: a person if it has legs, else what it was"""
        same = lambda a, b: min(a["columns"][1], b["columns"][1]) >= max(a["columns"][0], b["columns"][0])
        people = [z for z in small if z["kind"] == "human"]
        return [dict(z, kind="human") if any(same(z, p) and p["legs"] == 2 for p in people) else z for z in found] + [z for z in small if not any(same(z, k) for k in found) and (z in people or not any(same(z, p) for p in people))]

    @staticmethod
    def kind(votes):
        """What all looks at it say"""
        car, small, human = (votes.get(k, 0) for k in ("car", "object", "human"))
        return "human" if human >= VOTES[0] and human > VOTES[1] * car else "object" if small > car else "car"

    def enough(self, k, z, t):
        """Is it there for sure after this look?"""
        if z.get("legs") == 2:
            k["two"] = [q for q in k["two"] if t - q < LEGS_S] + [t]
        if z.get("legs") and "car" not in k["votes"] and "object" not in k["votes"]:               # nothing but legs so far
            return len(k["two"]) >= FOUR
        return sum(k["seen"]) >= (TWICE if self.met and z["ahead"] < NEAR_CM else NEEDED)

    def find(self, v, img, known):
        flat = v.unroll(img)
        paper = light(flat, road_cells(v, known))
        if paper is None and self.sure:                                                            # a car close before us covers nearly all of the road: the light is still the same
            paper = self.paper
        if paper is None:
            return []
        dark = cv2.bitwise_not(cv2.inRange(flat, cv2.convertScaleAbs(paper, alpha=DARK), WHITE)) & v.seen          # 1 where at least one colour is too dark for paper
        odd = cv2.bitwise_not(cv2.inRange(flat, cv2.convertScaleAbs(paper, alpha=ODD[0]), cv2.convertScaleAbs(paper, alpha=ODD[1]))) & v.seen      # 1 where it does not look like paper: a white car has a dark foot, but only a slightly other colour
        self.dark, self.odd, self.flat, self.paper, self.thin, self.why, self.clear = dark, odd, flat, paper, None, [], True
        end, before = columns(dark)                                                                # for each column: how many dark cells above this row
        foot = dark[UP:] > 0
        foot = foot & (end - before[FOOT[0]] >= FOOT[1])
        end2, before2 = columns(odd)
        tall = foot & (end2 - before2[FULL[0]] >= FULL[1])
        tall[:9] = False
        q = np.where(tall.any(0), DOWN - np.argmax(tall[::-1], 0), 8).astype(np.uint8)             # how far down the paper is covered in each direction
        q = without_lines(q, tall, v.high)
        short = (dark[UP:] > 0) & (end2 - before2[SHORT[0]] >= SHORT[1])
        found = self.standing(v, q, short, known)
        R = v.high / (q.astype(float) * ROW); inside = on_road(np.stack([R * np.cos(BEAR) + AHEAD, R * np.sin(BEAR)], 1), known, -INSIDE - 1.2 * R * R * ROW / v.high)[2]
        if (q[inside] > 8).any():                                                                  # the second look: a car near the outer line hides it, and is one piece with the floor beside the board
            taken = [z["columns"] for z in found]
            found += [z for z in self.standing(v, np.where(inside, q, 8).astype(np.uint8), short, known) if not any(z["columns"][0] <= b and a <= z["columns"][1] for a, b in taken)]
        return found

    def standing(self, v, q, short, known):
        """The things where the paper ends (q = its last row in each direction) much earlier than on both sides"""
        behind = without_peaks(q, BROAD + 0.5, v.high, self.expected or self.sure).astype(float); q = q.astype(float)
        away = v.high / (q * ROW); more = v.high / (behind * ROW) - away                             # so much earlier (cm) ends the paper here than on both sides
        on = np.flatnonzero(np.diff(np.concatenate([[0], (more > jump(away)) & (away < min(known["known"] + 4, FAR)), [0]])))
        return [z for z in (self.thing(v, int(a), int(b) - 1, q, short, known) for a, b in on.reshape(-1, 2)) if z is not None]

    def thing(self, v, a, b, q, short, known):
        """Columns a..b, where the paper ends earlier than beside them: is it a thing on our road?"""
        first, last = a, b
        for _ in range(3):
            a, b, foot = core(first, last, q, v.high)
            near = v.high / (foot.max() * ROW); wide = near * (b - a + 1) * COLUMN
            beside = max(q[a - 1] if a > first else 0, q[b + 1] if b < last else 0)
            if wide >= SLIM or not beside:
                break
            q = q.copy(); q[a:b + 1] = beside                                                      # a narrow ray of its lamps on the floor before it: what stands behind the ray counts
        no = lambda why: self.why.append((why, a, b, round(near + AHEAD, 1)))                       # only for the tests: why it is no thing
        if not SLIM <= wide <= BROAD:
            return no("slim" if wide < SLIM else "broad")
        cut = (b > len(q) - 5) - (a < 4)                                                           # 1 = it goes on beyond the right edge of the picture, -1 = beyond the left one
        if cut and not self.expected and not any(k["sure"] for k in self.tracks):                  # so little of it is only believed when it was seen as a whole before
            return no("side")
        rows = dict(zip(range(a, b + 1), foot))
        for j, step in ((a, -1), (b, 1)):                                                         # its sides (up to 2.5 cm) are lower than its middle
            k, now, end = j + step, rows[j], j + step * int(2.5 / near / COLUMN + 1)
            while 0 <= k < len(q) and k != end:
                lo, hi = int(max(now * 0.97 - 1.2, 9)), int(min(now * 1.03 + 1.2, DOWN))
                hit = np.flatnonzero(short[lo:hi + 1, k])
                if not len(hit):
                    break
                now = rows[k] = float(lo + hit[-1]); k += step
        J = np.array(sorted(rows)); foot = np.array([rows[j] for j in J]); R = v.high / (foot * ROW)
        P = np.stack([R * np.cos(BEAR[J]) + AHEAD, R * np.sin(BEAR[J])], 1)
        if np.hypot(*(P.max(0) - P.min(0))) > LONG:
            return no("long")
        n = int(np.argmin(P[:, 0])); along, beside, inside = on_road(P, known, 1.2 * R * R * ROW / v.high - 1.0)
        if inside.mean() < 0.5 or along[n] > FAR:                                                  # across a bend we also see parts of our road that come much later
            return no("outside")
        m = len(J) // 4; body = self.odd[UP:UP + int(np.median(foot[m:len(J) - m])) + 1, J[m]:J[-m - 1] + 1].mean(1); k = len(body)
        if body.mean() < 0.87 or body[3 * k // 10:13 * k // 20].mean() < 0.76:                     # a car with its camera covers everything from its foot up to our horizon; behind something that is painted on the board the paper goes on
            return no("flat")
        if self.board_ends(J, foot, v):
            return no("floor")
        if not self.paper_goes_on(J, foot, v):
            return no("no paper")
        if self.line_before(J, foot, v, known):
            return no("line")
        z = dict(outline(P, v.lens), sure=0.5, along=float(along[n]), beside=float(np.median(beside)), cut=cut, columns=(int(J[0]), int(J[-1])), rows=[float(rows[j]) for j in J])
        if cut:
            if z["wide"] < 1.0:                                                                    # the edge of the board, seen at a slant
                return no("slim")
            x0, y0, x1, y1 = z["box"]; z["box"] = (x0, y0, 639, y1) if cut > 0 else (0, y0, x1, y1)
        return z

    def board_ends(self, J, foot, v):
        """Does the paper end before the thing, so that it stands on the floor behind the board? There the light drops (or the colour changes) from one row to the next, and stays so"""
        a, b = int(foot.max()) + 1, 72                                                            # nearer than 14 cm the board does not end while we drive on it
        if a > b - 14:
            return False
        tone = np.median(self.flat[UP + a:UP + b, J] / self.paper[UP + a:UP + b, J], 1)
        tone = np.minimum(tone / np.maximum(np.median(tone[6:26], 0), 0.05), 1.1)
        for n, end in ((3, 44 - a), (6, len(tone))):                                              # the lightest of some rows: a line that crosses here does not count. Far away a line is one row thick
            if end > 2 * n + 3:
                best = np.stack([tone[k:end - n + 1 + k] for k in range(n)]).max(0)
                if (best[:-n - 1] < 0.86 * best[n + 1:]).any():
                    return True
        return False

    def paper_goes_on(self, J, foot, v):
        """Left and right of a thing that stands on the board we see the same paper before and behind the line of its foot. Where the board ends, the floor behind it is darker or has another colour"""
        close, wide = [0.0], [0.0]
        for j, step, q in ((J[0], -1, foot[0]), (J[-1], 1, foot[-1])):
            r = v.high / (q * ROW)
            c = np.sort(j + step * np.arange(1, int(np.clip(3.0 / r / COLUMN, 7, 24))))              # 3 cm beside it: some of it is its shadow, some may be a line
            c = c[(c >= 0) & (c < self.flat.shape[1])]
            if len(c) < 5:                                                                         # the picture ends there: only the other side can tell
                close.append(0.0); continue
            far = max(int(min(v.high / ((r + 3.0) * ROW), q - 3)), 1); q = int(q); low = min(q + 7, int(v.last[c].min()) + 1)
            tone = lambda a, b: self.flat[UP + a:UP + b, c] / self.paper[UP + a:UP + b, c]
            before = np.percentile(tone(q + 1, low).reshape(-1, 3), 70, axis=0) if low > q + 3 else np.ones(3)                # very near nothing is to be seen before it
            same = tone(far, q) / before
            row = ((same > 0.86) & (same < 1.35)).all(2).mean(1) if before.min() >= 0.8 else np.zeros(1)
            close.append((row[-max(3, len(row) * 2 // 3):] >= 0.2).mean()); wide.append((row >= 0.3).mean())
        self.beside = [round(float(z), 2) for z in wide + close]
        if max(wide) < 0.75 or min(close[1:]) >= 0.33:
            return max(wide) >= 0.75
        return max(close) > 0.9 and r < EDGE and self.not_the_floor(J, foot, close[1] < close[2])

    def not_the_floor(self, J, foot, left):
        """On one side of it (left or right) the board ends: then it must have another colour than the floor that we see there behind the board"""
        a, b, n = UP + int(foot.min() * (1 - TALL)), UP + int(foot.min()), len(J) // 4
        c = np.arange(J[0] - 12, J[0] - 1) if left else np.arange(J[-1] + 2, J[-1] + 13)
        c = c[(c >= 0) & (c < self.flat.shape[1])]
        tone = lambda c: np.median(self.flat[a:b, c] / self.paper[a:b, c], (0, 1))
        body = tone(J[n:len(J) - n])
        return bool(np.abs(body - tone(c)).max() > 0.12 if len(c) > 3 else body.min() < 0.62)

    def line_before(self, J, foot, v, known):
        """Does the outer line of our road lie between us and the thing? Then it stands beside our road, not on it. (The inner line of a bend may lie there, when we look over it)"""
        if self.thin is None:
            grey = self.flat.max(2)
            self.thin = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8)) > 0.09 * self.paper.max(2)
        more = int(np.ceil(2.0 / (v.high / (foot.max() * ROW)) / COLUMN)); a, b = max(J[0] - more, 0), min(J[-1] + more, self.flat.shape[1] - 1)
        part = self.thin[UP:, a:b + 1].astype(np.uint8) & v.seen[UP:, a:b + 1]
        part[Q[:, None] < np.interp(np.arange(a, b + 1), J, foot)[None] + 2] = 0
        n, name, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
        m = len(J) // 2; c, s = math.cos(BEAR[J[m]]), math.sin(BEAR[J[m]]); r0, last = v.high / (foot[m] * ROW), 0.0
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_WIDTH] >= part.shape[1] - 2:                                   # not a dash or a stain, but a line that goes on to both sides
                row = np.flatnonzero((name[:, max(J[m] - a - 1, 0):J[m] - a + 2] == k).any(1))
                last = max(last, v.high / (row.min() * ROW)) if len(row) else last
        if not last:
            return False
        at = np.array([last * c + AHEAD, last * s]); i = int(((known["mid"] - at) ** 2).sum(1).argmin()); i = min(max(i, 1), len(known["mid"]) - 2)
        T = known["mid"][i + 1] - known["mid"][i - 1]; T = T / max(math.hypot(*T), 1e-6); e = at - known["mid"][i]
        across = T[0] * s - T[1] * c                                                               # our look goes to the left (+) or to the right side of the road
        edge = known["left"][i] if across > 0 else known["right"][i]
        there, limit = math.copysign(1.0, across) * (T[0] * e[1] - T[1] * e[0]), math.hypot(*(edge - known["mid"][i])) - 3.0 - 1.5 * last * last * ROW / v.high
        self.why.append(("a line", round(float(there), 1), round(float(limit), 1), round(last + AHEAD, 1)))
        return bool(there > limit and (r0 - last) * abs(across) < 6.0)

    def follow(self, t, known):
        """Only what is seen in several pictures at a place that fits is a thing; it is kept for a moment when it is not seen"""
        at, ring = (known.get("at", 0.0), known.get("ring")) if known else (0.0, None)
        less = (lambda d: math.remainder(d, ring)) if ring else (lambda d: d)                      # after each lap the way begins again at 0
        for z in self.raw:
            z["place"], z["spot"] = (at + z["along"], z["beside"]), road_point(known, z["along"])
        free = list(self.raw)
        for k in sorted(self.tracks, key=lambda k: -k["t"]):                                        # those that were seen last choose first
            dt = t - k["t"]; s, side = k["place"][0] + k["speed"] * dt, k["place"][1]
            fit = [z for z in free if (z.get("legs") != 1 or k["sure"] and k["kind"] == "human") and (k["sure"] or self.expected or not z["cut"]) and abs(less(z["place"][0] - s)) < 7 + 0.06 * z["ahead"] + min(40 * dt, 15) and abs(z["place"][1] - side) < 3.5 + 2 * abs(z["cut"]) + min(30 * dt, 5)]
            k["seen"] = (k["seen"] + [bool(fit)])[-WINDOW:]
            if fit:
                z = min(fit, key=lambda z: abs(less(z["place"][0] - s)) + (abs(z["place"][1] - side) if "kind" in z else 0.0))      # small things stand side by side
                z["place"] = s + less(z["place"][0] - s), z["place"][1]
                free.remove(z); k.update(t=t, place=z["place"], thing=z, away=dt > KEEP, sure=k["sure"] or self.enough(k, z, t), past=k["past"] if z["cut"] else (k["past"] + [(t, z["place"][0])])[-9:])
                k["speed"] = speed(k["past"])
                if z.get("legs") != 1:                                                              # from the side a person has one leg: that only says that somebody whom we know still stands there
                    k["votes"][z.get("kind", "car")] = k["votes"].get(z.get("kind", "car"), 0) + 1; k["kind"] = self.kind(k["votes"])
        long = LATER if self.met else BACK
        self.tracks = [k for k in self.tracks if t - k["t"] < (long if k["sure"] else KEEP) and (k["sure"] or sum(k["seen"]) > 0)] + [dict(t=t, place=z["place"], thing=z, seen=[True], sure=False, away=False, past=[(t, z["place"][0])], speed=0.0, votes={z.get("kind", "car"): 1}, two=[t] if z.get("legs") == 2 else [], kind="car" if z.get("kind", "car") != "object" else "object") for z in free if z.get("legs") != 1 and (self.expected or not z["cut"])]
        cars = [k["place"] for k in self.tracks if k["sure"] and k["kind"] == "car" and t - k["t"] < LAMPS[0]]
        if cars:
            self.tracks = [k for k in self.tracks if k["kind"] == "car" and "car" in k["votes"] or not any(abs(less(k["place"][0] - a)) < LAMPS[1] and abs(k["place"][1] - b) < LAMPS[2] for a, b in cars)]
        out = []
        for k in self.tracks if known else []:
            if k["sure"] and not k["away"] and t - k["t"] < KEEP:
                age = t - k["t"]; z = dict(k["thing"], sure=round(0.5 + 0.1 * sum(k["seen"]) - 0.3 * age / KEEP, 2), age=age, speed=k["speed"], kind=k["kind"])
                if age > 0:                                                                        # since it was seen we drove on and turned: where is it now?
                    z.update(moved_on(z, less(k["place"][0] + k["speed"] * age - at), known, self.view.lens))
                if z["ahead"] > AHEAD + 2:
                    out.append(z)
        return sorted(out, key=lambda z: z["ahead"])

    def hide(self, img, things):
        """The picture without the things: paper is painted over them, so that nobody takes their parts for dashes and lines. Without things the same picture comes back"""
        if not things:
            return img
        img = img.copy()
        for z in things:
            paint_over(img, z["box"], z.get("foot"))
        return img

    def whole(self, marks, things):
        """The marks of the dash finder on the picture from hide(), without those that touch a hidden thing: they are pieces of lines and dashes that go on behind it. mark = (u, v, pixels per cm, length in cm, ...)"""
        for z in things:
            x0, y0, x1, y1 = z["box"]; foot = z.get("foot")
            if foot is not None:
                x0, x1 = min(x0, foot[0].min()), max(x1, foot[0].max())
            def touches(m):
                wide, long = 0.5 * m[2] * m[3] + 5, 0.5 * m[3] * m[2] * m[2] / 352.0 + 5                  # half as wide, half as long in the picture, if it lies across or along our look
                low = y1 if foot is None else np.interp(m[0], foot[0], foot[1])
                return x0 - wide < m[0] < x1 + wide and y0 < m[1] < low + long
            marks = [m for m in marks if not touches(m)]
        return marks


def near_road(driver, turn, gone, half, ahead=110.0, step=2.0):
    """What the program knows of its road, in cm of our car as it stands in this picture: middle, left and right line every 2 cm, from 4 cm ahead. None when it knows no road.
    driver = RaceDriver before it has used this picture; turn (rad), gone (cm) = how the car moved since the last one; half = race_driver.HALF"""
    lane = driver.lane
    if driver.flip:                                                                                # white lines on a dark mat: tested without another car only, so nothing is looked for there
        return None
    x, y, th = (float(q) for q in lane.X[:3]); m = th + 0.5 * turn
    x, y, th, at = x + gone * math.cos(m), y + gone * math.sin(m), th + turn, lane.at + gone
    if lane.ring is not None and lane.fine is not None:
        known = min(ahead, 0.6 * lane.ring)
        (px, py, pt, _), _ = lane.path(-4.0, known, step, at=at); s = at + 4.0 + step * np.arange(len(px))
    elif lane.ring is None and driver.road is not None and not driver.road[0]["ring"]:
        q, _, known, _ = driver.road; known -= at - q["at"]                                         # the first lap: only the part that was already seen
        i = np.arange(max(int((at + 4.0 - q["s0"]) * 2), 0), min(int((at + max(known, 0.0) - q["s0"]) * 2) + 1, len(q["x"])), int(step * 2))
        if len(i) < 3:
            return None
        px, py, pt, s = q["x"][i], q["y"][i], q["th"][i], q["s0"] + 0.5 * i
    else:
        return None
    left, right = lane.width(s, half)
    c, n, out = math.cos(th), math.sin(th), []
    for d in (0.0, left, -right):
        a, b = px - np.sin(pt) * d - x, py + np.cos(pt) * d - y
        out.append(np.stack([c * a + n * b, c * b - n * a], 1).astype(np.float32))
    two = 2.0 if lane.ring is None and any(getattr(lane, "rows", ())) else 1.0                        # the first lap of a road with three lanes: about half of the dashes near us are those of the second row, and lane.quality counts them as strange
    return dict(mid=out[0], left=out[1], right=out[2], known=float(known), start=4.0, step=step, at=float(at), ring=lane.ring, sight=min(two * float(lane.quality), 1.0))


def straight_on(driver, turn, gone, step=2.0):
    """No road is known, perhaps because another car hides the dashes: the strip that our car drives over next, like the answer of near_road(). What stands there is in our way, whatever the road does"""
    if driver.flip:
        return None
    s = np.arange(4.0, STRIP_CM + 0.1, step); k = float(driver.lane.X[4]) if driver.lane.X[3] > 3.0 else 0.0; k = min(max(k, -0.08), 0.08) + 1e-6
    x, y, a = np.sin(k * s) / k, (1 - np.cos(k * s)) / k, k * s
    out = [np.stack([x - np.sin(a) * d, y + np.cos(a) * d], 1).astype(np.float32) for d in (0.0, STRIP, -STRIP)]
    return dict(mid=out[0], left=out[1], right=out[2], known=STRIP_CM, start=4.0, step=step, at=float(driver.lane.at + gone), ring=None, sight=1.0)


def outline(P, lens, high=6.0):
    """P = points of its foot from left to right (cm of the car) -> how near and how wide it is, its frame in the camera picture up to the top of its camera box (6 cm; a small thing: high), and its lower edge there"""
    x, y = P[:, 0] - AHEAD, P[:, 1]
    u, w = in_picture(np.concatenate([np.stack([x, y, np.full(len(P), h)], 1) for h in (0.0, high)]), lens)
    inside = lambda q, most: int(min(max(q, 0), most))
    box = inside(u.min() - 2, 639), inside(w.min(), 359), inside(u.max() + 2, 639), inside(w.max() + 2, 359)
    b, r = np.arctan2(y, x), np.hypot(x, y); more = 1.0 / r.min()                                    # 1 cm wider and a little nearer than it was seen: there its shadow lies
    b, r = np.concatenate([[b[0] + more], b, [b[-1] - more]]), np.concatenate([r[:1], r, r[-1:]]) - 0.4
    return dict(ahead=float(P[:, 0].min()), left=float(y.max()), right=float(y.min()), wide=float(np.ptp(y)), points=P, box=box, foot=in_picture(np.stack([r * np.cos(b), r * np.sin(b), np.zeros(len(b))], 1), lens))


def road_point(known, along):
    """The middle of our road so many cm ahead: place and direction in cm of the car"""
    M = known["mid"]; q = min(max((along - known.get("start", 4.0)) / known["step"], 0.0), len(M) - 1.001); i = int(q)
    d = M[i + 1] - M[i]
    return M[i] + (q - i) * d, math.atan2(d[1], d[0])


def moved_on(z, along, known, lens):
    """A thing that was seen a moment ago, as it stands now, so many cm along our road"""
    (A, a), (B, b) = z["spot"], road_point(known, along)
    c, s = math.cos(b - a), math.sin(b - a); e = z["points"] - A
    P = B + np.stack([c * e[:, 0] - s * e[:, 1], s * e[:, 0] + c * e[:, 1]], 1)
    return dict(outline(np.stack([np.maximum(P[:, 0], AHEAD + 1.0), P[:, 1]], 1), lens, z.get("tall", 6.0)), along=float(along))


def speed(past):
    """How fast it moves along the road (cm/s), from its last places"""
    n = len(past) // 2
    if n < 2:
        return 0.0
    a, b = np.mean(past[:n], 0), np.mean(past[-n:], 0)
    return float(min(max((b[1] - a[1]) / max(b[0] - a[0], 1e-3), 0.0), 100.0)) if b[0] - a[0] > 0.08 else 0.0


def paint_over(img, box, foot=None):
    """Empty board instead of a thing: the light left and right of it, without the lines and dashes there. foot = (u, v) of its lower edge: what lies before it stays as it is"""
    x0, y0, x1, y1 = box
    if foot is not None:
        x0, x1, y1 = min(x0, int(foot[0].min())), max(x1, int(foot[0].max())), max(y1, int(foot[1].max()))
    x0, x1, y1 = max(x0 - 2, 0), min(x1 + 2, 639), min(y1 + 2, 359)
    if x1 - x0 < 6 or y1 - y0 < 6:                                                                 # it is (almost) out of the picture
        return
    a, b = beside(img[y0:y1 + 1, max(x0 - 14, 0):x0], y0), beside(img[y0:y1 + 1, x1 + 1:x1 + 15], y0)
    if a is None and b is None:
        return
    a, b = (b if a is None else a), (a if b is None else b)
    part = img[y0:y1 + 1, x0:x1 + 1]; new = cv2.resize(np.stack([a, b], 1).astype(np.uint8), (part.shape[1], part.shape[0]))
    if foot is None:
        part[:] = new
    else:
        low = np.interp(np.arange(x0, x1 + 1), foot[0], foot[1]) + 1
        cv2.copyTo(new, (np.arange(y0, y1 + 1)[:, None] <= low[None]).astype(np.uint8), part)


def beside(strip, y0):
    """The colour of the empty board for each row of a strip of the picture: a line or a dash in it is darker than what lies above and below it, and gets filled"""
    if strip.shape[1] < 5:
        return None
    q = np.sort(strip, 1)[:, -max(strip.shape[1] // 4, 1)].astype(np.uint8)[None]                  # nearly the brightest of each row
    fine, wide = (cv2.morphologyEx(q, cv2.MORPH_CLOSE, np.ones((1, n), np.uint8))[0] for n in (9, 25))
    near = np.arange(y0, y0 + strip.shape[0])[:, None] > 245                                       # near us a line is thick in the picture
    return cv2.blur(np.where(near, wide, fine).astype(np.float32), (1, 5))


def columns(mask):
    """For each column and row: how many cells of the mask lie above and at this row, and how many above it (from the horizon down)"""
    C = cv2.integral(mask); C = C[:, 1:] - C[:, :-1]
    return C[UP + 1:], C


def jump(away):
    """So much further (cm) must the paper go beside a thing: 2 cm, and more than two rows of the picture"""
    return np.maximum(2.0, 2.2 * away * away * ROW / 3.38)


def core(a, b, q, high):
    """The part of columns a..b that is one thing: gaps between its wheels are closed, and from its nearest point outwards it ends where the profile jumps back -> first and last column, row of its foot"""
    p = q[a:b + 1]; p = np.minimum(np.maximum.accumulate(p), np.maximum.accumulate(p[::-1])[::-1])
    r, n = high / (p * ROW), int(p.argmax())
    apart = lambda z: np.maximum(4.5, 3 * z * z * ROW / high)                                      # inside one car it jumps less (its front lights shine far ahead)
    left, right = np.flatnonzero(r[:n] - r[1:n + 1] > apart(r[1:n + 1])), np.flatnonzero(r[n + 1:] - r[n:-1] > apart(r[n:-1]))
    i, k = int(left[-1]) + 1 if len(left) else 0, n + int(right[0]) if len(right) else len(p) - 1
    return a + i, a + k, p[i:k + 1]


def without_peaks(q, cm, high, open_sides=False):
    """The profile without its peaks that are narrower than so many cm at their distance. open_sides: beyond the edges of the picture the paper would go on, so a peak that touches an edge may be just as broad (else half as broad)"""
    out, fits = q, cm * q * (ROW / high / COLUMN)                                                  # cm in columns at the distance of each column
    for w, k in SIZES:
        if w > fits.max():
            break
        less = cv2.morphologyEx(q[None], cv2.MORPH_OPEN, k, borderType=cv2.BORDER_CONSTANT, borderValue=8) if open_sides else cv2.morphologyEx(q[None], cv2.MORPH_OPEN, k)
        out = np.where(w <= fits, np.minimum(out, less[0]), out)
    return out


def without_gaps(q, cm, high):
    out = q
    for w, k in SIZES[:6]:
        c = cv2.morphologyEx(q[None], cv2.MORPH_CLOSE, k)[0]
        out = np.where(w <= cm * c * (ROW / high / COLUMN), np.maximum(out, c), out)
    return out


def without_lines(q, tall, high):
    """A dash or a line that points at us is narrow and joins with what stands behind it: there the foot is looked for again, not nearer than beside it. Narrow gaps in a thing are closed"""
    for _ in range(2):
        low = without_peaks(q, 1.3, high)
        j = np.flatnonzero(q > low * 1.04 + 1)
        if len(j):
            t = tall[:, j] & (Q[:, None] <= low[j] * 1.04 + 1); q = q.copy()
            q[j] = np.where(t.any(0), DOWN - np.argmax(t[::-1], 0), 8)
        q = without_gaps(q, 1.4, high)
    return q


def cells(P, high):
    """Points on the floor (cm of the car) -> column and row of the unrolled picture"""
    x, y = P[:, 0] - AHEAD, P[:, 1]
    return SIDE - np.arctan2(y, x) / COLUMN, UP + high / (np.maximum(np.hypot(x, y), 1.0) * ROW)


def in_picture(P, lens):
    """Points in cm before the lens (ahead, left, above the floor) -> the camera picture"""
    f, w, cx, cy, p, roll, high, yaw = lens
    x, y, h = P[:, 0] * math.cos(yaw) + P[:, 1] * math.sin(yaw), P[:, 1] * math.cos(yaw) - P[:, 0] * math.sin(yaw), high - P[:, 2]
    z, down = x * math.cos(p) - h * math.sin(p), x * math.sin(p) + h * math.cos(p)
    flat = np.maximum(np.hypot(y, down), 1e-9)
    r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.5)) * f / w / flat
    c, q = math.cos(roll), math.sin(roll)
    return cx - c * y * r - q * down * r, cy - q * y * r + c * down * r


def road_cells(v, known):
    """The cells between the two lines of our road (every 6th row, every 4th column)"""
    m = np.zeros(BASIS.shape[:2], np.uint8)
    L, R = known["left"], known["right"]
    ok = (L[:, 0] > AHEAD + 1.5) & (R[:, 0] > AHEAD + 1.5)
    first = int(np.argmax(ok)); n = first + int(np.argmin(np.append(ok[first:], False)))            # the first part of the road that lies in front of the lens
    if n - first < 2:
        return m > 0
    u, w = cells(np.concatenate([L[first:n], R[first:n][::-1]]), v.high)
    cv2.fillPoly(m, [np.stack([u * 4.0, w * 16 / 6], 1).round().astype(np.int32)], 1, cv2.LINE_8, 4)
    m[:(UP + 13) // 6 + 1] = 0
    return (m & v.seen[::6, ::4]) > 0


def light(flat, road):
    """How bright the empty paper would be everywhere, in the three colours: a smooth surface through the paper of our road, without ink and things"""
    P = flat[::6, ::4][road].astype(np.float32)
    if len(P) < 30:
        return None
    B, top = BASIS[road], P.max(1)
    ok, terms = (top > 0.72 * np.partition(top, int(0.75 * len(top)))[int(0.75 * len(top))]).astype(np.float32), 3
    for k in range(3):
        if ok.sum() < 25:
            return None
        F = B[:, :terms]; A = (F * ok[:, None]).T
        c = np.linalg.solve(A @ F + 0.02 * np.eye(terms, dtype=np.float32), A @ P)
        r = P / np.maximum(F @ c, 1.0)
        ok, terms = ((r.min(1) > 0.78) & (r.max(1) < 1.3)).astype(np.float32), 6
    C = np.zeros((3, 3, 3))
    for (i, j), q in zip(TERMS, c):
        C[:, i, j] = q
    return cv2.merge([(YB @ C[k] @ XB).astype(np.float32) for k in range(3)])


def on_road(P, known, more):
    """Points in cm of the car -> how far along our road, how far left of its middle, and whether they are between its lines (more = so many cm beyond them are allowed)"""
    M = known["mid"]
    d = ((P[:, None] - M[None]) ** 2).sum(2); k = np.clip(d.argmin(1), 1, len(M) - 2)
    T = M[k + 1] - M[k - 1]; T = T / np.maximum(np.hypot(T[:, 0], T[:, 1]), 1e-6)[:, None]
    e = P - M[k]
    beside, on = T[:, 0] * e[:, 1] - T[:, 1] * e[:, 0], (T * e).sum(1)
    L, R = np.hypot(*(known["left"][k] - M[k]).T), np.hypot(*(known["right"][k] - M[k]).T)
    return known.get("start", 4.0) + k * known["step"] + on, beside, (beside < L + more) & (beside > -R - more) & (np.abs(on) < 1.5 * known["step"])        # beyond the end of what we know of the road nothing counts
