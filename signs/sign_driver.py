"""The driver of the race program, and it obeys traffic signs. No line of the race program is changed: this is its own class with some things added, and only race_with_signs.py uses it. It goes with Race Car 17, 18 and 19.

1. see(): before the race driver gets a picture, the signs in it are read, their place along the road is worked out (rules.py says what follows), and they are painted over: the race driver
   shall not take a sign for a line, or for another car that stands on the road.
2. note: what the race driver decides after every picture passes through here on its way to the throttle. At a sign it gets slower; without a sign it is the very same note.
3. act(): Race Car 19 knows how to stand (behind another car). For the versions before it the throttle goes off here.
4. info: the screen and drive.csv also say which sign it is."""
import math

import numpy as np
import race_driver
from lane import LENS
from race_driver import AHEAD, HALF, RaceDriver

from cards import CARD, pixel
from places import beside_road, paint_over, road_ahead
from rules import CRAWL, Rules
from signs import Reader

NEAR = 70.0                                                # signs further away than this are not asked yet (cm)
BESIDE = 16.0                                              # the middle of a sign stands at most so far beside the line of our road (cm), or on the road: others belong to another road
KEPT_S, SAME = 0.8, 9.0                                    # a sign that was read so long ago (s) still stands there, even if this picture is smeared or only half of the sign is in it; two looks at one sign are at most so far apart (cm)
WIDE, HIGH = 8.6, 1.0                                      # a phone is so wide (cm), and so much of it (and more) is above the sign: this is painted over
IN_THE_WAY, LOOKS = -1.5, 0.2                              # the middle of the sign is so far inside the lines (cm): it stands on the road, in the way. That is believed after 4 looks (each one counts so much)
STANDS = hasattr(race_driver, "CUT_BEHIND")                # this race program can stand behind a car by itself (from 19 on)
TOO_FAST = 7.0                                             # and the older ones: so much faster than it shall be (cm/s), then the throttle goes off, that is the brake
HANDS_OFF = "STOPPING", "MAP READY", "WRONG WAY"           # here the car stands anyway


class Card:
    """The paper or the phone with a sign on it, seen from our rear axle. It is remembered for a moment"""

    def __init__(self, x, y):
        self.x, self.y, self.up, self.slim, self.t, self.on = x, y, 0.0, 1.0, 0.0, 0.0      # cm ahead, cm to the left, its middle above the floor, how narrow it looks from the side, read when, 1 = it stands on the road

    def move(self, gone, turn):
        x, y, c, s = self.x - gone * math.cos(0.5 * turn), self.y - gone * math.sin(0.5 * turn), math.cos(turn), math.sin(turn)
        self.x, self.y = c * x + s * y, c * y - s * x

    def box(self):
        """What it covers in the picture, from the floor up to a bit above the sign: left, top, right, low"""
        x, y = self.x - AHEAD, self.y                      # from the lens
        out = WIDE / 2 * self.slim / math.hypot(x, y)
        x, y = np.array([x + y * out, x - y * out]), np.array([y - x * out, y + x * out])      # its right and its left edge
        u, v = pixel(LENS, np.r_[x, x], np.r_[y, y], np.r_[0.0, 0.0, [self.up + CARD / 2 + HIGH] * 2])
        return u.min(), v.min(), u.max(), v.max()


class SignDriver(RaceDriver):
    def __init__(self, *args, **more):
        self.rules, self.signs, self.cards = Rules(), [], []       # what to do; the signs in this picture that count: (name, cm along the road, cm beside its line, box); the papers and phones that are painted over
        super().__init__(*args, **more)
        self.reader = Reader(LENS)
        self.reader.lens = LENS                            # not a copy: the driver finds out during the first lap how the camera sits today

    def forget(self, road=True):
        self.rules, self.signs, self.cards = Rules(), [], []
        super().forget(road)

    def see(self, img, t, n=None):
        if not self.circles:
            img = self.obey(img, t)
        super().see(img, t, n)

    def obey(self, img, t):
        """Reads the signs in this picture and asks the rules. Returns the picture without them"""
        X, found = self.lane.X, self.reader.read(img)
        gone = 0.0 if self.t_seen is None else float(X[3]) * min(max(t - self.t_seen, 0.0), 0.2)
        turn = float(X[4]) * gone
        beside = self.beside_the_road(found, turn, gone) if found else []
        self.signs = [(q.name, *z, q.box) for q, z in zip(found, beside) if z and z[1] < BESIDE]
        self.rules.see(t, self.cm + gone, float(X[3]), [q[:2] for q in self.signs] if self.back is None else [])
        for q in self.cards:
            q.move(gone, turn)
        for q, z in zip(found, beside):
            self.remember(q, z, t)
        self.cards = [q for q in self.cards if t - q.t < KEPT_S and q.x > AHEAD + 2]
        hide = [q.box() for q in self.cards if q.on < 0.5 or self.rules.stops]       # a sign in the middle of the road is an obstacle for the race driver, but not while we stand at it
        hide = [q for q in hide if np.isfinite(q).all() and q[2] > 0 and q[0] < 639]
        for q in hide:
            img = img.copy() if q is hide[0] else img
            paint_over(img, q)
        return img

    def remember(self, seen, beside, t):
        """One more look at a sign: is it one that we know?"""
        x, y = seen.ahead + AHEAD, seen.left
        near = min(self.cards, key=lambda q: math.hypot(q.x - x, q.y - y), default=None)
        if near is None or math.hypot(near.x - x, near.y - y) > SAME + 0.1 * x:
            near = Card(x, y)
            self.cards.append(near)
        near.x, near.y, near.up, near.t = x, y, seen.up, t
        near.slim = min(max(seen.box[2] / max(seen.box[3], 1), 0.6), 1.0)
        if beside:
            near.on += LOOKS * ((beside[1] < IN_THE_WAY) - near.on)

    def beside_the_road(self, found, turn, gone):
        """For every sign: how far along our own road it stands and how far beside its line (cm, less than 0: on the road). None = too far away, or no road is known"""
        road = road_ahead(self, turn, gone, HALF)
        return [None if road is None or math.hypot(q.ahead, q.left) > NEAR else beside_road(road, q.ahead + AHEAD, q.left) for q in found]

    @property
    def note(self):
        return self._note

    @note.setter
    def note(self, note):
        self._note = self.slowed(note)

    def slowed(self, note):
        """The note for act() as the signs want it"""
        most = self.rules.most
        if most is None or note is None or len(note) < 5 or note[4] in HANDS_OFF:
            return note
        if note[2] is None:                                # it sees no road: then it would go on slowly to look for it. Not at a sign where it has to stand
            return (note[0], note[1], None, 0.0, "STOPPING", 0.0) if most <= 0.0 else note
        t, X, road, goal, word, soon = note[:6]
        if most <= 0.0:                                    # as behind a car that stands: the throttle goes off, and standing does not count as hanging
            return (t, X, dict(road, behind=True), 0.0, word, 0.0) + (None,) * (len(note) - 6)
        road = dict(road, behind=self.rules.stops or road.get("behind", False))
        if "v" in road:                                    # in the race act() looks up the speed in the plan by itself
            road["v"] = np.minimum(road["v"], most)
        return (t, X, road, min(goal, most), word, min(soon, most)) + note[6:]

    def act(self, t):
        steer, gas, word = super().act(t)
        note, r = self.note, self.rules
        most, stops, why = r.most, r.stops, r.word         # see() runs in another thread and can change them at any moment
        if STANDS or word == "BACK" or note is None or len(note) < 6 or note[2] is None or not stops or most is None:
            return steer, gas, word
        if gas > 0x80 and (self.goal < CRAWL or float(self.lane.X[3]) - self.goal > TOO_FAST):
            gas = 0x80
            self.lane.car.cmd[-1] = (t, steer, gas)        # the race driver works out its speed from this list
        return steer, gas, why if most <= 0.0 else word    # the older versions show only this word on the screen

    @property
    def info(self):
        out, most, word, signs = super().info, self.rules.most, self.rules.word, self.signs
        if word and not out.get("car"):
            out["car"] = word                              # the big words on the screen
        if signs:
            out.update(sign=signs[0][0], sign_at=signs[0][1], sign_side=signs[0][2])
        if most is not None:
            out["sign_most"] = most
        return out
