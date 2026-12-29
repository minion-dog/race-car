"""The driver of the race program, and it obeys traffic signs. No line of the race program is changed: this is its own class with some things added, and only race_with_signs.py uses it. It goes with Race Car 17 and later; somebody beside a sign is only seen from Race Car 26 on.

1. see(): before the race driver gets a picture, the signs in it are read, their place along the road is worked out (rules.py says what follows), and they are painted over: the race driver
   shall not take a sign for a line, or for another car that stands on the road.
   On a phone a sign can have any size, and one picture does not say if it is small and near or big and far away. The drive says it: what is near gets big quickly (Card.measure).
2. note: what the race driver decides after every picture passes through here on its way to the throttle. At a sign it gets slower; without a sign it is the very same note.
3. act(): Race Car 19 knows how to stand (behind another car). For the versions before it the throttle goes off here.
4. info: the screen and drive.csv also say which sign it is."""
import math
from collections import deque

import numpy as np
import race_driver
from lane import LENS
from race_driver import AHEAD, HALF, RaceDriver

from cards import CARD, pixel
from forks import Forks
from parking import WIDE as OUR_CAR
from parking import Parking
from places import beside_road, paint_over, road_ahead
from rules import CRAWL, LIMITS, STAND, Places, Rules
from signs import Reader

try:                                                       # the eyes of the race program for people, from Race Car 26 on
    import small
    from other import near_road, on_road
    from rival import Further
except ImportError:
    small = None

NEAR = 70.0                                                # signs further away than this are not asked yet (cm)
BESIDE = 16.0                                              # the middle of a sign stands at most so far beside the line of our road (cm), or on the road: others belong to another road
KEPT_S = 0.8                                               # a sign that was read so long ago (s) still stands there, even if this picture is smeared or only half of the sign is in it
SAME_WAY, SAME_BIG = 0.16, 1.45                            # two looks at one sign: the direction differs by less than this (rad), and one is at most so many times as big as the other
QUICK = 0.7, 2.2                                           # and if it is the only one of its kind in the picture: so far to the side (rad), so many times as big. In a quick turn the car does not know well how far it has turned
EVERY, LOOKS_KEPT = 0.8, 14                                # its real size: a look every so many cm of our drive, the last so many of them
ERR_BIG, ERR_BIG_PX, ERR_WAY = 0.012, 0.35, 0.06            # how wrong a look is: its height (a share of it, and pixels), its direction (rad; the car does not know its own heading better)
LIKE_BEFORE = 0.25                                         # a sign is most likely as big as the last one of its kind, to this share of it: that helps where there is little time to measure
KNOWN = 0.16                                               # its size is known when it is not more unsure than this (a share of it)
SIZES, TALLEST = (0.7, 12.0), 14.0                         # a sign for our car is so big (cm), and its middle is at most so high above the floor (cm): else it hangs on a wall far away
SMALLEST = 1.5                                             # smaller than this (cm) no sign is that the car remembers: then this is another one, further away
STEEP, HIGHEST = 0.30, 42.0                                # so steep the way from the lens to the upper edge of a sign may be where the car stands: steeper it leaves the picture. But it never stands further away than this (cm)
WIDE, HIGH = 8.6, 1.0                                      # a phone is so wide (cm), and so much of it (and more) is above the sign: this is painted over
IN_THE_WAY, LOOKS = -1.5, 0.2                              # the middle of the sign is so far inside the lines (cm): it stands on the road, in the way. That is believed after 4 looks (each one counts so much)
LOOK_V = 45.0                                              # while a sign is in sight whose real size is not known yet: at most so fast (cm/s), so that it can still stop at a small one
CROSS = 48.0                                               # so near (cm along the road) the sign PEOPLE CROSS HERE has to be before we look for somebody beside it
PERSON = 14.0, 0.6, 13.0                                   # somebody waits there: at most so far from the sign (cm along the road), and so far beside the line of the road (cm, from ... to ...)
PERSON_LOOKS = 3, 6                                        # seen in so many of the last so many pictures
STANDS = hasattr(race_driver, "CUT_BEHIND")                # this race program can stand behind a car by itself (from 19 on)
TOO_FAST = 7.0                                             # and the older ones: so much faster than it shall be (cm/s), then the throttle goes off, that is the brake
HANDS_OFF = "STOPPING", "MAP READY", "WRONG WAY"           # here the car stands anyway
LOOKS_FROM = 38.0                                          # as long as the lap is not known, the car stands so far before NO ENTRY (cm): from there it still sees if another path leaves the road before the sign
ALIKE = 1.35                                               # the NO ENTRY of the other path is remembered: this is the one if at that place it would be at most so many times as big, or as small, as it was
ANOTHER = "NO ENTRY there: takes the other path"
PASSES = OUR_CAR + 1.2                                     # a piece of road that is not wider than this is closed for us (cm)


class Card:
    """The paper or the phone with a sign on it, seen from our rear axle. It is remembered for a moment"""

    count = 0

    def __init__(self, x, y, before=None):
        self.before, self.sure = before, False             # how big the last sign of this kind was (cm); is its own size known well?
        self.x, self.y, self.up, self.slim, self.t, self.on = x, y, 0.0, 1.0, 0.0, 0.0      # cm ahead, cm to the left, its middle above the floor, how narrow it looks from the side, read when, 1 = it stands on the road
        self.far, self.big, self.size, self.looks = 1.0, 1.0, None, deque(maxlen=LOOKS_KEPT)      # so many times its own height away from the lens; how high it is in the picture (pixels); its real height (cm), None = not known yet; the looks for that
        Card.count += 1
        self.n, self.name = Card.count, ""
        self.other = False                                 # NO ENTRY, and it closes another path than ours

    def move(self, gone, turn):
        x, y, c, s = self.x - gone * math.cos(0.5 * turn), self.y - gone * math.sin(0.5 * turn), math.cos(turn), math.sin(turn)
        self.x, self.y = c * x + s * y, c * y - s * x

    def look(self, seen, t, pose):
        """One more look at it. pose = where our rear axle is in the frame in which it adds up its own drive: x, y (cm), heading (rad)"""
        away = math.hypot(seen.ahead, seen.left)
        self.far, self.big, self.t, self.name, way = away / seen.card, float(seen.box[3]), t, seen.name, math.atan2(seen.left, seen.ahead)
        lens = pose[0] + AHEAD * math.cos(pose[2]), pose[1] + AHEAD * math.sin(pose[2])
        if not self.looks or math.hypot(lens[0] - self.looks[-1][0], lens[1] - self.looks[-1][1]) > EVERY:
            self.looks.append((*lens, pose[2] + way, self.far, self.big))
            self.measure()
        self.lay(seen)
        self.slim = min(max(seen.box[2] / max(seen.box[3], 1), 0.6), 1.0)

    def lay(self, seen):
        """Where it stands, from this look and its size"""
        k = (self.size or seen.card) / seen.card           # so many times as far away as the reader thought
        self.x, self.y, self.up = k * seen.ahead + AHEAD, k * seen.left, LENS[6] + k * (seen.up - LENS[6])

    def known(self, seen, along, usual=None):
        """In the last lap a sign stood so many cm ahead: this is the one, and that says how big it is. No need to measure it, there may be no time for that behind a bend. usual = how big it was (cm)"""
        size = seen.card * (along - AHEAD) / seen.ahead
        if SMALLEST < size < SIZES[1] and (usual is None or 1 / ALIKE < size / usual < ALIKE):
            self.size = size
            self.lay(seen)

    def measure(self):
        """How big is it really? Every look says: the sign is (its size) x (so many times its height) away in this direction. Its place and its size are the same in all looks: three numbers that fit all of them best (least squares)"""
        if len(self.looks) < 3:
            return
        rows, right = [], []
        if self.before:
            rows, right = [(0.0, 0.0, 1 / LIKE_BEFORE)], [self.before / LIKE_BEFORE]
        for x, y, way, far, big in self.looks:
            c, s = math.cos(way), math.sin(way)
            along, across = 1 / (far * (ERR_BIG + ERR_BIG_PX / big)), 1 / (far * ERR_WAY)
            rows += [(along * c, along * s, -along * far), (-across * s, across * c, 0.0)]
            right += [along * (c * x + s * y), across * (c * y - s * x)]
        A, b = np.array(rows), np.array(right)
        try:
            doubt = np.linalg.inv(A.T @ A)
        except np.linalg.LinAlgError:
            return
        size, wrong = float((doubt @ (A.T @ b))[2]), math.sqrt(max(float(doubt[2, 2]), 0.0))
        self.sure = wrong < KNOWN / 2
        if size > 0 and wrong < KNOWN:
            self.size = size
        elif size <= 0 and self.sure:
            self.size = 99.0                               # it does not come nearer at all: it is far away

    def turned(self):
        """It is not where we thought, because we have turned more or less than we thought: the older looks say nothing any more. How big it is stays"""
        if self.size is not None and SIZES[0] < self.size < SIZES[1]:
            self.before = self.size
        self.looks.clear()

    def counts(self, seen):
        """May the car obey it? Our own cards of 6 cm at once, everything else when its real size is known. What hangs on a wall never"""
        if self.size is None:
            return seen.card == CARD
        return SIZES[0] < self.size < SIZES[1] and self.up < TALLEST

    def stand(self):
        """So many cm before it our rear axle stands, so that it stays in the picture"""
        return min(max(STAND, AHEAD + (self.up + 0.5 * (self.size or CARD) - LENS[6]) / STEEP), HIGHEST)

    def box(self):
        """What it covers in the picture, from the floor up to a bit above the sign: left, top, right, low"""
        x, y = self.x - AHEAD, self.y                      # from the lens
        out = WIDE / 2 * self.slim / math.hypot(x, y)
        x, y = np.array([x + y * out, x - y * out]), np.array([y - x * out, y + x * out])      # its right and its left edge
        u, v = pixel(LENS, np.r_[x, x], np.r_[y, y], np.r_[0.0, 0.0, [self.up + (self.size or CARD) / 2 + HIGH] * 2])
        return u.min(), v.min(), u.max(), v.max()


class SignDriver(RaceDriver):
    TAKES = "steer", "word", "t_move", "t_none"            # while it parks, this driver steers: only these numbers of the race driver are set here, on purpose (TC-COD-9)

    def __init__(self, *args, **more):
        self.people_card, self.there = None, deque(maxlen=PERSON_LOOKS[1])      # the card with the sign PEOPLE CROSS HERE that comes next; was somebody beside it in the last pictures?
        self.people = small.Small() if small else None
        self.pose, self.t_obeyed = (0.0, 0.0, 0.0), None     # our own drive, added up: x, y (cm), heading (rad); when the last picture was looked at
        self.places, self.forks, self.sizes = Places(), Forks(), {}      # where signs stood in the last lap; where the road parts; how big the last sign of every kind was (cm)
        self.rules, self.signs, self.cards = Rules(self.places), [], []       # what to do; the signs in this picture that count: (name, cm along the road, cm beside its line, box); the papers and phones that are painted over
        self.parking = Parking()                           # the sign P: does it look for a place, does it drive in?
        super().__init__(*args, **more)
        self.reader = Reader(LENS)
        self.reader.lens = LENS                            # not a copy: the driver finds out during the first lap how the camera sits today

    def forget(self, road=True):
        self.places = Places() if road else self.places.again(self.cm)       # the road stays known: so do the places of the signs, also from the warm-up lap into the race
        self.forks, self.sizes = Forks() if road else self.forks.again(self.cm), {} if road else self.sizes
        self.rules, self.signs, self.cards, self.parking = Rules(self.places), [], [], Parking()
        super().forget(road)

    def see(self, img, t, n=None):
        if not self.circles:
            img = self.obey(img, t)
        super().see(img, t, n)
        if self.people_card is not None:
            self.beside_sign(t)

    def obey(self, img, t):
        """Reads the signs in this picture and asks the rules. Returns the picture without them"""
        X, found, whole = self.lane.X, self.reader.read(img), img
        gone = 0.0 if self.t_seen is None else float(X[3]) * min(max(t - self.t_seen, 0.0), 0.2)
        turn = float(X[4]) * gone
        step = 0.0 if self.t_obeyed is None else float(X[3]) * min(max(t - self.t_obeyed, 0.0), 0.2)      # since the last picture. Not the same: the race driver leaves out some pictures, and then "gone" goes further back
        (x, y, way), bent, self.t_obeyed = self.pose, float(X[4]) * step, t
        self.pose = x + step * math.cos(way + bent / 2), y + step * math.sin(way + bent / 2), way + bent
        for q in self.cards:
            q.move(step, bent)
        mine, stood = [self.remember(q, t, sum(z.name == q.name for z in found) == 1) for q in found], self.places.ahead(self.cm + gone, self.lane.ring)
        closed = self.forks.ahead(self.cm + gone, self.lane.ring)
        for q, k in zip(found, mine):
            if closed is not None and q.name == "no_entry":
                k.known(q, closed, self.sizes.get(q.name))     # in every picture: in a bend that is better than what it measures
            elif stood is not None and k.size is None and q.name not in LIMITS:
                k.known(q, stood)
        beside = self.beside_the_road(mine, turn, gone) if found else []
        for k, z in zip(mine, beside):
            to = z[0] if z else k.x
            if k.name == "no_entry" and not k.other and (self.lane.ring is None or z and z[1] > IN_THE_WAY) and self.forks.knows(self.cm + gone + to, self.lane.ring, to):
                k.other = True                             # as in the last lap, or as a moment ago: in a quick turn the car may take one sign for two
                self.rules.not_ours(k.n, self.cm + gone + to)      # it found out late, and stands already? Then it goes on at once
        self.signs = [(q.name, *z, q.box) for q, k, z in zip(found, mine, beside) if z and z[1] < BESIDE and k.counts(q)]
        self.rules.see(t, self.cm + gone, float(X[3]), [(q.name, z[0], k.n, self.stand(k)) for q, k, z in zip(found, mine, beside) if z and z[1] < BESIDE and k.counts(q) and not k.other] if self.back is None else [], self.lane.ring)
        if any(z and z[1] < BESIDE and k.size is None and not k.counts(q) for q, k, z in zip(found, mine, beside)) and (self.rules.most is None or self.rules.most > LOOK_V):
            self.rules.most, self.rules.word = LOOK_V, self.rules.word or "A SIGN: slower, to read it"
        for k, z in zip(mine, beside):
            if z:
                k.on += LOOKS * ((z[1] < IN_THE_WAY) - k.on)
        self.people_card = next((q for q in self.cards if q.name == "people" and AHEAD + 2 < q.x < CROSS and q.size is not None), None)
        self.cards = [q for q in self.cards if t - q.t < KEPT_S and q.x > AHEAD + 2]
        hide = [q.box() for q in self.cards if q.on < 0.5 or self.rules.stops]       # a sign in the middle of the road is an obstacle for the race driver, but not while we stand at it
        hide = [q for q in hide if np.isfinite(q).all() and q[2] > 0 and q[0] < 639]
        for q in hide:
            img = img.copy() if q is hide[0] else img
            paint_over(img, q)
        self.place_to_park(whole, t)
        return self.other_path(img, gone, t)

    def place_to_park(self, img, t):
        """The sign P is near: where do two cars stand side by side, and what does our car do now?"""
        p, near = self.parking, self.rules.parking
        if near or p.phase:
            card = next((q for q in self.cards if q.name == "parking" and q.size is not None), None)
            if p.looks_now:
                p.look(self.others, img, t, self.pose, card and (card.x - AHEAD, card.y))
            if p.decide(t, self, near):
                self.rules.parked()
                p.closed = self.no_way_past(p.gap)

    def no_way_past(self, gap):
        """The place is not for us. Do the two cars close our road? Then our car stays standing before them"""
        known = near_road(Further(self), 0.0, 0.0, HALF)
        if gap is None or known is None:
            return False
        x, y, way = self.pose
        d, c, s = gap.corners - np.array([x, y]), math.cos(way), math.sin(way)
        side = np.ravel(on_road(np.stack([d[:, 0] * c + d[:, 1] * s, d[:, 1] * c - d[:, 0] * s], 1), known, 0.0)[1])
        return max(HALF - side[0], HALF + side[3]) < PASSES       # the road that is free beside the left one and beside the right one

    def stand(self, card):
        return max(card.stand(), LOOKS_FROM) if card.name == "no_entry" and self.lane.ring is None else card.stand()

    def other_path(self, img, gone, t):
        """Does a NO ENTRY close only one of two paths? Then the car does not stand, and the picture comes back without that path. Only a sign that was read in this very picture says where it stands"""
        card = next((q for q in self.cards if q.name == "no_entry" and q.t == t and q.size is not None and q.x - AHEAD < NEAR), None)
        cm = self.cm + gone
        if card is not None and self.forks.look(img, self.lane, card, self.pose, cm) and (self.lane.ring is None or card.on < 0.5):      # a lap that is known has no other path: it stands on our road, so we stand
            if not card.other:
                self.rules.not_ours(card.n, cm + card.x)
            card.other = True
            self.forks.note(cm + card.x)
        return self.forks.hide(img, self.lane, self.pose, cm)

    def beside_sign(self, t):
        """Does somebody stand beside the sign PEOPLE CROSS HERE, on its side of the road? The eyes of the race program for people look once more into the same picture, this time beside the road. (Who stands on the road stops the car anyway)"""
        eyes, card = self.others, self.people_card
        if self.people is None or eyes is None or not eyes.clear:
            return
        known = near_road(Further(self), 0.0, 0.0, HALF)
        if known is None:
            return
        usual, small.INSIDE["human"] = small.INSIDE["human"], PERSON[2] + 2.0
        try:
            found = self.people.people(eyes, eyes.view, known, small.vivid(eyes))
        finally:
            small.INSIDE["human"] = usual
        at, side, _ = (float(np.ravel(q)[0]) for q in on_road(np.array([[card.x, card.y]]), known, 0.0))
        near = [q for q in found if abs(q["along"] - at) < PERSON[0] and q["beside"] * side > 0 and PERSON[1] < self.over_line(q, known) < PERSON[2]]
        self.there.append(bool(near))
        if sum(self.there) >= PERSON_LOOKS[0]:
            self.rules.somebody(t)

    @staticmethod
    def over_line(q, known):
        """So far beside the line of our road (cm) somebody stands"""
        k = min(max(int(round((q["along"] - known["start"]) / known["step"])), 0), len(known["mid"]) - 1)
        return abs(q["beside"]) - float(np.hypot(*(known["left" if q["beside"] > 0 else "right"][k] - known["mid"][k])))

    def remember(self, seen, t, alone=True):
        """One more look at a sign: is it one that we know? alone = the only one of its kind in this picture. Returns its card"""
        big, old = float(seen.box[3]), [q for q in self.cards if q.t < t]

        def off(q):
            return abs(math.atan2(q.y, q.x - AHEAD) - math.atan2(seen.left, seen.ahead))
        near = min(old, key=off, default=None)
        if near is None or off(near) > SAME_WAY or not 1 / SAME_BIG < big / near.big < SAME_BIG:
            alike = [q for q in old if q.name == seen.name and off(q) < QUICK[0] and 1 / SAME_BIG < big / q.big < QUICK[1]] if alone else []
            near = alike[0] if len(alike) == 1 else Card(seen.ahead + AHEAD, seen.left, self.sizes.get(seen.name))
            if alike[:1] == [near]:
                near.turned()
            else:
                self.cards.append(near)
        near.look(seen, t, self.pose)
        if near.sure and SIZES[0] < near.size < SIZES[1]:
            self.sizes[near.name] = near.size
        return near

    def beside_the_road(self, cards, turn, gone):
        """For every card: how far along our own road it stands and how far beside its line (cm, less than 0: on the road). None = too far away, or no road is known"""
        road = road_ahead(self, turn, gone, HALF)
        return [None if road is None or math.hypot(q.x - AHEAD, q.y) > NEAR else beside_road(road, q.x, q.y) for q in cards]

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
        if self.running and self.parking.drives:           # it parks: the race driver does not steer now
            self.steer, gas, self.word = self.parking.command(t, self)
            self.t_move = self.t_none = None               # that it stands here does not mean that it hangs
            self.lane.command(t, self.steer, gas)
            return self.steer, gas, self.word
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
        parks = self.parking.says(self.t_obeyed)           # it knows more about the two cars than the race program, which says "PASS LEFT" there
        word = parks or word or (ANOTHER if any(q.other for q in self.cards) else "")
        if parks or word and not out.get("car"):
            out["car"] = word                              # the big words on the screen
        if signs:
            out.update(sign=signs[0][0], sign_at=signs[0][1], sign_side=signs[0][2])
        if most is not None:
            out["sign_most"] = most
        return out
