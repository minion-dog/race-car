"""The driver: from the cards that the camera shows it decides how to steer and how much throttle to give. It has no window, no camera and no WiFi, so tests can let it drive in a made-up room.

    pilot = Pilot()
    pilot.go(t)
    seen = eyes.look(img, pilot.near())   eyes = Eyes(). What a picture shows: cards [(finder.Seen, card.Bridge or None)], turns (how far the car turned since the last picture, rad, + = left: every part
                                          of the picture has its own reading), and change: how much the picture changed
    pilot.see(t, *seen)                   after every picture, t = when it came
    steer, gas = pilot.drive(t)           whenever something is sent: the two bytes for the car. No picture for FRESH seconds: throttle off
    pilot.word, pilot.text                what it does now, for the window

What it does: SEARCH a card - GO to it - read it on the way - TURN to the side that it says, or PASS beside it - SEARCH the next one. To a card that it could not read it comes back once.
It keeps a small map of the cards it has seen; where the car is on it, how strongly it steers and how fast it is comes from lane.Car of the race program. Places are cm, directions rad, + = left; the map begins where the car stood at GO."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "program" if (HERE / "program" / "lane.py").exists() else HERE.parent / "race_car"))
import card  # noqa: E402
import finder  # noqa: E402
import lane  # noqa: E402
import turned  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

FRESH = 0.40                         # never any throttle without a picture that is younger than this (s). The command after it comes up to 0.05 s later: so the car has no throttle 0.45 s after the last picture. The WiFi pauses for up to 0.36 s in a good drive
GIVE_UP = 3.0                        # no picture for so long: it stops for good (s)
SEARCH_S = 25.0                      # no card for so long: it stops (s)
REACH_S = 30.0                       # a card that it does not reach in so long: it stops (s)
SKIP_S = 12.0                        # a card that was not there when it came: so long it is left alone (s)
BACKS = 3                            # so often it tries again when there is no way past a card, then it stops
OFF, STRAIGHT = 0x80, 0x80           # the bytes for no throttle and for wheels straight on
LEAST_GAS, MOST_GAS = 0x8B, 0xA8     # weaker than the first the car does not start; it never gets more than the second

FAST, SLOW, ROUND = 26.0, 19.0, 21.0                 # cm/s: on the way, near a card that is not read yet, in bends
READ_CM = 60.0                       # nearer than this it slows down to read
GATE = 18.5                          # it passes a card so far beside its middle: half a card 10.5, half a car 1.65, the rest is room (cm)
NOSE = 12.0                          # it is there when it is still so far in front of the card (cm)
SLOPE = 0.22                         # and comes to there from the middle: so much to the side for every cm ahead
SLANT = 0.45                         # more than this from the side (cm to the side for every cm in front of it), and 6 cm outside of its lane: it drives straight to the card to read it
TOO_NEAR = 22.0                      # not read by now: it goes past (cm from the rear axle to the card)
TURN_CM = 40.0                       # so far in front of a card it turns off (cm from the rear axle): always at the same place, or a ring would get smaller from lap to lap
END_CM = 27.0                        # at the last card it stops here
LOOK = 20.0                          # it steers for a point so far ahead (cm)
ON_FIRST, ON_LATER = 100.0, 60.0     # so far it drives where the card said, then it looks around in a circle, then so far on, and so on (cm)
BACK_CM = 85.0                       # a card that it could not read: half a circle away from it, so far back beside it, and around once more: now the card is straight ahead (cm)
USUAL = 130.0                        # the next card stands not further than this from the last one (cm)
DOUBT, DOUBT_MORE = 0.6, 0.03        # it stands where the last one said and looks at the car: so far may it be beside that and turned away, both together (rad, and 1 for every m that it is too far), and so much more for every cm that it has driven on
OFF_CM = 30.0                        # when a card says left or right, the way to the next one begins so far in front of it (cm)
REMEMBER_S = 2.5                     # a card that it has seen well and that is just outside the picture still counts for so long (s)
CIRCLE = 0.056                       # the bend of that circle (1/cm)
TIGHT = 0.062, -0.080                # it never plans a tighter bend than this, left and right (1/cm)

BODY, HALF = (-1.0, 2.2, 5.4), 2.1   # the car as three discs: so far ahead of the rear axle, radius (cm)
DEEP = 8.0                           # a folded card is so deep (cm)
FREE, WISH = 1.0, 3.5                # so much air between car and card there has to be, and should be (cm)
SAME_CM = 35.0                       # a card without a number that is not in sight, so near to one that was just read: it is the same one, seen from afar or a round ago (cm)
NEAR_CM = 110.0                      # a card that is nearer than this moves by too fast to measure with it how far the car turned (cm)
FAR_LESS = 0.10                      # what is further along the way counts less: so much per cm, there is still time to steer
AHEAD_CM = np.arange(2.0, 34.0, 2.0)
BENDS = np.concatenate([np.linspace(TIGHT[1], 0, 9), np.linspace(0, TIGHT[0], 8)[1:]])

STILL, STILL_S, STUCK_S = 0.24, 0.45, 5.0            # the picture changes less than this: the car stands. After so many seconds it gets more throttle, after so many it is stuck
UNROLL = np.radians(np.arange(-54.0, 54.05, 0.1))    # the picture for measuring how far the car turned: directions from left to right (rad), 10 steps a degree
TURN_OFF = 0.7                       # a reading that is further than this from what the car should do with its commands is wrong (rad/s)
PART, MOVES, ALIKE = 120, 80, 0.5                    # a part of it is so many steps wide, it is searched so many steps further left and right, and has to look so much alike (1 = the same)
READS = 1.013                                        # measured on 23 closed laps of real drives for the race program (turned.GAIN): what it reads has to be multiplied by this
FROZEN = 0.005                       # and less than this: it is the same picture once more, the video hangs. Measured in 16697 pictures of 12 real drives: a car that stands 0.075 (never less than 0.016), one that drives with 15 cm/s or more at least 0.56


class Way(float):
    """cm driven. err: how unsure that is (cm), lane.Car asks for it"""

    err = 0.0


class Spot:
    """A card on the map"""

    def __init__(self, x: float, y: float, facing: float, t: float):
        """facing: where its front looks (rad)"""
        self.x, self.y, self.facing, self.t, self.n = x, y, facing, t, 1
        self.bridge, self.votes, self.skip, self.number = None, {}, -1e9, None              # skip: until then nobody drives there; number: what was read here, for the window
        self.missed = 0                                                                     # so often it drove past and could not read it

    def frame(self, x: float, y: float) -> tuple[float, float]:
        """A place as the card sees it: cm in front of it, cm to its left"""
        dx, dy, c, s = x - self.x, y - self.y, math.cos(self.facing), math.sin(self.facing)
        return c * dx + s * dy, -s * dx + c * dy

    def place(self, front: float, left: float) -> tuple[float, float]:
        """The other way round"""
        c, s = math.cos(self.facing), math.sin(self.facing)
        return self.x + c * front - s * left, self.y + s * front + c * left


class Pilot:
    """One drive from card to card"""

    def __init__(self) -> None:
        """It stands until go()."""
        self.car, self.spots, self.path = lane.Car(), [], []                                # path: the numbers of the cards it has read, one after the other
        self.going, self.word, self.text = False, "READY", "PUT THE CAR IN FRONT OF A CARD AND PRESS G"
        self.goal, self.last, self.came, self.next, self.state = None, None, None, None, "SEARCH"      # came: the number of the card it comes from
        self.course, self.stage, self.circle, self.since, self.gone, self.on, self.around = 0.0, "ON", 1, 0.0, 0.0, ON_FIRST, 2 * math.pi
        self.side, self.wheel, self.gas, self.bend, self.sign = 1, STRAIGHT, OFF, 0.0, ""       # sign: the way that the last card said
        self.t, self.old, self.back_until, self.backs = -1e9, [], -1.0, 0
        self.still, self.extra, self.base, self.moved = 0.0, 0.0, 0.0, 0.0
        self.turned, self.speed, self.table, self.turning, self.begun = 0.0, 0.0, 0.0, False, 0.0

    # ---- from outside

    def go(self, t: float) -> None:
        """Begins a new drive with an empty map. The throttle still waits for a fresh picture."""
        seen = self.t
        self.__init__()
        self.going, self.since, self.t = True, t, seen
        self.say("SEARCH", "LOOKING FOR THE FIRST CARD")

    def stop(self, why: str, word: str = "STOPPED") -> None:
        """Throttle off until the next go()."""
        self.going, self.gas, self.wheel = False, OFF, STRAIGHT
        self.say(word, why)

    def drive(self, t: float) -> tuple[int, int]:
        """The bytes for steering and throttle, to be sent now"""
        fresh = self.going and t - self.t < FRESH
        if self.going and t - self.t > GIVE_UP:
            self.stop("NO PICTURE FROM THE CAR")
        out = (self.wheel, self.gas) if fresh else (STRAIGHT if not self.going else self.wheel, OFF)
        self.car.cmd.append((t, *out))
        return out

    def say(self, word: str, text: str) -> None:
        """For the window"""
        self.word, self.text = word, text

    # ---- what the picture shows

    def see(self, t: float, cards: list, turns: list = (), change: float = 99.0) -> None:
        """A new picture, that arrived at the time t"""
        if change < FROZEN:                                                                 # nothing new to see: that does not count as a picture, and soon the throttle is off
            return
        dt, before = t - (self.car.t if self.car.t is not None else t), self.car.X[:3].copy()
        cards = [(s, b, (s.far * math.cos(s.side) + lane.AHEAD, s.far * math.sin(s.side))) for s, b in cards]            # with the place seen from the rear axle: cm ahead, cm left
        self.car.P[:3], self.car.P[:, :3] = 0.0, 0.0                                        # when lane.Car learns something about the steering it puts the whole way behind it right, too. Here the cards stay where they are on the map, so the car must not jump
        if change < STILL:                                                                  # it stands
            self.car.move(t, 0.0, Way(0.0))
        else:
            told = self.told(t)
            good = [q for q in turns if abs(q - told) < 0.01 + TURN_OFF * dt]
            self.car.move(t, float(np.median(good)) if good else None, self.went(cards, dt))
        self.moved, self.t = math.hypot(*(self.car.X[:2] - before[:2])), t
        self.turned = float(self.car.X[2] - before[2])
        self.old = cards
        self.note(t, cards)
        if self.going:
            self.decide(t)
            if self.going:
                self.push(change, dt, t)

    def near(self) -> list[tuple[float, float]]:
        """Which part of the picture do the cards near the car cover? For every one of them: from which to which direction (rad, + = left)"""
        X, out = self.car.X, []
        x, y = X[0] + lane.AHEAD * math.cos(X[2]), X[1] + lane.AHEAD * math.sin(X[2])
        for s in self.spots:
            q = np.array([s.place(a, b) for a in (0.0, -DEEP) for b in (-card.WIDE / 2, card.WIDE / 2)]) - (x, y)
            if math.hypot(*q.mean(0)) < NEAR_CM:
                middle = math.atan2(*q.mean(0)[::-1])
                a = [lane.wrap(math.atan2(v, u) - middle) for u, v in q.tolist()]
                middle = lane.wrap(middle - X[2])
                out.append((middle + min(a) - 0.05, middle + max(a) + 0.05))
        return out

    def told(self, t: float) -> float:
        """So far the car should have turned since the last picture, with the commands that it got (rad)"""
        X, out = self.car.X, 0.0
        k = float(X[4])
        for dt, bend, _, side in self.car.plan(self.car.t, t) if self.car.t is not None and t > self.car.t else ():
            k += ((bend * X[5 if bend > 0 else 6] + side * X[7]) * lane.grip(float(X[3])) - k) * min(dt / lane.LAG, 1.0)
            out += k * float(X[3]) * dt
        return out

    def went(self, cards: list, dt: float) -> Way | None:
        """cm driven since the last picture: so much nearer the cards came that are in both pictures. (How far away a card is does not change when the car turns.) None: there is none"""
        ways, guess = [], float(self.car.X[3]) * dt
        for seen, _, _ in cards:
            for old, _, _ in self.old:
                side = 0.5 * (seen.side + old.side)
                if seen.far < 85 and abs(side) < 0.8 and abs(seen.side - old.side) < 0.25:
                    way = Way((old.far - seen.far) / math.cos(side))
                    way.err = 0.15 + 0.004 * seen.far
                    if abs(way - guess) < 3.0:
                        ways.append((abs(way - guess), way))
        return min(ways)[1] if ways and 0.0 < dt < 0.3 else None

    def note(self, t: float, cards: list) -> None:
        """Puts the cards on the map, and what was read on them"""
        X, Y, th = self.car.X[:3]
        for seen, bridge, (a, b) in cards:
            x, y, facing = X + math.cos(th) * a - math.sin(th) * b, Y + math.sin(th) * a + math.cos(th) * b, th + seen.side + math.pi + seen.facing
            near = [(math.hypot(s.x - x, s.y - y), i) for i, s in enumerate(self.spots) if abs(lane.wrap(s.facing - facing)) < 1.2]
            if near and min(near)[0] < 12.0 + 0.2 * seen.far:
                s = self.spots[min(near)[1]]
                w = max(1.0 / (s.n + 1), 0.3)
                s.x, s.y, s.facing = s.x + w * (x - s.x), s.y + w * (y - s.y), s.facing + min(w, 60.0 / max(seen.far, 60.0) * w) * lane.wrap(facing - s.facing)
                s.t, s.n = t, s.n + 1
            else:
                s = Spot(x, y, facing, t)
                self.spots.append(s)
            if bridge:
                s.votes[bridge] = s.votes.get(bridge, 0) + 1
                if s.votes[bridge] >= 2 and s.bridge is None:
                    s.bridge, s.number, s.missed = bridge, bridge.number, 0
                    self.spots = [q for q in self.spots if q is s or t - q.t < 1.0 or q.number != s.number and (q.number is not None or math.hypot(q.x - s.x, q.y - s.y) > SAME_CM)]      # what is left of an earlier visit
        self.spots = [s for s in self.spots if t - s.t < 20.0 or s in (self.goal, self.last)][-12:]

    # ---- what to do

    def decide(self, t: float) -> None:
        """Chooses the bend and the speed"""
        if t < self.back_until:
            return
        s = self.goal
        if s and self.state == "GO" and t - max(s.t, self.begun) > 1.2 and s.frame(*self.car.X[:2])[0] > 35.0:               # it is not there any more
            s.skip, self.goal, self.state = t + SKIP_S if s.n < 8 else s.skip, None, "SEARCH"
        if self.goal is None:
            self.goal = self.pick(t)
            if self.goal:
                self.state, self.since, self.begun = "GO", t, t
                self.goal.bridge, self.goal.votes = None, {}                                # whatever it said the last time: it is read anew
                self.side = self.which(self.goal)
        elif t - self.begun > REACH_S:
            self.stop("IT CANNOT GET TO THE CARD")
            return
        wish, v = self.search(t) if self.goal is None else self.to_card(t)
        if not self.going:
            return
        x, y, th, _, _ = self.soon(t)
        self.bend, air = self.choose(x, y, th, wish)
        if air < -0.8 and self.goal is not None and self.backs >= BACKS:
            self.stop("NO WAY PAST THE CARD")
            return
        if air < -0.8 and self.goal is not None:                                            # no way past it: a little backwards, then again
            self.back_until, self.backs = t + 0.9, self.backs + 1
            self.say(self.word, "TOO NEAR: A LITTLE BACKWARDS")
        if abs(self.bend) > 0.03:
            v = min(v, ROUND)
        w = self.steer(self.bend)
        self.wheel = int(round(min(max(64 + 1.28 * w, 0), 255)))
        self.speed, self.table = v, float(np.interp(w, lane.WHEEL, lane.BEND))

    def pick(self, t: float) -> Spot | None:
        """Which card is the next one? One that is near, that is where the last card said, and that looks that way. As long as the best one is a doubtful one it drives on a bit, and sees more"""
        X, best, first = self.car.X, [], self.last is not None and self.stage == "ON" and self.on == ON_FIRST
        x, y = X[:2] if self.last is None else self.last.place(OFF_CM if self.sign in ("LEFT", "RIGHT") else 0.0, 0.0)      # here the way to it begins
        for s in self.spots:
            if s is self.last or t < s.skip or s.n < 3 or t - s.t > (0.3 if s.n < 8 else REMEMBER_S):
                continue
            front, left = s.frame(*X[:2])
            if front < 5 or abs(left) > 2.2 * front or front < 35 and abs(left) > 20:                       # one sees it only from the side, or the car is already beside it
                continue
            off, far = abs(lane.wrap(math.atan2(s.y - y, s.x - x) - self.course)), math.hypot(s.x - x, s.y - y)
            if first and off > 1.25 or self.on != ON_LATER and None not in (self.next, s.number) and s.number != self.next:      # not there, or it was read before and is another one
                continue
            a, b = s.frame(x, y)
            doubt = off + abs(math.atan2(b, a)) + max(far - USUAL, 0.0) / 100
            best.append((math.hypot(front, left) * (1 + doubt), doubt, id(s), s))
        _, doubt, _, s = min(best, default=(0, 0, 0, None))
        return None if first and doubt > DOUBT + DOUBT_MORE * self.gone else s

    def which(self, s: Spot) -> int:
        """On which side does it pass this card? Where it comes out if it drives straight on: 1 = the left side of the card, -1 = the right one (as the card sees it)"""
        x, y, th = self.car.X[:3]
        front, left = s.frame(x, y)
        a = lane.wrap(th - s.facing - math.pi)                                              # 0 = straight towards the card
        return 1 if left - math.tan(max(min(a, 1.0), -1.0)) * max(front - 20.0, 0.0) > 0 else -1

    def search(self, t: float) -> tuple[float, float]:
        """No card in sight: first where the last one said, then around in a circle, and so on. -> bend, speed"""
        if t - self.since > SEARCH_S:
            self.stop("NO CARD FOUND FOR %d SECONDS" % SEARCH_S)
            return 0.0, 0.0
        what = "LOOKING FOR " + ("CARD %d" % self.next if self.next is not None else "THE NEXT CARD" if self.path else "THE FIRST CARD")
        if self.on == BACK_CM:
            what = "BACK TO THE CARD THAT WAS NOT READ"
        if self.stage == "ON":
            off = lane.wrap(self.course - self.car.X[2])
            self.say("SEARCH", what + ": STRAIGHT ON")
            if abs(off) < 0.5:
                self.gone += self.moved
            if self.gone > self.on:
                self.stage, self.gone = "ROUND", 0.0
            return self.toward(self.course, t), FAST
        self.say("SEARCH", what + ": IN A CIRCLE TO THE " + ("LEFT" if self.circle > 0 else "RIGHT"))
        self.gone += abs(self.turned)
        if self.gone > self.around:
            self.stage, self.gone, self.on, self.around = "ON", 0.0, ON_LATER if self.around > 4 else self.on, 2 * math.pi
        return self.circle * CIRCLE, ROUND

    def to_card(self, t: float) -> tuple[float, float]:
        """Drives to the card that is the goal, and what comes after it is read. -> bend, speed"""
        s = self.goal
        x, y, th = self.car.X[:3]
        front, left = s.frame(x, y)
        self.since = t
        if s.bridge and self.state == "GO":
            self.read(s, t)
            if self.goal is None or not self.going:
                return self.search(t) if self.going else (0.0, 0.0)
        if self.state == "GO":
            self.say("CARD SEEN", "ABOUT %d CM AWAY: DRIVING THERE" % (10 * round(math.hypot(front, left) / 10)) if front > READ_CM else "READING IT")
            if front < TOO_NEAR:
                self.state = "PASS"
                self.say("CARD NOT READ", "GOING PAST IT")
        if self.state == "END":
            if front < END_CM:
                self.stop("CARD %d WAS THE LAST ONE" % s.bridge.number, "FINISHED")
                return 0.0, 0.0
        elif self.state == "TURN" and (front < TURN_CM or self.turning):
            self.turning = True
            if abs(lane.wrap(self.course - th)) < 0.45:
                self.leave(t)
            return self.toward(self.course, t), ROUND
        elif self.state == "PASS" and front < -DEEP - 1.0:
            self.leave(t)
            return self.search(t)
        return self.beside(s, t), SLOW if front < READ_CM else FAST

    def read(self, s: Spot, t: float) -> None:
        """The card has just been read: what now?"""
        b = s.bridge
        if b.number == self.came:                                                           # the one it comes from: the map was a bit off
            self.last, self.goal, self.state = s, None, "SEARCH"
            return
        wrong = self.next is not None and b.number != self.next
        self.path.append(b.number)
        self.next, self.backs, self.sign = b.next, 0, b.way
        where = {"LEFT": "TO THE LEFT", "RIGHT": "TO THE RIGHT", "AHEAD": "STRAIGHT ON", "": "SOMEWHERE"}[b.way]
        self.say("CARD %d" % b.number, "THE LAST ONE" if b.last else "THE NEXT ONE%s IS %s" % ("" if b.next is None else ", %d," % b.next, where))
        if wrong:
            self.text = "ANOTHER ONE THAN EXPECTED. " + self.text
        self.course = s.facing + {"LEFT": -0.5, "RIGHT": 0.5}.get(b.way, 1.0) * math.pi
        self.circle = {"LEFT": 1, "RIGHT": -1}.get(b.way, self.circle)
        if b.last:
            self.state = "END"
        elif b.way in ("LEFT", "RIGHT"):
            x, y, th, _, _ = self.soon(t)
            bend = TIGHT[0 if b.way == "LEFT" else 1]
            self.state, self.turning = "TURN" if self.air(x, y, th, np.array([bend]))[0] > FREE else "PASS", False      # no room to turn off before the card: it goes past it and turns behind it
        elif b.way == "AHEAD":
            self.state = "PASS"
        else:
            self.leave(t, "ROUND")

    def leave(self, t: float, stage: str = "ON") -> None:
        """The card is behind it: from now on it searches the next one"""
        s = self.goal
        self.last, self.goal, self.state = s, None, "SEARCH"
        self.stage, self.gone, self.on, self.around, self.since = stage, 0.0, ON_FIRST if s.bridge and s.bridge.way else ON_LATER, 2 * math.pi, t
        if s.bridge is None:                                                                # it could not be read
            s.missed, self.stage, self.circle, self.course = s.missed + 1, "ON", -self.side, s.facing + math.pi
            others = [s.frame(q.x, q.y) for q in self.spots if q is not s and q.n > 3]
            if s.missed == 1 and not any(-30 < a < BACK_CM + 30 and 10 < b * self.side < 95 for a, b in others):              # it comes back for a second try, if no other card stands there
                self.stage, self.on, self.around, self.course, self.last = "ROUND", BACK_CM, math.pi, s.facing, None
            else:
                s.skip = math.inf                                                           # twice is enough
        self.came = s.bridge.number if s.bridge else self.came
        s.bridge, s.votes = None, {}                                                        # when it comes here again it reads it again

    # ---- how to get there

    def beside(self, s: Spot, t: float) -> float:
        """The bend that leads past the card on the chosen side"""
        x, y, th, _, _ = self.soon(t)
        front, left = s.frame(x, y)

        def aside(q: float) -> float:
            return self.side * min(max(GATE - max(q - NOSE, 0.0) * SLOPE, 0.0), GATE)

        if s.bridge is None and front > TOO_NEAR and abs(left) > max(SLANT * front, abs(aside(front)) + 6.0):      # it comes from the side: straight to the card until it is read. So the code gets bigger, and the angle does not get worse
            self.side = 1 if left > 0 else -1
            return self.toward(math.atan2(s.y - y, s.x - x), t)
        aim = front - LOOK
        if abs(left - aside(front)) > 0.6 * front and front > 0:                            # far to the side: first to the place in front of it
            aim = max(min(front, 60.0), 40.0)
        gx, gy = s.place(aim, aside(aim))
        c, d = math.cos(th), math.sin(th)
        ax, ay = c * (gx - x) + d * (gy - y), -d * (gx - x) + c * (gy - y)
        return max(min(2 * ay / max(ax * ax + ay * ay, 25.0), TIGHT[0]), TIGHT[1]) if ax > 0 else TIGHT[0] if ay > 0 else TIGHT[1]

    def toward(self, course: float, t: float) -> float:
        """The bend that turns the car into this direction"""
        return max(min(lane.wrap(course - self.soon(t)[2]) / 9.0, TIGHT[0]), TIGHT[1])

    def soon(self, t: float) -> tuple[float, float, float, float, float]:
        """Place, direction, speed and bend when a command that is sent now begins to work: what was sent before is still on its way"""
        x, y, th, v, k = (float(q) for q in self.car.X[:5])
        for dt, bend, gas, side in self.car.plan(t, t + self.car.delay):
            v = self.car.push(v, bend, gas, dt)[0]
            k += ((bend * self.car.X[5 if bend > 0 else 6] + side * self.car.X[7]) * lane.grip(v) - k) * min(dt / lane.LAG, 1.0)
            th += 0.5 * k * v * dt
            x, y = x + math.cos(th) * v * dt, y + math.sin(th) * v * dt
            th += 0.5 * k * v * dt
        return x, y, th, v, k

    def air(self, x: float, y: float, th: float, bends: np.ndarray) -> np.ndarray:
        """For each of these bends: so much air is left between the car and the cards on the next cm (less than 0: it touches one)"""
        step = AHEAD_CM[1] - AHEAD_CM[0]
        way = th + bends[:, None] * AHEAD_CM
        px, py = x + np.cumsum(np.cos(way - bends[:, None] * step / 2), 1) * step, y + np.cumsum(np.sin(way - bends[:, None] * step / 2), 1) * step
        out = np.full(len(bends), 99.0)
        for s in self.spots:
            if s.n < 3:                                                                     # one picture can be wrong
                continue
            c, d = math.cos(s.facing), math.sin(s.facing)
            for q in BODY:
                bx, by = px + q * np.cos(way) - s.x, py + q * np.sin(way) - s.y
                front, left = c * bx + d * by, np.abs(-d * bx + c * by) - card.WIDE / 2
                far = np.hypot(np.maximum(np.maximum(front, -DEEP - front), 0), np.maximum(left, 0))
                far = np.where(far > 0, far, np.maximum(np.maximum(front, -DEEP - front), left))
                out = np.minimum(out, (far - HALF + FAR_LESS * AHEAD_CM).min(1))
        return out

    def choose(self, x: float, y: float, th: float, wish: float) -> tuple[float, float]:
        """The bend nearest to the wished one that keeps away from the cards, and how much air it leaves"""
        bends = np.append(BENDS, wish)
        air = self.air(x, y, th, bends)
        cost = np.abs(bends - wish) / 0.02 + 1.5 * np.maximum(WISH - air, 0) + 40.0 * np.maximum(FREE - air, 0)
        i = int(cost.argmin())
        return float(bends[i]), float(air[i])

    def steer(self, bend: float) -> float:
        """The place of the wheels (0 to 100, the ends -50 and 149) for this bend, with what the car has learned about its own steering"""
        w, X = np.arange(-50.0, 150.0), self.car.X
        table = np.interp(w, lane.WHEEL, lane.BEND)
        real = (table * np.where(table > 0, X[5], X[6]) + np.interp(w, lane.WHEEL, lane.PULL) * X[7]) * lane.grip(float(X[3]))
        return float(w[int(np.abs(real - bend).argmin())])

    def push(self, change: float, dt: float, t: float) -> None:
        """The throttle. If the picture does not change the car stands, although it has throttle: then it gets more and more, and in the end it is stuck"""
        if t < self.back_until:
            self.wheel, self.gas = STRAIGHT, 0x100 - 0x93
            return
        told = [q for q in list(self.car.cmd)[-40:] if q[0] > t - STILL_S]
        if change < STILL and told and min(abs(q[2] - OFF) for q in told) > 8:
            self.still += dt
            self.extra = min(self.extra + 10.0 * dt, 18.0)
            self.base = 0.4 * self.extra
        elif change >= STILL:
            self.still, self.extra = 0.0, max(self.extra - 30.0 * dt, self.base)
        if self.still > STUCK_S:
            self.stop("THE CAR DOES NOT MOVE. IS SOMETHING IN ITS WAY?")
            return
        self.gas = int(round(min(max(self.car.gas(self.speed, self.table) + self.extra, LEAST_GAS), MOST_GAS)))


class Turning:
    """How far did the car turn between two pictures? As turned.py of the race program it looks how far the walls and the furniture above the floor moved. But a thing that is near moves by quickly
    although the car drives straight on, and a card that it passes is very near. So the picture is cut into parts, and those that show a near card do not count"""

    def __init__(self) -> None:
        """Nothing seen yet"""
        f, bend, cx = finder.LENS[:3]
        columns = (cx + f * np.tan(UNROLL * bend) / bend).astype(np.float32)
        self.columns, self.lines = np.repeat(columns[None], 8, 0), np.repeat(np.arange(8, dtype=np.float32)[:, None], len(columns), 1)
        self.last = None

    def see(self, img: np.ndarray, near: list) -> list[float]:
        """The next picture. near: the directions that cards cover (rad, + = left). -> what every part says: rad since the last picture (+ = to the left). Empty: it cannot say"""
        g = cv2.resize(cv2.cvtColor(img[turned.TOP:turned.BOTTOM], cv2.COLOR_BGR2GRAY), (640, 8), interpolation=cv2.INTER_AREA)
        g = cv2.remap(g, self.columns, self.lines, cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 3.0, sigmaY=0.01) - cv2.GaussianBlur(g, (0, 0), 25.0, sigmaY=0.01)
        old, self.last = self.last, g / (g.std(1, keepdims=True) + 4.0)
        if old is None:
            return []
        found = []
        for i in range(MOVES, len(UNROLL) - MOVES - PART + 1, PART // 2):
            if any(-UNROLL[i + PART] < b and -UNROLL[i] > a for a, b in near):
                continue
            r = cv2.matchTemplate(self.last[:, i - MOVES:i + PART + MOVES], old[:, i:i + PART], cv2.TM_CCORR_NORMED)[0]
            j = int(r.argmax())
            if r[j] > ALIKE and 0 < j < len(r) - 1:
                a, b, c = r[j - 1], r[j], r[j + 1]
                found.append(READS * (UNROLL[1] - UNROLL[0]) * (j - MOVES + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0)))      # things move to the right when the car turns left
        return found


class Eyes:
    """Everything the pilot wants to know from a picture"""

    def __init__(self) -> None:
        """Nothing seen yet"""
        self.finder, self.turning, self.small = finder.Finder(), Turning(), None

    def look(self, img: np.ndarray, near: list = ()) -> tuple[list, list[float], float]:
        """near: Pilot.near(). -> the cards [(Seen, Bridge or None)], the readings how far the car turned since the last picture (rad), and how much the picture changed (of 255)"""
        cards = [(s, self.finder.read(img, s)) for s in self.finder.look(img)[:6]]
        near = [*near, *((s.side - half, s.side + half) for s, _ in cards if s.far < NEAR_CM for half in [math.atan(0.5 * card.WIDE / s.far) + 0.05])]
        old, self.small = self.small, cv2.GaussianBlur(cv2.resize(img, (80, 45), interpolation=cv2.INTER_AREA), (0, 0), 1.0).astype(np.float32)
        return cards, self.turning.see(img, near), 99.0 if old is None else float(np.abs(self.small - old).mean())
