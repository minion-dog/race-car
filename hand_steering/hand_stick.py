"""From the places of the two hands to steering and gear. Only numbers, no pictures.

Both hands take hold where they are: hold a hand still for a moment, and there the wheel stands straight, there is the knob of the stick. No hand has to go to a certain place.

The wheel hand (left) moves to the left or right: 10 cm = wheels all the way, and around the middle it steers gently. The stick hand (right) moves the stick through its slots:

    1   3   5              lift the hand
    |   |   |
    +---N---+---+          the middle: no gear, throttle off
    |   |   |   |
    2   4   6   R          lower the hand. R = backwards, it can only be reached from N

The gear stays in when the stick hand is not seen any more, goes down or comes back somewhere else: a stick stays where it was left, too (wish of 29 Dec 2026). Only a hand that comes to rest in another
place of the slots changes it. How far a hand moved is told in cm, from its place AND its size: a hand that only comes closer also moves in the picture, but it does not steer."""
import math

FIST = 4.0                                               # half the width of a hand (cm)
FULL, STRAIGHT, GENTLE = 10.0, 0.12, 1.4                 # so many cm to the side = all the way; this share around the middle is still straight on; above 1 = a small turn of the hand turns the wheels even less. On 28 Dec, with 8 cm and no GENTLE, the car left the road after 2.5 s
WIDE, DEEP, INTO, OUT = 8.5, 9.0, 4.2, 2.9               # cm: from one column of gears to the next; from N to a gear; so far for a gear, and less than that to be in N again
HOLD_S, CHANGE_S, CLEAR = 0.12, 0.20, 3.2                # a new place counts after so long; the next column without N only after so long, and so close to its middle
RUSH, AWAY = 60.0, 17.0                                  # a hand quicker than so many cm/s is on its way, and one so far over or under N has gone: both change nothing
GRIP_S, CALM = 0.25, 0.022                               # held still for so long = it takes hold. Still = moved less than this share of the picture
LOST_S = 0.6                                             # not seen for so long: it has let go, and takes hold anew
UP, LOW, INWARD = 4.0, -4.5, 1.5                         # the wheel hand has let go of the wheel: so many half widths over or under it, or 2.5 over it and so many inwards (hands at the head)
R = -1                                                   # the "gear" backwards
ROWS = {(0, 1): 1, (0, -1): 2, (1, 1): 3, (1, -1): 4, (2, 1): 5, (2, -1): 6, (3, -1): R}
CELLS = {gear: cell for cell, gear in ROWS.items()}


class Smooth:
    """Takes out the trembling: a slow hand is smoothed a lot, a quick one hardly, so nothing comes late. calm: turns a second it lets through at rest, quick: how much more for every unit of speed"""

    def __init__(self, calm, quick):
        self.calm, self.quick, self.x, self.t, self.speed = calm, quick, None, None, 0.0

    def __call__(self, x, t):
        if self.x is None or not 0 < t - self.t < 0.5:
            self.x, self.speed = x, 0.0
        else:
            dt = t - self.t
            share = lambda f: 1 / (1 + 1 / (2 * math.pi * f * dt))
            self.speed += share(2.0) * ((x - self.x) / dt - self.speed)
            self.x += share(self.calm + self.quick * abs(self.speed)) * (x - self.x)
        self.t = t
        return self.x


class Grip:
    """A hand takes hold where it is held still. rest: that place, None = it holds nothing yet"""

    def __init__(self):
        self.rest, self.t, self.places = None, -9.0, []

    def holds(self, hand, t):
        if t - self.t > LOST_S:
            self.rest, self.places = None, []
        self.t = t
        if self.rest is None:
            self.places = [q for q in self.places if t - q[0] <= GRIP_S + 0.2] + [(t, hand)]
            x, y = hand[:2]
            while math.hypot(self.places[0][1].x - x, self.places[0][1].y - y) > CALM:      # it has moved since then
                self.places.pop(0)
            if t - self.places[0][0] < GRIP_S:
                return False
            self.rest = hand._replace(**{k: sorted(getattr(q[1], k) for q in self.places)[len(self.places) // 2] for k in "xyr"})
            self.fresh = True
        return True


def aside(x, r, rest):
    """cm to the right (in the mirrored picture) of the place where the hand took hold. Its size counts only half: the size that is seen trembles by a tenth, also while the hand is still, and that alone would steer"""
    r = math.sqrt(r * rest.r)
    return ((x - 0.5) / r - (rest.x - 0.5) / rest.r) * FIST


class Wheel:
    """turn: +1 = all the way left, -1 = all the way right (as in manual_car.py)"""

    def __init__(self):
        self.grip, self.cm, self.turn, self.away = Grip(), 0.0, 0.0, False

    @property
    def rest(self):
        return self.grip.rest

    def see(self, hand, t):
        """-> does the hand hold the wheel?"""
        new = self.rest is None or t - self.grip.t > LOST_S
        if not self.grip.holds(hand, t):
            self.cm = self.turn = 0.0
            return False
        if new:
            self.size, self.side = Smooth(0.6, 0.0), Smooth(2.0, 0.25)
        up, inward = (self.rest.y - hand.y) / self.rest.r, (hand.x - self.rest.x) / self.rest.r
        self.away = up > UP or up < LOW or up > 2.5 and inward > INWARD
        if self.away:
            return False
        self.cm = self.side(aside(hand.x, self.size(hand.r, t), self.rest), t)      # its size is smoothed for long: this hand has no reason to come closer
        share = min(abs(self.cm) / FULL, 1.0)
        self.turn = -math.copysign((max(share - STRAIGHT, 0.0) / (1 - STRAIGHT)) ** GENTLE, self.cm) + 0.0
        return True


class Stick:
    """gear: 0 = N, 1 to 6, R = backwards. x: where the hand is, from column 0 to 3; up: so many cm over N"""

    def __init__(self):
        self.grip, self.x, self.up, self.gear, self.cell = Grip(), 1.0, 0.0, 0, (1, 0)
        self.meant, self.since, self.shut = (1, 0), 0.0, False      # shut: it wants to go between R and forwards without N, so N first

    @property
    def row(self):
        return self.cell[1]

    def see(self, hand, t):
        new = self.grip.rest is None or t - self.grip.t > LOST_S
        if not self.grip.holds(hand, t):
            return self.gear
        if new:                                          # it takes the stick where it stands: the gear that is in stays in
            self.size, self.across, self.high = Smooth(0.8, 0.0), Smooth(3.0, 0.3), Smooth(3.0, 0.3)
            self.from_x, self.from_up = self.cell[0], self.cell[1] * 0.75 * DEEP
            self.meant, self.since = self.cell, t
        rest = self.grip.rest
        r = self.size(hand.r, t)
        x, up = self.across(aside(hand.x, r, rest), t), self.high((rest.y - hand.y) / r * FIST, t)
        self.x, self.up = min(max(self.from_x + x / WIDE, -0.4), 3.4), self.from_up + up
        if self.x in (-0.4, 3.4):                        # pushed against the edge of the plate: the hand slides along it, so the way back is not longer
            self.from_x = self.x - x / WIDE
        if math.hypot(self.across.speed, self.high.speed) > RUSH or abs(self.up) > AWAY:
            self.since = t
            return self.gear
        column, row = self.cell
        near = max(0, min(3, round(self.x)))
        if row and row * self.up < OUT:
            row = 0
        if not row:
            row = 1 if self.up > INTO else -1 if self.up < -INTO else 0
        if not self.cell[1]:                             # from N into the column where the hand is; one that trembles between two columns stays in one
            column = near if abs(self.x - column) > 0.6 else column
        elif near != column and abs(self.x - near) * WIDE < CLEAR:
            column = near
        cell = (column, row)
        if cell != self.meant:
            self.meant, self.since = cell, t
        if cell != self.cell and t - self.since >= (CHANGE_S if row and self.cell[1] == row else HOLD_S):
            old, self.cell = ROWS.get(self.cell, 0), cell
            new = ROWS.get(cell, 0)
            self.shut = bool(row) and (self.shut or old and R in (old, new) and old != new)      # never from forwards to backwards while it drives
            self.gear = 0 if self.shut else new
        return self.gear