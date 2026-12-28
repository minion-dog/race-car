"""From the places of the two hands to steering and gear. Only numbers, no pictures.

The wheel hand moves to the left or right of the place where it was learned: 10 cm = wheels all the way, and around the middle it steers gently. The stick hand moves as on a real gear stick:

    1   3   5      pushed forward, to the screen: the hand gets bigger
    |   |   |
    +---N---+      the middle: no gear, throttle off
    |   |   |
    2   4   6      pulled back, to you: the hand gets smaller

How far a hand moved to the side in cm is computed from its place AND its size: a hand that only comes closer also moves in the picture, away from the middle, but it does not steer."""
import math

FIST = 4.0                                               # radius of a fist (cm)
FULL, STRAIGHT, GENTLE = 10.0, 0.09, 1.4                             # so many cm to the side = all the way; this share around the middle is still straight on; above 1 = a small turn of the hand turns the wheels even less. On 28 Dec, with 8 cm and no GENTLE, the car left the road after 2.5 s
COLUMN = 7.0                                             # cm from one row of gears to the next
INTO, OUT = 0.14, 0.08                                   # the hand must be so much bigger or smaller (logarithm: 0.14 = 15 %) for a gear, and less than that to leave it
HOLD_S, CHANGE_S, CLEAR = 0.10, 0.25, 2.5                # a gear counts after so long; so long the hand must be so close (cm) to another row before it jumps there without N
ROWS = {(-1, 1): 1, (-1, -1): 2, (0, 1): 3, (0, -1): 4, (1, 1): 5, (1, -1): 6}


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


def aside(x, r, rest):
    """cm to the right (in the mirrored picture) of the place where the hand was learned"""
    return ((x - 0.5) / r - (rest.x - 0.5) / rest.r) * FIST


class Wheel:
    """turn: +1 = all the way left, -1 = all the way right (as in manual_car.py)"""

    def __init__(self):
        self.size, self.side, self.cm, self.turn = Smooth(0.6, 0.0), Smooth(2.0, 0.25), 0.0, 0.0

    def see(self, hand, rest, t):
        self.cm = self.side(aside(hand.x, self.size(hand.r, t), rest), t)      # its size is smoothed for long: this hand has no reason to come closer
        share = min(abs(self.cm) / FULL, 1.0)
        self.turn = -math.copysign((max(share - STRAIGHT, 0.0) / (1 - STRAIGHT)) ** GENTLE, self.cm) + 0.0
        return self.turn


class Stick:
    """gear: 0 = N, 1 to 6. side: cm to the right, deep: above 0 = pushed forward"""

    def __init__(self):
        self.size, self.place, self.side, self.deep = Smooth(3.0, 10.0), Smooth(3.0, 0.4), 0.0, 0.0
        self.row = self.column = self.gear = self.meant = 0
        self.since = self.other = None
        self.shut = 0                                    # after a new middle: 1 = the gears in front, -1 = the gears behind do not count yet

    def see(self, hand, rest, t):
        r = self.size(hand.r, t)
        self.side, self.deep = self.place(aside(hand.x, r, rest), t), math.log(r / rest.r)
        near = max(-1, min(1, round(self.side / COLUMN)))
        old = self.row
        if self.row and self.row * self.deep < OUT:
            self.row = 0
        if not self.row and abs(self.deep) > INTO:
            self.row = 1 if self.deep > 0 else -1
        if self.row != old:                              # through the gate: which column it is, is decided here
            self.column, self.other = near, None
        elif self.row and near != self.column and abs(self.side - near * COLUMN) < CLEAR:
            self.other = t if self.other is None else self.other
            if t - self.other >= CHANGE_S:
                self.column, self.other = near, None
        else:
            self.other = None
        if self.row == -self.shut:                       # it was in a gear of the other side: the new middle is right
            self.shut = 0
        meant = ROWS[self.column, self.row] if self.row and self.row != self.shut else 0
        if meant != self.meant:
            self.meant, self.since = meant, t
        if meant == 0 or t - self.since >= HOLD_S:       # out of gear at once, into a gear a moment later
            self.gear = meant
        return self.gear
