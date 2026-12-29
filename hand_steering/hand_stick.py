"""From the places of the two hands to steering and gear. Only numbers, no pictures.

The wheel hand moves to the left or right of the place where it was learned: 10 cm = wheels all the way, and around the middle it steers gently. The stick hand moves over big boxes in the picture, and where it is, that gear is in:

    +---+---+---+
    | 1 | 3 | 5 |          the hand is lifted
    +---+---+---+---+
    |       N       |      in the middle: no gear, throttle off
    +---+---+---+---+
    | 2 | 4 | 6 | R |      the hand is lowered. R = backwards, it can only be reached from N
    +---+---+---+---+

Until 29 Dec 2026 a gear was "closer to the camera" or "further away". In a real try the hand went up, down and sideways all over the picture, but its size changed by 13 % at most and 15 % were needed: no gear came.

How far a hand moved to the side in cm is computed from its place AND its size: a hand that only comes closer also moves in the picture, away from the middle, but it does not steer."""
import math

FIST = 4.0                                               # radius of a fist (cm)
FULL, STRAIGHT, GENTLE = 10.0, 0.09, 1.4                             # so many cm to the side = all the way; this share around the middle is still straight on; above 1 = a small turn of the hand turns the wheels even less. On 28 Dec, with 8 cm and no GENTLE, the car left the road after 2.5 s
COLUMNS, WIDE = (0.605, 0.715, 0.825, 0.935), 0.11      # the middles of the four columns of boxes and the width of a box, in shares of the width of the picture. A fist is 0.08 to 0.11 wide
N_AT, N_HALF, HIGH = 0.345, 0.055, 0.12                  # the middle of the row N, half its height, and the height of the boxes over and under it
INTO, OUT = N_HALF, 0.038                                # the hand must be so far over or under the middle for a gear, and less than that to leave it
HOLD_S, CHANGE_S, CLEAR = 0.12, 0.20, 0.042              # a gear counts after so long; so long the hand must be so close to the middle of another column before the gear changes without N
R = -1                                                   # the "gear" backwards
ROWS = {(0, 1): 1, (0, -1): 2, (1, 1): 3, (1, -1): 4, (2, 1): 5, (2, -1): 6, (3, -1): R}


def box(column, row):
    """Where a gear is in the picture: x, y, x, y in shares of its width. row: 1 = up, -1 = down"""
    x, y = COLUMNS[column] - WIDE / 2, N_AT - N_HALF - HIGH if row > 0 else N_AT + N_HALF
    return x, y, x + WIDE, y + HIGH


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
    """gear: 0 = N, 1 to 6, R = backwards. x: where the hand is, up: so far over the middle of N (shares of the width of the picture)"""

    def __init__(self):
        self.across, self.high, self.x, self.up = Smooth(3.0, 12.0), Smooth(3.0, 12.0), COLUMNS[1], 0.0
        self.row = self.gear = self.meant = 0
        self.column, self.since, self.other, self.shut = 1, None, None, False      # shut: it came from R or wants to go there without N, so N first

    def see(self, hand, t):
        self.x, self.up = self.across(hand.x, t), N_AT - self.high(hand.y, t)
        near = max(0, min(len(COLUMNS) - 1, round((self.x - COLUMNS[0]) / WIDE)))
        if self.row and self.row * self.up < OUT:
            self.row = 0
        if not self.row:
            self.shut = False
            self.row = 1 if self.up > INTO else -1 if self.up < -INTO else 0
        if self.gear == 0:                               # still on its way: the column where it stops counts
            self.column, self.other = near if abs(self.x - COLUMNS[self.column]) > WIDE / 2 + 0.012 else self.column, None      # a hand that trembles on the line between two boxes stays in one
        elif near == self.column or abs(self.x - COLUMNS[near]) > CLEAR:
            self.other = None
        else:
            self.other = t if self.other is None else self.other
            if t - self.other >= CHANGE_S:
                self.shut = self.shut or R in (self.gear, ROWS.get((near, self.row)))      # never from forwards to backwards while it drives
                self.column, self.other = near, None
        meant = 0 if self.shut or not self.row else ROWS.get((self.column, self.row), 0)
        if meant != self.meant:
            self.meant, self.since = meant, t
        if meant == 0 or t - self.since >= HOLD_S:       # out of gear at once, into a gear a moment later
            self.gear = meant
        return self.gear
