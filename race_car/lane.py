"""The road, learned only from the car's own camera while it drives. Nothing about any board is stored in advance.  Written from zero, 25 Dec 2026.

The dashes are the landmarks. Every picture shows some of them. Those the car already knows tell it how it moved; new ones further along are added to the
chain of dashes. So the car always knows the road behind it and as far ahead as it has seen, also when the line leaves the picture for a moment.
When the car has come round once, survey.py and road.py work out the whole road from everything it saw in that lap, and know() puts it here: from then on it is a ring.

    lane = Lane()
    lane.command(t, steer_byte, gas_byte)       every command that is sent
    lane.see(t, dashes, lines, walls, chain)    every picture: dashes [(u, v, scale, length, ink)], lines [(u, v)], walls mask, chain = first dashes of eyes.middle_line
    lane.X                                      x, y, direction of the rear axle, speed, bend ...  (cm, rad; axes of the car's own map)
    lane.path(back, ahead)                      the middle line around the car: x, y, direction, bend (+ = left), how much of it was really seen"""
import math
from collections import deque

import cv2
import numpy as np

import scan

# this car: steering table (1/cm, + = left), time from command to effect; the lens and where it sits on the car
WHEEL = np.array([-50, -10, 5, 15, 25, 32, 38, 43, 47, 53, 57, 62, 68, 75, 83, 91, 100, 112, 126, 149], float)      # 0..100 = steering byte 0x40..0xC0; the ends are the bytes 0x00 and 0xFF
BEND = np.array([0.0690, 0.0688, 0.0575, 0.0410, 0.0300, 0.0200, 0.0125, 0.0015, -0.0010, -0.0012, -0.0050, -0.0235, -0.0315, -0.0410, -0.0520, -0.0655, -0.0770, -0.0850, -0.0875, -0.0910])     # so sharply it turns at 20 cm/s: fitted to how far
                                                                                    # the walls turned in 11 real drives of 25 Dec. From 43 to 57 the wheels hardly follow: there is play around straight
PULL = np.array([0.37, 0.40, 0.63, 0.65, 0.74, 0.80, 0.94, 0.40, 0.23, 0.20, 0.75, 1.05, 1.00, 1.05, 1.07, 1.05, 1.06, 1.22, 1.17, 1.00])       # a bump can leave the wheels crooked: then it pulls to one side (since 25 Dec 11:50 to the right,
                                                                                    # -0.0175), and that changes the bend by so much at every place of the wheels (6 real drives)
                                                                                    # Byte 0x88 (0.75, was 0.34): held wheels there turn today's car by -0.022, not -0.013; too small a number made a gentle right bend jump over the play and swing (26 Dec)
FAST = 95.0                                                                         # the faster, the less it turns: half as much at this speed as when it crawls
STRENGTH = 1.0, 1.0                                                                 # today's strength of the steering, left and right: from drive to drive it is within 5 % of the table; it learns that and the pull in the first metres
STEERS = np.array([0.85, 0.85, -0.03]), np.array([1.2, 1.2, 0.03])                  # it is never further off than this
PULLS = -0.013                                                                      # with this pull it begins: between the car before the bump (0) and after it (-0.0175), so it is never far off in the first 40 cm
UNSURE = np.array([0.05, 0.05, 0.010]) ** 2                                         # how much strength left, strength right and pull (1/cm) can be off before it drove
DELAY, LAG = 0.14, 0.04
BRAKE_S, REVERSE_S, REVERSE = 0.20, 0.45, 0.55                                      # throttle backwards: it brakes until it stands and then rolls backwards: how slowly (s), and how fast compared with forwards (measured in 41 brakings on 25 Dec)
GAS_LATER, UP_S, DOWN_S, FREE_S = 0.02, 0.40, 0.34, 0.07                                          # the throttle works a little later than the steering; so slowly the car gets faster, slower with a weaker throttle, slower without any (s): fitted to the way on the map in six real races, 25 and 26 Dec
GAS = np.array([0x88, 0x89, 0x8D, 0x8F, 0x91, 0x93, 0x95, 0x97, 0x99, 0x9B, 0x9D, 0x9F, 0xA2, 0xA6, 0xAC, 0xB4], float)
SPEED = np.array([0, 2.0, 9.6, 14.6, 19.7, 25.2, 29.8, 35.0, 39.1, 42.3, 45.4, 51.4, 59.1, 66.1, 73.8, 83.8])                                                       # cm/s, straight ahead: measured from the floor on seven real drives of 25 Dec; from drive to drive 10 % more or less
MOST_GAS, ABOVE, ABOVE_MOST, ABOVE_RATE = 0xC8, 0.4, 2.0, 0.04                       # over the last throttle of the table nobody has measured anything, and a weak car needs more: up to here it may go. So many cm/s it expects of every step at first (before it: 1.25),
                                                                                    # at most so many; what a step really gives it learns from the floor while it drives with it
KEEP_BEND = np.array([-0.0910, -0.0770, -0.0520, -0.0302, 0.0, 0.0214, 0.0460, 0.0613, 0.0690])
KEEP_V = np.array([0.66, 0.66, 0.76, 0.87, 1.0, 0.90, 0.80, 0.74, 0.74])                                                                                             # share of the speed that is left in a bend if it costs as much as it can (rub = 1)
RUB, RUBS = 0.3, (0.0, 1.5)                                                         # in the six races a bend cost much less than that: it begins with so much of it
STOPS = np.array([-0.0910, -0.0770, 0.0613, 0.0690]), np.array([1.0, 0.0, 0.0, 1.0])     # but wheels that are turned as far as they go rub. That does not cost a share of the speed, it holds the car: from the bytes 0x40 and 0xC0 outwards more and more
HOLDS, HOLDS_MOST, HOLDS_RATE = (9.0, 18.0), 45.0, 0.06                             # full left, full right: so much of the speed that the throttle stands for (cm/s) is eaten up. Two cars, 440 moments: 7 to 16 and 14 to 28, so it learns that while it drives
STICKS = np.array([-0.0910, -0.0770, -0.0655, -0.0520, -0.0410, -0.0235, -0.0050, 0.0050, 0.0300, 0.0500, 0.0690]), np.array([2.0, 13.0, 13.0, 11.0, 8.0, 4.0, 0.0, 0.0, 3.0, 5.0, 1.0])      # and turned wheels hold the car long before their stop (cm/s, like HOLDS):
STICKS_MOST, STICKS_RATE, WEAK = 2.0, 0.04, 40.0                                    # with a weak throttle that is almost all of its speed. 23 real drives, 5 cars: half right it crawled with 5 to 10 cm/s where the table said 20 to 25, up to 1.7 s in one bend of the
                                                                                    # warm-up lap. How much it is today (0 to STICKS_MOST times the table) it learns with throttles for less than WEAK cm/s
LENS = [290.0, 0.50, 322.0, 180.0, 0.0500, -0.0050, 3.38, 0.0]                     # zoom, bend, middle column and row, tilt up, roll (rad), height (cm). The tilt is only where the search begins: it changes when somebody
                                                                                    # touches the camera (1.4 degrees between two drives on 25 Dec), so it is measured in every drive: Survey.tilt()
                                                                                    # The last number: so far to the left of where the car drives it looks (rad). After a knock that was 4 degrees, and the car believed it stood askew all the time
AHEAD = 3.0                                                                         # the lens is this far ahead of the rear axle (cm)
NOISE = np.array([0.8, 0.8, 0.10, 0.0, 0.01, 0.004, 0.004, 0.0006]) ** 2              # what the movement model does not know, per second. Strength and pull stay the same in a drive
SPEED_NOISE, FLOOR_ERR, FLOOR_GATE = 30.0, 0.32, 4.0                                  # what the commands do not say about the speed (cm/s per root second); how exactly the way is read from the floor (cm); further off than so many times this: a wrong reading
TURN_ERR = (0.008, 0.06)                                                            # the turning read from the walls: rad a picture, and share of it
TILTS, ROLLS, YAWS = (-0.04, 0.14), (-0.08, 0.08), (-0.18, 0.18)                                       # it is never tilted up or turned sideways further than this (rad)
PITCH_ERR = 0.006                                                                   # the car nods: one error for all distances in a picture (rad)
KEEP = 0.85
WIDE_STEP, WIDE_N = 3.0, 1024                                                       # the width of the road is kept for every 3 cm of it
SEE_NEW, SEE_OLD = 32.0, 36.0                                                       # new dashes up to this far away, known ones up to this far (cm)
CELL, NEAR, SIDE, GX, GY = 0.25, 3.0, 34.0, 160, 272                                # the floor in front of the camera from above, to follow the solid lines: cells of 2.5 mm, first row (cm ahead), cm to each side, rows, columns
FINE = 3.2                                                                          # the road is smoothed over so many cm where a solid line shows its shape
FORE_N, FORE_S = 512, 2.5                                                           # the middle of the road as the solid lines say it: one place for every cm; so long it is kept (s)
FLAT = 0.04                                                                          # nobody has seen how it goes on: at most this bend (1/cm). 51 real first laps: where the known road ended in a bend, the road 12 cm further on lay 5.9 cm (median) beside that bend, 4.2 beside this one
HALF = 5.8                                                                          # half a lane before the solid lines were measured (cm)
BESIDE = 17.0                                                                       # a dash that was seen from nearer than this is surely one, also when it lies at the side: in a U-turn they all do (cm)
BACK_CM = 15.0                                                                      # past the last dash the middle comes back to where the solid lines say it is within so many cm
WELL = 0.8                                                                          # so well the next dash must carry the chain on (0 = in the usual distance and direction, 0.8 = turned by 45 degrees)
NEIGHBOUR = 11.0                                                                    # dashes nearer to each other than this need no solid line to show the road between them (cm)
TIGHTEST = 7.5                                                                      # radius of the tightest bend the middle of a road has (cm)
WIDEST = 14.5                                                                       # in a corner a solid line may run so far beside the dashes (cm)
ON_CM, APART, BETTER, LAID = 4.0, 7.0, 5.0, 2.5                                     # the believed road against the one of a moment ago, from so many cm ahead of the rear axle on: another one if it lies so far beside it (cm); the old one must fit so much better to the map of scan.py; a dash that lies further beside it (cm) is none of it
ENDS = 20.0                                                                         # a solid line that goes on is seen at least so far ahead of the camera (cm)
BLIND_S = 1.5                                                                       # without a dash for no longer than this it still knows on which side of the solid line its road lies (s)
LAID_S = 0.5                                                                        # so long the places that come from memory count when no solid line shows them again (s)
TRUST = 0.3                                                                         # when fewer of the dashes near the car lie where they should, the road is not worth remembering
GOOD = 0.5                                                                          # and it is kept for later only when more than so many of them do
WIDER = True                                                                        # a road with more room on a side: where no solid line lies near the dashes for long, but one further away all the time, that one is followed and measured. False: as in version 16, it was never followed
USUAL, OPEN, FARTHEST = 9.6, 9.2, 20.5                                              # beside the dashes the line of a usual road lies up to so far away (cm; the widest real one had 8.5, up to 9.6 was always allowed), the one of a wide road further than the second and up to the third
BACK_N = 4                                                                          # a near line beside the next so many places (3 cm each), and nothing else: here the road is not wider any more
PROOF_CM, PROOF_N, PROOF = 20.0, 6, 0.8                                              # it is believed after so many cm of way (before that nobody knows how the camera sits), when it was the first line beside so many places of the road (3 cm each) and beside this share of all places that were looked at
ROWS = True                                                                         # a second row of dashes beside the chain (a road with three lanes): once it is known none of its dashes comes into the chain. False: as in version 16, in a tight bend the chain could jump over
ROW, ROW_N, ROW_SHARE = (5.0, 11.0, 4.5), 5, 0.6                                     # it lies so far beside the chain and at least so far inside the solid line there (cm), so only on a side with more room (open); seen beside so many dashes, and beside this share of the piece from the first to the last of them
FAN = (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6)
ZIG = np.array(FAN)                                                                    # cells across a line, the nearest first


def floor(u, v, q=LENS):
    """picture (column, row) -> cm ahead of the camera, cm to its left, as the car drives (not as the camera looks); nan above the floor"""
    f, w, cx, cy, p, roll, h, yaw = q
    du, dv = np.asarray(u, float) - cx, np.asarray(v, float) - cy
    c, s = math.cos(roll), math.sin(roll)
    du, dv = c * du + s * dv, -s * du + c * dv
    r = np.maximum(np.hypot(du, dv), 1e-6)
    a = np.arctan(w * r / f) / w
    rt, dn, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
    down = dn * math.cos(p) - z * math.sin(p)
    k = np.where(down > 0.03, h / np.maximum(down, 0.03), np.nan)
    a, b, c, s = (z * math.cos(p) + dn * math.sin(p)) * k, -rt * k, math.cos(yaw), math.sin(yaw)
    return c * a - s * b, s * a + c * b


def picture(x, y, q=LENS):
    """The other way round: cm ahead of the camera, cm left -> column, row"""
    f, w, cx, cy, p, roll, h, yaw = q
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = math.cos(yaw) * x + math.sin(yaw) * y, math.cos(yaw) * y - math.sin(yaw) * x
    z, dn, rt = x * math.cos(p) - h * math.sin(p), x * math.sin(p) + h * math.cos(p), -y
    flat = np.maximum(np.hypot(rt, dn), 1e-9)
    r = np.tan(np.minimum(np.arctan2(flat, z) * w, 1.5)) * f / w
    du, dv = r * rt / flat, r * dn / flat
    c, s = math.cos(roll), math.sin(roll)
    return cx + c * du - s * dv, cy + s * du + c * dv


EVERY = {}                                                                          # the floor for every pixel, for the tilt of now


def every():
    """floor() for every pixel of the picture"""
    if EVERY.get("sits") != LENS[4:]:
        v, u = np.mgrid[0:360, 0:640]
        EVERY.update(sits=LENS[4:], floor=[q.astype(np.float32) for q in floor(u, v)])
    return EVERY["floor"]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def grip(v):
    """Share of the bend that is left at speed v; 1 at 20 cm/s"""
    return (1 + (20.0 / FAST) ** 2) / (1 + (v / FAST) ** 2)


class Car:
    """x, y, direction, speed, bend now, strength of left steering, of right steering, pull to one side - and how sure all that is (Kalman filter)."""

    def __init__(self, delay=DELAY, table=BEND):
        self.delay, self.table = delay, np.asarray(table, float)
        self.cmd = deque([(-1e9, 0x80, 0x80)], 3000)
        self.reset()

    def reset(self):
        self.t, self.power, self.rub, self.roll = None, 1.0, RUB, 0.0                # power = how fast the car is just now compared with the table (battery, floor); rub = how much a bend costs, compared with the table
        self.holds = list(HOLDS)                                                     # what the rubbing at the stops eats up, left and right
        self.stick = 1.0                                                             # and turned wheels before that, compared with the table STICKS
        self.above = ABOVE                                                           # what every step of the throttle over the table gives (cm/s)
        self.way, self.gone, self.bent, self.unsure = 0.0, 0.0, 0.0, np.diag([0.09, 100.0])     # cm read from the floor and not yet believed; cm driven and rad turned in the last picture; how unsure way and speed are
        self.odd = 0                                                                 # so many readings of the floor in a row that cannot be
        self.X = np.array([0, 0, 0, 0, 0, *STRENGTH, PULLS], float)
        self.P = np.diag([1e-6, 1e-6, 1e-6, 1.0, 1e-5, *UNSURE])

    def plan(self, a, b):
        """What works between a and b, in pieces of about 20 ms: [(dt, bend of the table (1/cm), throttle, how much a pull of 1 changes this bend)]"""
        k = max(1, int(math.ceil((b - a) / 0.02 - 1e-6)))
        dt, out, j = (b - a) / k, [], len(self.cmd) - 1
        i = j
        for q in range(k - 1, -1, -1):
            t = a + (q + 0.5) * dt - self.delay
            while j > 0 and self.cmd[j][0] > t:
                j -= 1
            while i > 0 and self.cmd[i][0] > t - GAS_LATER:
                i -= 1
            wheel = (self.cmd[j][1] - 64) / 1.28
            out.append((dt, float(np.interp(wheel, WHEEL, self.table)), self.cmd[i][2], float(np.interp(wheel, WHEEL, PULL))))
        return out[::-1]

    def push(self, v, bend, gas, dt):
        """The speed after dt, and how much of the old one is still in it"""
        if gas < 0x78:                                                               # backwards: it brakes, then it rolls back
            goal, e = -REVERSE * self.power * float(np.interp(0x100 - gas, GAS, SPEED)), math.exp(-dt / (BRAKE_S if v > 0 else REVERSE_S))
            return goal + (v - goal) * e, e
        goal = 0.0 if gas <= 0x88 else self.top(gas, bend)
        e = math.exp(-dt / (UP_S if abs(goal) > abs(v) else DOWN_S if gas > 0x88 else FREE_S))
        return goal + (v - goal) * e, e

    def back(self, t):
        """Was it told to roll backwards a moment ago?"""
        for q in reversed(list(self.cmd)):                                           # a copy: the other thread sends commands meanwhile
            if q[2] < 0x78 and q[0] <= t:
                return True
            if q[0] < t - 0.6:
                return False
        return False

    def left(self, bend):
        """Share of the speed that is left in this bend (1/cm of the table: the place of the wheels)"""
        return max(1 - (1 - float(np.interp(bend, KEEP_BEND, KEEP_V))) * self.rub, 0.25)

    def held(self, bend):
        """So much of the speed the throttle stands for is eaten up because the wheels rub at their stop"""
        return float(np.interp(bend, *STOPS)) * self.holds[0 if bend > 0 else 1] + self.stick * float(np.interp(bend, *STICKS))

    def top(self, gas, bend):
        """The speed it comes to with this throttle and these wheels"""
        return self.power * max((float(np.interp(gas, GAS, SPEED)) + self.above * max(gas - GAS[-1], 0.0)) * self.left(bend) - self.held(bend), 0.0)

    def gas(self, v, bend):
        """The throttle for this speed with these wheels"""
        v = (v / self.power + self.held(bend)) / self.left(bend)
        return float(np.interp(v, SPEED, GAS)) + max(v - SPEED[-1], 0.0) / max(self.above, 0.25)

    def drive(self, v, t, way):
        """How far the car drove since the last picture and how fast it is now: what the commands make of the speed v, put right by the way that was read from the floor (cm, or None)"""
        went, P = 0.0, self.unsure
        for dt, bend, gas, side in self.plan(self.t, t):
            new, e = self.push(v, bend, gas, dt)
            F = np.array([[1.0, 0.5 * dt * (1 + e)], [0.0, e]])
            went, v = went + 0.5 * (v + new) * dt, new
            P = F @ P @ F.T
            P[0, 0], P[1, 1] = P[0, 0] + 0.02 * dt, P[1, 1] + SPEED_NOISE ** 2 * dt
        self.odd = self.odd + 1 if way is not None and self.odd < 2 and abs(way - went) > FLOOR_GATE * math.sqrt(P[0, 0] + FLOOR_ERR ** 2 + getattr(way, "err", 0.0) ** 2) else 0
        if way is None or self.odd:
            self.way, P[0, 0], P[0, 1], P[1, 0] = 0.0, 0.09, 0.0, 0.0                # nothing read: from here on it counts anew
        else:
            off = self.way + way - went                                              # the nodding of the car moves the floor to and fro: only what adds up over some pictures counts
            K = P[:, 0] / (P[0, 0] + FLOOR_ERR ** 2 + getattr(way, "err", 0.0) ** 2)
            dv = float(np.clip(K[1] * off, -15.0, 15.0))
            went, v = went + K[0] * off, v + dv
            if v < 0 and not self.back(t):                                           # nobody told it to roll backwards
                v = 0.0
            P, self.way = P - np.outer(K, P[0]), off - K[0] * off
            self.learn(dv, bend, gas, v)
        self.unsure, self.gone = 0.5 * (P + P.T), went
        return went, v

    def learn(self, dv, bend, gas, v):
        """The floor says the car is dv faster than it should be with these commands: on a straight the car is stronger than thought, in a bend it loses less"""
        self.roll = self.roll + 0.034 if gas > 0x88 else 0.0
        if float(np.interp(bend, *STOPS)) > 0.5:                                     # the wheels are at their stop. dv in one picture: in the end it would be UP_S / 0.034 times as much
            if self.roll > 0.25:
                i = 0 if bend > 0 else 1
                self.holds[i] = min(max(self.holds[i] - HOLDS_RATE * max(-3.0, min(3.0, dv)) * UP_S / 0.034 / self.power, 0.0), HOLDS_MOST)
        elif float(np.interp(bend, *STICKS)) > 2.5 and float(np.interp(gas, GAS, SPEED)) < WEAK:      # also when it hardly rolls: just then it has to learn
            if self.roll > 0.4:
                self.stick = min(max(self.stick - STICKS_RATE * max(-3.0, min(3.0, dv)) * UP_S / 0.034 / self.power / float(np.interp(bend, *STICKS)), 0.0), STICKS_MOST)
        elif self.roll > 0.8 and gas > GAS[-1] + 2:                                  # more throttle than the table knows: what does it give?
            self.above = min(max(self.above + ABOVE_RATE * max(-3.0, min(3.0, dv)) * UP_S / 0.034 / self.power / (gas - GAS[-1]), 0.0), ABOVE_MOST)
        elif self.roll > 0.8 and v > 8.0:
            e = 0.10 * max(-3.0, min(3.0, dv)) / max(v, 15.0)
            if abs(bend) < 0.025:
                self.power = min(1.35, max(0.7, self.power * (1 + e)))
            else:
                self.rub = min(RUBS[1], max(RUBS[0], self.rub - 1.5 * e))

    def move(self, t, turn=None, way=None):
        """On to time t. turn = how far the walls say the car turned since the last picture (rad), or None; way = how far the floor says it drove (cm), or None"""
        if self.t is None:
            self.t = t
        if t <= self.t:
            return
        X, P, th = self.X, self.P, self.X[2]
        P[3], P[:, 3] = 0.0, 0.0                                                     # the speed comes from the floor and the commands, not from the dashes
        whole, rest = t - self.t, None
        (gone, speed), way = self.drive(X[3], t, way), 0.0
        X[3] = gone / whole
        if turn is not None and whole > 0.1:
            k, bent = X[4], 0.0
            for dt, bend, gas, side in self.plan(self.t, t):
                k += ((bend * X[5 if bend > 0 else 6] + side * X[7]) * grip(X[3]) - k) * min(dt / LAG, 1.0)
                bent += k * X[3] * dt
            rest = turn - bent
        for dt, bend, gas, side in self.plan(self.t, t):
            a = min(dt / LAG, 1.0)
            g = 5 if bend > 0 else 6
            bend, side = bend * grip(X[3]), side * grip(X[3])
            k = X[4] + (bend * X[g] + side * X[7] - X[4]) * a
            d = X[3] * dt
            da = k * d if turn is None else turn * dt / whole if rest is None else k * d + rest * dt / whole
            m = X[2] + 0.5 * da
            c, s = math.cos(m), math.sin(m)
            F = np.eye(8)
            F[4, 4], F[4, g], F[4, 7] = 1 - a, a * bend, a * side
            F[0, 2], F[1, 2] = -d * s, d * c
            if turn is None:
                hk = 0.5 * d * d
                F[0, 3], F[1, 3], F[2, 3] = dt * c - 0.5 * k * d * dt * s, dt * s + 0.5 * k * d * dt * c, k * dt
                for j in (4, g, 7):
                    F[0, j], F[1, j], F[2, j] = -hk * s * F[4, j], hk * c * F[4, j], d * F[4, j]
            else:
                F[0, 3], F[1, 3] = dt * c, dt * s
            X[0] += d * c
            X[1] += d * s
            X[2] += da
            way += d
            X[4] = k
            still = 0.15 if abs(X[3]) < 2.0 else 1.0                                      # a standing car does not turn or slip
            P = F @ P @ F.T
            N = NOISE * dt * np.array([still, still, still, 1, 1, 1, 1, 1])
            if turn is not None:
                N[2] = (TURN_ERR[0] ** 2 + (TURN_ERR[1] * turn) ** 2) * dt / whole
            P[range(8), range(8)] += N
        X[3] = min(max(speed, -60.0), 95.0)
        X[5:8] = np.clip(X[5:8], *STEERS)
        self.P, self.t, self.bent = 0.5 * (P + P.T), t, float(X[2] - th)
        if turn is not None and self.steers(way, turn / way - X[4] if abs(way) > 0.25 else 0.0, P[4, 4]):             # the walls also say how much the car bends now
            H = np.zeros((1, 8))
            H[0, 4] = 1.0
            r = (TURN_ERR[0] + TURN_ERR[1] * abs(turn)) / abs(way) + 0.004
            self.correct(H, np.array([turn / way - X[4]]), np.array([[r * r]]))

    def steers(self, way, off, sure):
        """Does this picture say anything about the steering? Not while the car hangs, slides, is pulled back or is carried"""
        return abs(way) > 0.25 and self.X[3] > 7.0 and self.cmd[-1][2] > 0x88 and abs(off) < 0.012 + 3.0 * math.sqrt(sure + 0.012 ** 2)

    def world(self, x, y):
        """points in cm ahead of the camera / left -> map"""
        c, s = math.cos(self.X[2]), math.sin(self.X[2])
        return self.X[0] + c * (x + AHEAD) - s * y, self.X[1] + s * (x + AHEAD) + c * y

    def correct(self, H, r, R, gate=None):
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.X += K @ r
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.X[5:8] = np.clip(self.X[5:8], *STEERS)


def spread(x, y):
    """How exactly a dash is seen: along the line of sight, across it (cm), and the direction of sight"""
    r = np.hypot(x, y)
    return 0.30 + 0.0022 * r * r, 0.22 + 0.018 * r, np.arctan2(y, x), r


def heading(x, y):
    """Direction of a line of points at each of them (unit vector), smoothed over 5 points"""
    p, q = np.array([x, y], float), np.empty((2, len(x) + 4))
    q[:, 3:-3] = p[:, 2:] - p[:, :-2]
    q[:, :3], q[:, -3:] = 2 * (p[:, 1:2] - p[:, :1]), 2 * (p[:, -1:] - p[:, -2:-1])
    q = q[:, 4:] + q[:, 3:-1] + q[:, 2:-2] + q[:, 1:-3] + q[:, :-4]
    return q / np.maximum(np.hypot(q[0], q[1]), 1e-6)


class Lane:
    def __init__(self, delay=DELAY, table=BEND):
        self.car = Car(delay, table)
        self.tables()
        self.reset()

    def tables(self):
        self.FX, self.FY = every()
        a, b = np.mgrid[0:GX, 0:GY]
        u, v = (q.astype(int) for q in picture(NEAR + a * CELL, SIDE - b * CELL))
        self.cells = np.where((u >= 0) & (u < 640) & (v >= 0) & (v < 360), v * 640 + u, 0)        # pixel 0 is above the floor: never ink
        low = LENS[3] + LENS[0] * math.tan(LENS[4]) + 11                              # above this row nobody looks for ink
        self.eye = (AHEAD + NEAR + a * CELL)[::2, ::2], (SIDE - b * CELL)[::2, ::2], ((self.cells > 0) & (v > low))[::2, ::2]
        self.new_map()                                                               # what is in the old one was put down with another lens

    def tilted(self, tilt, roll, scale=1.0, yaw=None):
        """The camera sits differently than was believed: so far up it looks, so far it is turned sideways (rad). When it looks up more: every dash lies further away. What is in the picture goes where it is seen now, what is behind the car is as much further as the way was longer"""
        old = list(LENS)
        LENS[4:6] = min(max(tilt, TILTS[0]), TILTS[1]), min(max(roll, ROLLS[0]), ROLLS[1])
        if yaw is not None:
            LENS[7] = min(max(yaw, YAWS[0]), YAWS[1])
        self.tables()
        if len(self.p) < 2 or self.ring is not None:
            return

        def move(q):
            a, b = self.to_car(np.asarray(q, float).reshape(-1, 2).T)
            a = a - AHEAD
            x, y = floor(*picture(np.maximum(a, 3.0), b, old))
            front = np.isfinite(x)
            x, y = np.where(front, x, a * scale), np.where(front, y, b * scale)
            back = np.minimum(a - 3.0, 0.0)
            y = y * (1 + (scale - 1) * np.minimum(-back / 10, 1.0)) + back * (LENS[7] - old[7])
            return np.stack(self.car.world(np.minimum(x, 90.0) + back * scale, y), 1)

        before, p, s = (self.p, self.s), move(self.p), np.r_[0.0, np.diff(self.s)]
        s[1:] *= np.hypot(*np.diff(p, axis=0).T) / np.maximum(np.hypot(*np.diff(self.p, axis=0).T), 0.1)
        self.trail = [(float(a), float(b)) for a, b in move(self.trail)] if self.trail else []
        self.rim = [None if q is None else (move(q[0]), q[1]) for q in self.rim]
        self.p, self.s, self.L = p, self.s[0] * scale + np.cumsum(s), 0.3 * self.L
        self.gap = float(np.clip(np.median(np.hypot(*np.diff(p, axis=0).T)), 2.0, 11.0))
        self.maybe, self.wide[:] = [], 0.0
        self.keep_fore(move, *before)
        self.edge = [[(s * scale, d * scale) for s, d in q[-400:]] for q in self.edge]                                  # how wide the road is stays known: without that it believed in a wide one for half a second
        self.half, self.now = ([q and q * scale for q in z] for z in (self.half, self.now))
        self.looks, self.open = [[], []], [q and (q * scale if q * scale > OPEN else None) for q in self.open]
        self.others, self.rows = [[], []], [q and q * scale for q in self.rows]
        X, P = self.car.X, self.car.P
        X[3], X[4], self.car.power = X[3] * scale, X[4] / scale, self.car.power * scale
        P[3, 3] += 25.0
        if abs(scale - 1) > 0.02:                                                    # what it learned about the steering came from wrong distances
            X[5:7], X[7] = STRENGTH, X[7] / scale
            P[5:8], P[:, 5:8] = 0.0, 0.0
            P[range(5, 8), range(5, 8)] = UNSURE
        self.where()

    def keep_fore(self, move, p, s):
        """The lens changed: the middle of the road as the solid lines say it goes along with the dashes (p, s = their places and cm before). In a tight turn no dash is in the picture: without this the car knew nothing of the road ahead there, and guessed"""
        F = self.fore[(self.fore[:, 2] > 0) & (self.car.t - self.fore[:, 3] < FORE_S) & (self.fore[:, 4] >= s[0])]
        self.fore[:] = 0.0
        if len(F) < 2:
            return
        F = F[np.argsort(F[:, 4])]
        q, P = F[:, 4], move(F[:, :2])
        c, past = np.interp(q, s, self.s), q > s[-1]
        if past.any():                                                               # past the last dash: as much longer as the road itself became
            a, b = (np.hypot(*np.diff(np.vstack([z[-1:], w[past]]), axis=0).T) for z, w in ((p, F[:, :2]), (self.p, P)))
            c[past] = self.s[-1] + np.cumsum(np.diff(np.r_[s[-1], q[past]]) * np.clip(b / np.maximum(a, 0.1), 0.5, 2.0))
        c = np.maximum.accumulate(c) + 1e-6 * np.arange(len(c))
        g = np.arange(int(math.ceil(c[0])), int(c[-1]) + 1)
        j = np.clip(np.searchsorted(c, g), 1, len(c) - 1)
        g = g[c[j] - c[j - 1] < 3.5]                                                 # a hole stays a hole
        self.fore[g % FORE_N] = np.stack([np.interp(g, c, z) for z in (P[:, 0], P[:, 1], 0.3 * F[:, 2], F[:, 3])] + [g], 1)

    def reset(self):
        self.car.reset()
        self.p = np.zeros((0, 2))                                                   # the dashes in order: place, information (2x2), times seen, cm along the road
        self.L = np.zeros((0, 2, 2))
        self.n, self.s = np.zeros(0, int), np.zeros(0)
        self.hit = np.zeros(0)                                                      # share of the pictures from near in which the dash was really there
        self.sure = np.zeros(0, int)                                                # pictures from near with the dash
        self.miss = np.zeros(0, int)                                                # pictures in a row that should show the dash and do not
        self.gap = 6.0                                                              # usual distance from dash to dash (cm)
        self.quality, self.seen, self.t_seen, self.at, self.way = 0.0, 0, -9.0, 0.0, 0.0
        self.edge = [[], []]                                                        # (cm along, cm beside) of the solid lines left and right
        self.half = [None, None]                                                    # usual distance to them
        self.wide = np.zeros((2, WIDE_N, 2))                                        # distance to them place by place: value, how sure
        self.now = [None, None]                                                     # distance to them just here
        self.fore, self.trace = np.zeros((FORE_N, 5)), [None, None]                 # the middle as the solid lines say it: x, y, how sure, when, cm along the road; the lines as followed in this picture
        self.rim, self.t_line = [None, None], -9.0                                  # the solid lines near the car: places in the map, when; when one was followed last
        self.ghost, self.fine = None, None                                          # which dashes of the track nobody ever saw; its middle line, finely: places (complex), direction, bend
        self.ring = None
        self.t_near, self.lost, self.looked, self.bad, self.track, self.track_wide = None, 0, 0, 0.0, None, None
        self.maybe = []                                                             # dashes that are not in the chain: place, seen in how many pictures, when
        self.rows, self.others = [None, None], [[], []]                             # how far to the left, to the right a second row of dashes lies; dashes seen there until that is known: (number along the chain, how far beside it)
        self.open, self.looks = [None, None], [[], []]                              # a side with more room than usual: how far away its line is; the first line beside the middle, place by place, until that is known
        self.guess = None                                                           # first idea where on the known track the car is: (cm of its own chain, cm of the track)
        self.trail = []                                                             # the way driven, picture by picture (map)
        self.t_laid = -9.0                                                           # when the road was last laid on by memory (s)
        self.before = None                                                          # the dashes of the chain that was lost last, in driving order, and until when it was good
        self.since, self.strikes = 0.0, 0                                           # cm driven since the place on the track is known; how often it was wrong soon after
        self.fits, self.found, self.slips = np.full(5, 0.5), False, 0               # how well the pictures fit 2 dashes further back ... 2 further on; place found by find(); corrections
        self.G = None                                                               # the solid ink of this picture from above
        self.new_map()

    def new_map(self):
        """The map of everything seen lately, from above: it begins empty"""
        self.scan = scan.Scan()
        self.scan.sits(*self.eye)

    def restart(self):
        """The next drive: the track it made itself stays known, but the car may stand anywhere now"""
        if self.ring is not None:
            self.track_wide = self.wide.copy()
        strength, keep = self.X[5:8].copy(), (self.car.power, self.track, self.track_wide, self.edge, self.half, self.ghost, self.fine, self.open, self.rows)
        self.reset()
        self.X[5:8] = strength
        self.car.power, self.track, self.track_wide, self.edge, self.half, self.ghost, self.fine, self.open, self.rows = keep

    def fresh(self):
        """Forget the chain, not the closed track and not the way driven"""
        if self.ring is not None:
            self.track_wide = self.wide.copy()
        elif len(self.p) > 12:
            self.before = self.p[:, 0] + 1j * self.p[:, 1], max(self.t_near or -9.0, self.t_line)
        self.p, self.L, self.n, self.s = np.zeros((0, 2)), np.zeros((0, 2, 2)), np.zeros(0, int), np.zeros(0)
        self.hit, self.sure, self.miss, self.ring, self.looked, self.bad, self.at = np.zeros(0), np.zeros(0, int), np.zeros(0, int), None, 0, 0.0, 0.0
        self.trail = []
        self.new_map()
        self.wide[:] = 0.0
        self.fore[:] = 0.0
        self.rim, self.now = [None, None], [None, None]
        self.looks, self.others = [[], []], [[], []]
        self.guess = None

    @property
    def X(self):
        return self.car.X

    def command(self, t, steer, gas):
        self.car.cmd.append((t, steer, gas))

    # ---- one picture
    def on_floor(self, q):
        u, v = np.clip(q[:, 0] + 0.5, 0, 639).astype(int), np.clip(q[:, 1] + 0.5, 0, 359).astype(int)
        return self.FX[v, u].astype(float), self.FY[v, u].astype(float)

    def see(self, t, dashes, lines, walls, chain=None, turn=None, way=None):
        before = self.car.t
        self.car.move(t, turn, way)
        while self.trail and (self.trail[-1][0] - self.X[0]) * math.cos(self.X[2]) + (self.trail[-1][1] - self.X[1]) * math.sin(self.X[2]) > 0.0 and len(self.trail) > 1 and self.X[3] < 0:
            self.trail.pop()                                                         # rolled back: that piece does not count
        self.trail = self.trail[-400:] + [(float(self.X[0]), float(self.X[1]))]
        D = np.asarray(dashes, float).reshape(-1, 5) if len(dashes) else np.zeros((0, 5))
        x, y = self.on_floor(D) if len(D) else (np.zeros(0), np.zeros(0))
        ok = np.hypot(x, y) < 48.0
        D, x, y = D[ok], x[ok], y[ok]
        if self.ring is None:
            self.look_down(walls, D, x, y, self.car.t != before)
        if len(self.p) < 3:
            self.begin(D, x, y, chain, t)
            return
        whole = D[:, 4] < 1.0                                                        # the others are cut off by the edge of the picture: they only say where the road is
        cx, cy = x[~whole], y[~whole]
        D, x, y = D[whole], x[whole], y[whole]
        far, side, look, r = spread(x, y)
        mine = self.match(D, x, y, far, side, look, r)
        self.drop(D, x, y, mine, cx, cy)
        if len(self.p) < 3:
            self.begin(D, x, y, chain, t)
            return
        self.fix_side(cx, cy, 0.0, 0.7, 1.8)
        if self.ring is None and self.t_near is not None and t - self.t_near > (0.12 if t - self.t_line > 0.15 else 0.8) and (mine[r < 20] < 0).sum() >= 2:
            self.again(D, x, y, chain, t)
            mine = self.match(D, x, y, far, side, look, r)
        if self.ring is not None:
            if self.slip(x, y, r):
                mine = self.match(D, x, y, far, side, look, r)
            self.check(t, r, mine, chain)
            if self.ring is not None and self.bad > 0.4 and self.near_by(chain):
                mine = self.match(D, x, y, far, side, look, r)
            if self.ring is None:
                return
        if (mine[r < 20] >= 0).any() or self.t_near is None:
            self.t_near = t
        self.use_lines(lines, self.t_near == t)
        self.follow_lines(walls, x, y, r, mine, t)
        if ROWS and self.ring is None and any(self.open):                            # only a road with more room on a side can have one
            self.second_row(D, x, y, r, mine, walls)
        self.learn(D, x, y, far, side, look, r, mine, walls)
        self.where()
        near = r < 20
        good = float((mine[near] >= 0).mean()) if near.sum() >= 2 else None
        if good is not None:
            self.quality += (good - self.quality) * 0.2
        self.seen = int((mine >= 0).sum())
        if self.seen:
            self.t_seen = t
        if self.ring is None and self.track is not None and len(self.p) >= 12 and self.sure[-1] + self.n[-1] and len(self.p) != self.looked:
            self.looked = len(self.p)
            self.find()

    def beyond(self, x, y):
        """Which of these places (cm, camera axes) lie on a solid line that was followed a moment ago, or behind it? They are none of our road: a joint of the floor, the edge of the board, another lane"""
        out = np.zeros(len(x), bool)
        for k, sign in ((0, 1.0), (1, -1.0)):
            if self.rim[k] is None or self.car.t - self.rim[k][1] > 0.5 or len(self.rim[k][0]) < 6:
                continue
            u, v = self.to_car(self.rim[k][0].T)
            a, b = heading(u, v)
            q, w = u - AHEAD - x[:, None], v - y[:, None]
            j = (q * q + w * w).argmin(1)
            i = np.arange(len(x))
            out |= (j > 0) & (j < len(u) - 1) & (sign * (w[i, j] * a[j] - q[i, j] * b[j]) < self.least(2.6))
        return out

    def choose(self, chain, way, inside=False):
        """Of the chains of dashes that the eyes offer (list of pixel arrays): the one that leads most the way the road goes. inside = only as far as it does not lie behind a solid line that is followed"""
        if callable(chain):
            chain = chain()
        best = None
        for q in chain or []:
            q = np.asarray(q, float)
            if len(q) < 2:
                continue
            x, y = self.on_floor(q)
            on = np.isfinite(x)                                                      # a dash at the horizon has no place on the floor: its nan would go into the whole road
            if on.sum() < 2:
                continue
            q, x, y = q[on], x[on], y[on]
            if inside:
                n = int(np.r_[self.beyond(x, y), True].argmax())
                if n < 2:
                    continue
                q, x, y = q[:n], x[:n], y[:n]
            if any(self.rows) and self.other_row(np.stack(self.car.world(x[:3], y[:3]), 1)).sum() > 1:
                continue
            k = min(2, len(q) - 1)
            a = abs(wrap(math.atan2(y[k] - y[0], x[k] - x[0]) - way)) + 0.03 * abs(math.hypot(x[0], y[0]) - 8.0) - 0.05 * min(len(q), 5)
            if best is None or a < best[0]:
                best = (a, q)
        return None if best is None else best[1]

    def again(self, D, x, y, chain, t):
        """The end of the chain is lost: the dashes that are near and well seen now carry it on. How far the car came since is known from its own movement."""
        q = self.choose(chain, wrap(self.end_way() - self.X[2]), t - self.t_near < BLIND_S and self.quality > TRUST)
        if q is None:
            return
        x, y = self.on_floor(q)
        far, side, look, r = spread(x, y)
        if r[0] > 20:
            return
        if t - max(self.t_near, self.t_line) > 1.0:                                  # too long without the road (or a hand moved the car): begin afresh
            self.fresh()
            self.begin(D, x, y, [q], t)
            return
        W = np.stack(self.car.world(x, y), 1)
        while len(self.p) > 3 and self.sure[-1] < 3 and self.to_car(self.p[-1])[0] > -2.0:         # what was only seen from far and was not there from near
            self.cut(len(self.p) - 1)
        G = W[0] - self.p[-1]
        d = float(np.hypot(*G))
        if d < 0.6 * self.gap or self.to_car(self.p[-1])[0] > x[0] + AHEAD:          # it is no new piece
            return
        Q = self.across(W[0]) if d > 1.5 * self.gap else np.stack([self.p[-1], W[0]])
        size = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        s0, s = self.s[-1], self.s[-1] + max(float(size[-1]), 0.8 * self.gap)
        m = int(round(size[-1] / self.gap)) - 1 if size[-1] > 1.5 * self.gap else 0
        for z in size[-1] * np.arange(1, m + 1) / (m + 1):                           # places in the usual distance fill the hole. n = 0: nobody saw a dash there
            self.add(len(self.p), np.array([np.interp(z, size, Q[:, 0]), np.interp(z, size, Q[:, 1])]), np.eye(2), float(s0 + z))
            self.n[-1] = 0
        I = self.info(far, side, look)
        for i in range(len(W)):
            if i:
                s += float(np.hypot(*(W[i] - W[i - 1])))
            self.add(len(self.p), W[i], I[i], s)
        self.lost += 1

    def across(self, w):
        """The road from the end of the chain to the place w, between them nobody saw a dash: as the solid lines show it, else as the car drove. Moved sideways, further on more, so that it ends at w"""
        e, best = self.p[-1], None
        S, P = self.road(self.s[-1] - 0.1, self.at + 60.0)
        ways = [P[S >= self.s[-1] - 0.05]]
        if len(self.trail) > 3:                                                      # the way driven since the car was beside the end of the chain, and from here to w
            T = np.array(self.trail)
            T = T[int(np.hypot(*(T - e).T).argmin()):]
            if len(T) > 1 and np.hypot(*(T[0] - e)) < 9.0:
                k = np.r_[True, np.hypot(*np.diff(T, axis=0).T) > 0.02]
                a, b = T[k][-1], np.arange(1.0, max(float(np.hypot(*(w - T[k][-1]))), 1.5), 1.0)
                ways.append(np.vstack([T[k], a + (w - a) * (b / np.hypot(*(w - a)))[:, None]]) + 0.0)
        for i, Q in enumerate(ways):
            if len(Q) < 3:
                continue
            k = int(np.hypot(*(Q - w).T).argmin()) if i == 0 else len(Q) - 1
            if k < 2 or i == 0 and np.hypot(*(Q[k] - w)) > 4.5:
                continue
            Q = Q[:k + 1]
            f = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
            f = (f / max(f[-1], 1e-6))[:, None]
            Q = Q + (e - Q[0]) * (1 - f) + (w - Q[-1]) * f
            Z = Q[::2] if len(Q) % 2 else np.vstack([Q[::2], Q[-1:]])
            size = float(np.hypot(*np.diff(Z, axis=0).T).sum())
            if size < 2.6 * float(np.hypot(*(w - e))) + 6.0:                         # it does not go round in a circle
                best = Z
                break
        return np.stack([e, w]) if best is None else best

    def begin(self, D, x, y, chain, t):
        """The first dashes: the chain that eyes.middle_line found (at least 3)"""
        q = self.choose(chain, 0.0)
        if q is None:
            return
        x, y = self.on_floor(q)
        far, side, look, r = spread(x, y)
        wx, wy = self.car.world(x, y)
        p = np.stack([wx, wy], 1)
        d = np.hypot(*np.diff(p, axis=0).T)
        self.gap = float(np.clip(np.median(d), 2.0, 11.0))
        s0 = r[0] + AHEAD
        self.p, self.s = p, s0 + np.concatenate([[0], np.cumsum(d)])
        self.L, self.n, self.hit, self.sure = self.info(far, side, look), np.ones(len(p), int), np.full(len(p), 0.6), np.zeros(len(p), int)
        self.miss = np.zeros(len(p), int)
        self.quality, self.seen, self.t_seen = 1.0, len(p), t
        self.where()

    def info(self, far, side, look, share=0.35):
        """How much a sight of a dash tells about its place (2x2 for each), in map axes"""
        a = look + self.X[2]
        c, s = np.cos(a), np.sin(a)
        i1, i2 = share / far ** 2, share / side ** 2
        M = np.empty((len(far), 2, 2))
        M[:, 0, 0], M[:, 1, 1] = c * c * i1 + s * s * i2, s * s * i1 + c * c * i2
        M[:, 0, 1] = M[:, 1, 0] = c * s * (i1 - i2)
        return M

    def match(self, D, x, y, far, side, look, r):
        """Which seen dash is which known one, and correct the car's place with them"""
        mine = np.full(len(x), -1)
        for turn in range(2):
            mine[:] = -1
            if not len(x):
                break
            wx, wy = self.car.world(x, y)
            near = np.nonzero((np.abs(self.s - self.at) < self.reach(75.0)) & (self.n > 0))[0]
            if not len(near):
                break
            d = np.hypot(wx[:, None] - self.p[near, 0][None], wy[:, None] - self.p[near, 1][None])
            j = d.argmin(1)
            back = d.argmin(0)
            ok = (back[j] == np.arange(len(x))) & (d[np.arange(len(x)), j] < np.minimum(0.48 * self.gap, 1.2 + 0.09 * r)) & (r < SEE_OLD)
            mine[ok] = near[j[ok]]
            if not ok.any():
                break
            if turn == 0:
                k = np.nonzero(ok)[0]
                if len(k) > 10:
                    k = k[np.argsort(r[k])[:10]]
                self.fix(x[k], y[k], far[k], side[k], look[k], r[k], mine[k])
        return mine

    def fix(self, x, y, far, side, look, r, who):
        X, n = self.X, len(x)
        c, s = math.cos(X[2]), math.sin(X[2])
        dx, dy = self.p[who, 0] - X[0], self.p[who, 1] - X[1]
        hx, hy = c * dx + s * dy, -s * dx + c * dy
        H = np.zeros((2 * n, 8))
        H[0::2, 0], H[0::2, 1], H[0::2, 2] = -c, -s, hy
        H[1::2, 0], H[1::2, 1], H[1::2, 2] = s, -c, -hx
        e = np.empty(2 * n)
        e[0::2], e[1::2] = x + AHEAD - hx, y - hy
        ca, sa = np.cos(look), np.sin(look)
        R = np.zeros((2 * n, 2 * n))
        i = np.arange(n) * 2
        own = np.linalg.inv(self.L[who] + np.eye(2) * 1e-3)                          # how unsure the known place is, turned into the car's axes
        T = np.array([[c, s], [-s, c]])
        own = T @ own @ T.T
        R[i, i] = ca * ca * far ** 2 + sa * sa * side ** 2 + own[:, 0, 0]
        R[i + 1, i + 1] = sa * sa * far ** 2 + ca * ca * side ** 2 + own[:, 1, 1]
        R[i, i + 1] = R[i + 1, i] = ca * sa * (far ** 2 - side ** 2) + own[:, 0, 1]
        g = np.empty(2 * n)
        g[0::2], g[1::2] = r * r / LENS[6] * PITCH_ERR * ca, r * r / LENS[6] * PITCH_ERR * sa
        R += np.outer(g, g)
        self.car.correct(H, e, R)

    def learn(self, D, x, y, far, side, look, r, mine, walls):
        """Known dashes: a little more exact. New ones: add them where the chain goes on."""
        k = np.nonzero(mine >= 0)[0]
        wx, wy = self.car.world(x, y)
        W = np.stack([wx, wy], 1)
        if len(k):
            M, j = self.info(far[k], side[k], look[k]), mine[k]
            if self.ring is None:
                new = self.L[j] * KEEP + M                                           # near sights are better: slowly forget the far ones
                self.L[j] *= KEEP
                self.p[j] = np.linalg.solve(new, self.L[j] @ self.p[j][:, :, None] + M @ W[k][:, :, None])[:, :, 0]
                self.L[j] = new
            self.n[j] += 1
        if self.ring is not None:
            return
        times = self.count(W, mine, r)
        tail = len(self.p)
        while tail > 2 and self.sure[tail - 1] < 3:                                 # from here on the chain is only known from far
            tail -= 1
        free = [i for i in np.argsort(r) if mine[i] < 0 and r[i] < SEE_NEW and D[i, 4] < 0.75]
        for j in range(tail, len(self.p)):
            if free and not (mine == j).any():                                       # not seen now: does another dash go on better? Then this one was none (a piece of the solid line)
                usual, few = self.gap, j < 4
                if few:                                                              # one of the first of all: how far the dashes lie apart say those before it, not this one too
                    self.gap = float(np.clip(np.median(np.hypot(*np.diff(self.p[:j], axis=0).T)), 2.0, 11.0))
                c = self.goes_on(j - 1, np.vstack([self.p[j:j + 1], W[free]]))[0]
                if few:                                                              # and only for one that may be added afterwards: it lies between the lines, and no line lies on the way to it
                    e = self.to_car(self.p[j - 1])
                    c[1:] += 9e9 * np.array([self.between[q] < 0 or self.crosses(walls, *e, D[q]) for q in free])
                i = int(c[1:].argmin())
                if c[1 + i] + 0.15 >= c[0] or few and (times[free[i]] <= max(self.n[j], 2) or c[1 + i] > WELL):      # the first ones only for a dash that goes on well and was seen in more pictures
                    self.gap = usual
                else:
                    for q in range(len(self.p) - 1, j - 1, -1):
                        self.cut(q)
                    mine[mine >= j] = -1
                    free = [i for i in np.argsort(r) if mine[i] < 0 and r[i] < SEE_NEW and D[i, 4] < 0.75]
                    break
        for _ in range(8):                                                          # the next dash lies about where the road goes on by itself: that says more than the solid lines, in a corner they run further out
            q = [i for i in free if self.between[i] >= 0]
            if not q:
                break
            cost, d = self.goes_on(len(self.p) - 1, W[q])
            i = int(np.argmin(cost))
            if cost[i] > WELL or d[i] > 1.35 * self.gap or times[q[i]] < 2 or self.crosses(walls, *self.to_car(self.p[-1]), D[q[i]]):
                break
            f = q[i]
            free.remove(f)
            self.add(len(self.p), W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], self.s[-1] + d[i])
        S, P = self.road(self.s[-1] - 0.1, self.at + 50.0)
        on = None
        if len(S) > 3 and free:                                                      # the solid lines show how the road goes on: a dash lies in the middle between them, everything else is a piece of a line or another lane
            sf, df, i, _, _ = self.beside(wx, wy, S, P)
            on = i & (np.abs(df) < 1.4 + 0.03 * r) & (self.between > 0)
            free = [i for i in free if on[i] or sf[i] > S[-1] - 1.0 and np.hypot(*(W[i] - P[-1])) < 1.5 * self.gap]
        free = [i for i in free if self.between[i] >= 0]
        for _ in range(8):                                                          # on from the end of the chain, dash by dash
            if not free:
                break
            q = [i for i in free if on[i] and sf[i] > self.s[-1] + 0.55 * self.gap] if on is not None else []
            if q:
                f = min(q, key=lambda i: sf[i])
                if times[f] < (2 if sf[f] - self.s[-1] < 1.35 * self.gap else 3):
                    break
                free.remove(f)
                d = float(np.hypot(*(W[f] - self.p[-1])))
                if d > NEIGHBOUR:
                    self.bridge(float(sf[f]), S, P)
                self.add(len(self.p), W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], float(sf[f]) if d > NEIGHBOUR else self.s[-1] + min(float(sf[f]) - self.s[-1], 1.12 * d))
                continue
            ex, ey = self.to_car(self.p[-1])
            cost, d = self.goes_on(len(self.p) - 1, W[free])
            i = int(np.argmin(cost))
            if cost[i] > 1e9:
                break
            f = free.pop(i)
            if self.crosses(walls, ex, ey, D[f]):
                continue
            if times[f] < (2 if d[i] < 1.35 * self.gap else 4):                      # seen for the first time: wait for the next picture
                break
            self.add(len(self.p), W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], self.s[-1] + d[i])
        for f in free:                                                              # a dash between two known ones that was missed before
            d = np.hypot(*(self.p - W[f]).T)
            i = int(d.argmin())
            if self.n[i] == 0 and d[i] < 0.6 * self.gap and r[f] < 24 and times[f] > 1:       # here only the lines were seen until now
                self.p[i], self.L[i], self.n[i], self.hit[i] = W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], 1, 0.6
                continue
            if r[f] > 22 or d[i] < 0.45 * self.gap or d[i] > 1.2 * self.gap:
                continue
            for a, b in ((i - 1, i), (i, i + 1)):
                if a >= 0 and b < len(self.p):
                    g = self.p[b] - self.p[a]
                    G = float(np.hypot(*g))
                    z = float((W[f] - self.p[a]) @ g) / max(G, 1e-6)
                    off = abs(float((W[f] - self.p[a]) @ np.array([-g[1], g[0]]))) / max(G, 1e-6)
                    if G > 1.35 * self.gap and 0.3 * self.gap < z < G - 0.3 * self.gap and off < 0.35 + 0.12 * G:
                        self.add(b, W[f], self.info(far[f:f + 1], side[f:f + 1], look[f:f + 1])[0], self.s[a] + (self.s[b] - self.s[a]) * z / G)
                        break
        self.tidy()
        real = np.nonzero(self.n > 0)[0][-18:]                                       # made-up places say nothing about how far the dashes lie apart
        if len(real) >= 4:
            d = np.hypot(*np.diff(self.p[real], axis=0).T)
            self.gap = float(np.clip(np.median(d), 2.0, 11.0))
            for a, b, q in list(zip(real[:-1], real[1:], d))[::-1]:                  # and between two neighbours there is none
                if b - a > 1 and q < 1.45 * self.gap:
                    for j in range(b - 1, a, -1):
                        self.cut(j)

    def tidy(self):
        """A dash for which the road would have to turn back is none. Nor is one that was only seen from far and makes a zigzag, or lies close beside another one, when the car has passed it"""
        n = len(self.p)
        if n < 8:
            return
        a = max(n - 24, 0)
        q, i = self.p[a:], np.arange(a + 1, n - 1)
        g, h = np.diff(q, axis=0), q[2:] - q[:-2]
        d, e = np.hypot(g[:, 0], g[:, 1]), np.hypot(h[:, 0], h[:, 1])
        t = (np.diff(np.arctan2(g[:, 1], g[:, 0])) + math.pi) % (2 * math.pi) - math.pi        # how far the road turns at each dash
        zig = (np.abs(t) > 0.6) & (np.minimum(np.r_[0.0, t[:-1] * np.sign(t[1:])], np.r_[t[1:] * np.sign(t[:-1]), 0.0]) < -0.4)
        ex, _ = self.to_car(q[1:-1].T)
        odd = (np.minimum(d[:-1], d[1:]) < 0.55 * self.gap) | zig
        k = np.nonzero((self.sure[i] < 4) & (d[:-1] + d[1:] > 1.7 * e + 1.0) | (self.sure[i] < 3) & (self.n[i] > 0) & (self.s[i] < self.at - 1.0) & (ex < 2.0) & odd)[0]
        if len(k):
            self.cut(int(i[k[0]]))

    def bridge(self, s1, S, P):
        """The road between the end of the chain and a dash at cm s1 was only seen by its solid lines: places in the usual distance fill the hole. n = 0: nobody looks for a dash there"""
        s0 = float(self.s[-1])
        m = int(round((s1 - s0) / self.gap)) - 1 if s1 - s0 > 1.5 * self.gap else 0
        for z in s0 + (s1 - s0) * np.arange(1, m + 1) / (m + 1):
            self.add(len(self.p), np.array([np.interp(z, S, P[:, 0]), np.interp(z, S, P[:, 1])]), np.eye(2), float(z))
            self.n[-1] = 0

    def count(self, W, mine, r):
        """In how many pictures each dash that is not in the chain was seen at this place"""
        t, out, new = self.car.t, np.zeros(len(W), int), []
        old = [q for q in self.maybe if t - q[3] < 0.3]
        P = np.array([q[:2] for q in old]).reshape(-1, 2)
        for i in np.nonzero(mine < 0)[0]:
            j = int(np.hypot(*(P - W[i]).T).argmin()) if len(P) else -1
            n = old[j][2] + 1 if j >= 0 and np.hypot(*(P[j] - W[i])) < min(0.4 * self.gap, 0.8 + 0.06 * r[i]) else 1
            out[i] = n
            new.append((W[i, 0], W[i, 1], n, t))
        self.maybe = new + [q for q in old if t - q[3] > 0 and not any(math.hypot(q[0] - w[0], q[1] - w[1]) < 0.4 * self.gap for w in new)]
        return out

    def goes_on(self, i, W):
        """How well each of these places carries the chain on after its dash i (small = well), and how far it is from there"""
        e, a, last = self.p[i], self.end_way(True, i), self.end_way(False, i)
        ex, _ = self.to_car(e)
        q = W - e
        d = np.hypot(q[:, 0], q[:, 1])
        b = np.arctan2(q[:, 1], q[:, 0])
        b, c = np.abs(wrap(b - a)), np.abs(wrap(b - last))                           # as the bend goes on, or straight on: a left bend may turn into a right one at once
        most = 1.75 * self.gap if ex > 6.0 or self.t_line == self.car.t else 1.75 * self.gap + 14.0               # the end is under the car already and no solid line shows the road: some dashes were not seen
        bad = (d < 0.6 * self.gap) | (d > most) | (np.minimum(b, c) > 0.9)
        return 0.5 * (b + c) + 0.6 * np.abs(d / self.gap - 1.0) + 9e9 * bad, d

    def fix_side(self, x, y, off, err, most):
        """These points lie off cm beside the middle line (0 = on it): correct the car across the road and its direction, not along"""
        if not len(x) or len(self.p) < 3:
            return
        wx, wy = self.car.world(x, y)
        _, d, inside, nx, ny = self.beside(wx, wy)
        k = np.nonzero(inside & (np.abs(d - off) < most) & (np.hypot(x, y) < 24))[0]
        if not len(k):
            return
        k = k[np.linspace(0, len(k) - 1, min(len(k), 8)).astype(int)]
        off = np.broadcast_to(off, d.shape)[k]
        H = np.zeros((len(k), 8))
        H[:, 0], H[:, 1], H[:, 2] = nx[k], ny[k], -nx[k] * (wy[k] - self.X[1]) + ny[k] * (wx[k] - self.X[0])
        R = np.diag((err + 0.03 * np.hypot(x, y)[k]) ** 2) + 0.3 ** 2
        self.car.correct(H, off - d[k], R)

    def drop(self, D, x, y, mine, cx, cy):
        """A dash that is not there when the car comes near was none (a sign, the edge of the board, another lane): out, with all that was built on it."""
        if self.ring is not None:
            return
        base = max(0, len(self.p) - 14)
        a, b = self.to_car(self.p[base:].T)
        a = a - AHEAD
        real = self.n[base:] > 0
        inside = real & (a > 7.5) & (a < 17.0) & (np.abs(b) < 0.55 * a)              # there the camera sees every real dash
        seen = np.isin(np.arange(base, len(self.p)), mine)
        if len(cx):                                                                  # half of it is still in the picture
            seen |= np.hypot(a[:, None] - cx[None], b[:, None] - cy[None]).min(1) < 0.7 * self.gap
        self.hit[base:] += np.where(inside, seen - self.hit[base:], 0.0) * 0.2
        self.sure[base:] += seen & real & (a > 4.0) & (np.hypot(a, b) < BESIDE)
        view = real & (a > 6.0) & (np.hypot(a, b) < 27.0) & (np.abs(b) < 1.2 * a)             # further away: in the picture, but not always found
        self.miss[base:] = np.where(seen, 0, self.miss[base:] + (view & seen.any()))
        for i in np.nonzero(view)[0]:                                                # only known from far and now not there: the wrong way on
            if self.miss[base + i] >= 4 and self.sure[base + i] < 3 and len(self.p) > 3:
                for q in range(len(self.p) - 1, base + i - 1, -1):
                    if self.sure[q] < 3 and len(self.p) > 3:
                        self.cut(q)
                        mine[mine == q] = -1
                        mine[mine > q] -= 1
                return
        for i in np.nonzero(inside)[0]:
            j = base + i
            if self.hit[j] < 0.22:
                for q in range(len(self.p) - 1, j, -1):
                    if self.sure[q] < 3:
                        self.cut(q)
                        mine[mine == q] = -1
                        mine[mine > q] -= 1
                if len(self.p) > 3:
                    self.cut(j)
                    mine[mine == j] = -1
                    mine[mine > j] -= 1
                break

    def cut(self, j):
        self.p, self.L, self.n, self.s = np.delete(self.p, j, 0), np.delete(self.L, j, 0), np.delete(self.n, j), np.delete(self.s, j)
        self.hit, self.sure, self.miss = np.delete(self.hit, j), np.delete(self.sure, j), np.delete(self.miss, j)

    def add(self, i, p, L, s):
        self.p, self.L = np.insert(self.p, i, p, 0), np.insert(self.L, i, L, 0)
        self.n, self.s = np.insert(self.n, i, 1), np.insert(self.s, i, s)
        self.hit, self.sure, self.miss = np.insert(self.hit, i, 0.6), np.insert(self.sure, i, 0), np.insert(self.miss, i, 0)

    def to_car(self, p):
        c, s = math.cos(self.X[2]), math.sin(self.X[2])
        dx, dy = p[0] - self.X[0], p[1] - self.X[1]
        return c * dx + s * dy, -s * dx + c * dy

    def crosses(self, walls, ex, ey, d):
        """Is there a solid line between the end of the chain and this dash, or between the car and it when the chain ends under the car? Then it belongs to another lane."""
        if walls is None:
            return False
        k = np.linspace(0.08, 0.92, 40)
        for x, y in ((ex, ey),) if ex - AHEAD >= 5.0 else ((AHEAD + 5.0, 0.5 * ey), (AHEAD + 5.0, 0.0)):
            u, v = picture(x - AHEAD, y)
            a, b = (u + k * (d[0] - u)).astype(int), (v + k * (d[1] - v)).astype(int)
            ok = (a >= 0) & (a < 640) & (b >= 0) & (b < 360)
            if walls[b[ok], a[ok]].any():
                return True
        return False

    def end_way(self, bend=True, i=None):
        """Where the chain leads at its end (or at dash i), with the bend it has there or without"""
        q = self.p[max(0, (len(self.p) if i is None else i + 1) - 5):len(self.p) if i is None else i + 1]
        if len(q) < 2:
            return float(self.X[2])
        a = np.unwrap(np.arctan2(*np.diff(q, axis=0).T[::-1]))
        if len(a) < 2 or not bend:
            return float(a[-1])
        turn = float(np.clip(np.mean(np.diff(a)), -0.6, 0.6))
        return float(np.mean(a + turn * np.arange(len(a) - 1, -1, -1)) + 0.9 * turn)

    # ---- the solid lines
    def use_lines(self, lines, sure):
        """Where the solid lines are, beside the middle; and a small correction of the car's place across the road.  sure = dashes fit in this picture"""
        if len(lines) < 3 or len(self.p) < 3:
            return
        x, y = self.on_floor(np.asarray(lines, float))
        r = np.hypot(x, y)
        ok = (r < 24) & (x > 3)
        if ok.sum() < 3:
            return
        x, y, r = x[ok], y[ok], r[ok]
        wx, wy = self.car.world(x, y)
        s, d, i, nx, ny = self.beside(wx, wy)
        most = [q + 3.0 if q else USUAL for q in self.open]
        good = (np.abs(d) > self.least(3.2)) & (np.abs(d) < np.where(d > 0, *most)) & i     # further away it is the line of another lane
        for k in (0, 1):                                                             # the line that is followed beside the dashes is nearer: it measured the one of another lane until now
            if self.ring is None and self.half[k] and self.now[k] and self.half[k] > self.now[k] + 2.0:
                self.half[k], self.edge[k] = None, []
                self.wide[k] = 0.0
        if None not in self.half and abs(self.half[0] - self.half[1]) > 2.5 and not any(self.open):       # the middle line lies about in the middle: the further one of the two is not the line of this lane
            k = int(self.half[1] > self.half[0])
            self.half[k], self.edge[k], self.now[k] = None, [], None
            self.wide[k] = 0.0
        for k, sign in ((0, 1.0), (1, -1.0)):
            m = good & (sign * d > 0)
            if m.any():                                                              # the road can lie beside itself: only the first line beside the middle belongs to this lane, not the one behind it
                b, first = (s / WIDE_STEP).astype(int), np.full(WIDE_N, 99.0)
                np.minimum.at(first, b[m] % WIDE_N, np.abs(d[m]))
                m &= np.abs(d) < np.minimum(np.minimum(first[(b - 1) % WIDE_N], first[b % WIDE_N]), first[(b + 1) % WIDE_N]) + 1.5
            if self.half[1 - k] is not None and not any(self.open):
                m &= np.abs(np.abs(d) - self.half[1 - k]) < 2.5
            if self.half[k] is not None:
                m &= np.abs(np.abs(d) - self.half[k]) < 2.5
            if m.any() and sure:
                b, w = self.place(s[m]), 1.0 / (0.3 + 0.03 * r[m]) ** 2
                q, n = np.unique(b, return_inverse=True)
                w1, w2 = np.bincount(n, w), np.bincount(n, w * np.abs(d[m]))
                old = np.minimum(self.wide[k, q, 1], 60.0)
                self.wide[k, q, 0], self.wide[k, q, 1] = (self.wide[k, q, 0] * old + w2) / (old + w1), old + w1
                self.edge[k] += list(zip(s[m].tolist(), np.abs(d[m]).tolist()))
                if len(self.edge[k]) > 40:
                    self.half[k] = float(np.median([q[1] for q in self.edge[k][-400:]]))
                    self.open[k] = self.open[k] and self.half[k]
                if len(self.edge[k]) > 6000:
                    self.edge[k] = self.edge[k][-5000:]
            if self.half[k] is not None and len(self.edge[k]) > 200:                 # the solid line is always in the picture, also when a tight bend hides the dashes
                known = self.wide[k, self.place(s[m]), 1] > 12.0 if self.ring is not None else np.zeros(int(m.sum()), bool)
                if known.sum() >= 3:                                                 # second lap: how wide the road is here is known
                    self.fix_side(x[m][known], y[m][known], sign * self.wide[k, self.place(s[m]), 0][known], 0.8, 1.8)
                elif not sure:
                    self.fix_side(x[m], y[m], sign * self.half[k], 1.0, 1.8)

    def least(self, cm):
        """The solid line is never nearer to the middle than so many cm; on a narrow road (hard board: 3.6 cm to each side, 2.3 at the narrowest) it can be, in proportion"""
        q = [h for h in self.half if h]
        return cm * min(min(q) / 5.0, 1.0) if q else 0.8 * cm

    def known(self, a, b):
        """The middle as the solid lines say it between cm a and b: cm, places, unsureness (cm2). The road is not equally wide everywhere, in a corner its solid line runs further out:
        the dashes are the middle, the lines only show how it goes on between them. So this middle is moved sideways until it goes through the dashes"""
        q = np.arange(max(int(math.ceil(a)) - 9, 0), int(b) + 10)
        F = self.fore[q % FORE_N]
        ok = (F[:, 2] > 0) & (np.abs(F[:, 4] - q) < 0.5) & (self.car.t - F[:, 3] < FORE_S)
        q, P, v = q[ok].astype(float), F[ok, :2], 1.0 / F[ok, 2]
        k = np.nonzero((self.n > 0) & (self.s > a - 9) & (self.s < b + 9))[0]
        if len(q) > 3 and len(k):
            s, d, i, _, _ = self.beside(self.p[k, 0], self.p[k, 1], q, P)
            i &= (np.abs(d) < 7.0) & (np.abs(s - self.s[k]) < 8.0) & (s > np.r_[-9e9, np.maximum.accumulate(s)[:-1]])
            if i.any():
                s, D, real = s[i], self.p[k][i], self.s[k][i]
                D = D - np.stack([np.interp(s, q, P[:, 0]), np.interp(s, q, P[:, 1])], 1)      # from the line's middle to the dash: the whole piece moves with it, not each place to its own side - round a corner that would make a loop
                D = np.stack([np.interp(q, s, D[:, 0]), np.interp(q, s, D[:, 1])], 1) * np.exp(-np.maximum(q - s[-1], 0.0) / BACK_CM)[:, None]
                P, q = P + D, q + np.interp(q, s, real - s)                          # along the road too: round a corner the solid line is longer
            if len(k) > 1:                                                           # between two dashes it cannot bulge out further than the tightest bend does
                s = self.s[k]
                j = np.clip(np.searchsorted(s, q), 1, len(k) - 1)
                C, L = np.stack([np.interp(q, s, self.p[k, 0]), np.interp(q, s, self.p[k, 1])], 1), s[j] - s[j - 1]
                d = P - C
                n = np.where((q > s[0]) & (q < s[-1]), TIGHTEST * (1 - np.cos(np.minimum(L / (2 * TIGHTEST), 1.5))), 99.0) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
                P = C + d * np.minimum(n, 1.0)[:, None]
        i = (q >= a) & (q <= b)
        return q[i], P[i], v[i]

    def road(self, a, b):
        """The dashes, and past the last one the middle between the solid lines, as far as it goes on without a hole"""
        k = (self.s > a) & (self.s < b)
        s, p = self.s[k], self.p[k]
        if self.ring is not None or not len(self.s):
            return s, p
        q, f, _ = self.known(self.s[-1] + 1.0, b)
        if len(q):
            hole = np.nonzero(np.diff(np.r_[self.s[-1], q]) > (12.0, *[3.0] * (len(q) - 1)))[0]
            n = int(hole[0]) if len(hole) else len(q)
            s, p = np.r_[s, q[:n]], np.vstack([p, f[:n]])
        return s, p

    def follow(self, x, y, a, bits=(), most=60):
        """Along a solid line from x, y (cm, camera axes) in direction a: cm by cm, always to the ink nearest ahead, never with a jump.
        bits = the dashes of this picture: far away the eyes see a solid line in pieces; pieces that go on exactly the same way belong to it"""
        G, out, miss = self.ground, [(x, y)], 0
        while len(out) < most:
            c, s = math.cos(a), math.sin(a)
            x, y = x + c, y + s
            i, j = (x - NEAR) / CELL + 0.5, (SIDE - y) / CELL + 0.5

            def ink(q):                                                              # q cells across the line
                m, n = int(i - s * q), int(j - c * q)
                return 0 <= m < GX and 0 <= n < GY and G[m * GY + n]

            for q in FAN:
                if ink(q):
                    break
            else:
                miss += 1
                if miss < 3:
                    continue
                x, y = out[-1]
                for u, v in bits:
                    d, side = (u - x) * c + (v - y) * s, abs((v - y) * c - (u - x) * s)
                    if 1.0 < d < 4.5 and side < 0.5 + 0.12 * d:
                        break
                else:
                    break
                miss, x, y, q = 0, u, v, None
            if q is not None:
                lo = hi = q
                while hi < q + 8 and ink(hi + 1):
                    hi += 1
                while lo > q - 8 and ink(lo - 1):
                    lo -= 1
                miss, z = 0, (lo + hi) * 0.5 * CELL
                x, y = x - s * z, y + c * z
            out.append((x, y))
            p = out[max(len(out) - 4, 0)]
            a += max(-0.5, min(0.5, wrap(math.atan2(y - p[1], x - p[0]) - a))) * (1.0 if len(out) > 3 else 0.5)
        return out

    def meet(self, x, y, tx, ty, O, usual=None):
        """Is there ink O cm to the left of these points (direction tx, ty)? The first place with three good hits one after the other: x, y, direction"""
        i, j = ((x[:, None] - O * ty[:, None] - NEAR) / CELL + 0.5).astype(int), ((SIDE - y[:, None] - O * tx[:, None]) / CELL + 0.5).astype(int)
        ink = (i >= 0) & (i < GX) & (j >= 0) & (j < GY)
        ink[ink] = self.G[i[ink], j[ink]] > 0
        d = O[ink.argmax(1)]
        hit = ink.any(1) & (True if usual is None else np.abs(np.abs(d) + 0.25 - usual) < 3.2)
        hit = hit[:-2] & hit[1:-1] & hit[2:] & (np.abs(d[2:] - d[:-2]) < 1.2)
        if not hit.any():
            return None
        m = int(hit.argmax()) + 1
        return float(x[m] - d[m] * ty[m]), float(y[m] + d[m] * tx[m]), math.atan2(ty[m], tx[m])

    def look_out(self, k, sign, x, y):
        """The first line beside the middle x, y (cm, camera axes) on this side: how far away is it, place by place? If it is a far one nearly everywhere, the road has more room on this side, and that line is its edge"""
        (tx, ty), O = heading(x, y), np.arange(self.least(3.0), FARTHEST, CELL)
        i, j = ((x[:, None] - sign * O * ty[:, None] - NEAR) / CELL + 0.5).astype(int), ((SIDE - y[:, None] - sign * O * tx[:, None]) / CELL + 0.5).astype(int)
        ink = (i >= 0) & (i < GX) & (j >= 0) & (j < GY)
        ink[ink] = self.G[i[ink], j[ink]] > 0
        ok = ink.any(1) & (np.abs(y) < 1.3 * x) & (np.hypot(x, y) < 24.0)            # the middle itself is in the picture there: then everything between it and the line is as well
        b = ((self.at + 5.0 + np.arange(len(x))) / WIDE_STEP).astype(int)
        self.looks[k] = (self.looks[k] + list(zip(b[ok].tolist(), O[ink.argmax(1)][ok].tolist())))[-3000:]
        q = dict(self.looks[k])                                                      # the last look at every place counts: it was the nearest one
        d = np.array(list(q.values()))
        far = d[d > OPEN]
        if self.open[k]:                                                             # only a piece of the road was wider: a near line runs beside the middle again
            d = np.array([v for p, v in q.items() if p * WIDE_STEP > self.at + 3.0])
            if self.quality > 0.7 and len(d) >= BACK_N and (d < OPEN).all() and np.ptp(d) < 2.0:
                self.open[k], self.rows[k], self.half[k], self.now[k], self.rim[k] = None, None, float(np.median(d)), None, None
                self.edge[k], self.wide[k], self.looks[k], self.others[k] = [], 0.0, [], []
        elif self.way > PROOF_CM and len(far) >= PROOF_N and len(far) > PROOF * len(d) and np.ptp(np.percentile(far, (25, 75))) < 1.5:
            self.open[k] = self.half[k] = float(np.median(far))
            self.edge[k], self.wide[k], self.now[k] = [], 0.0, None

    def second_row(self, D, x, y, r, mine, walls):
        """Is there a second row of dashes beside the chain? Then what belongs to it is no dash of this chain, and what came into the chain from there goes out again"""
        k = np.nonzero((mine < 0) & (r < 24.0) & (D[:, 4] < 0.75))[0] if walls is not None and len(self.p) > 4 and not all(self.rows) else ()
        if len(k):
            s, d, i, _, _ = self.beside(*self.car.world(x[k], y[k]))
            for q, a, b in zip(k[i], s[i], d[i]):
                if ROW[0] < abs(b) < ROW[1] and not self.rows[int(b < 0)]:
                    foot = np.interp(a, self.s, self.p[:, 0]), np.interp(a, self.s, self.p[:, 1])
                    if not self.crosses(walls, *self.to_car(foot), D[q]):
                        self.others[int(b < 0)].append((int(a / self.gap), abs(float(b))))
            for side in (0, 1):
                q = {a: b for a, b in self.others[side][-600:] if b < (self.open[side] or 0.0) - ROW[2]}
                if len(q) >= ROW_N and len(q) > ROW_SHARE * (max(q) - min(q) + 1) and np.ptp(np.percentile(list(q.values()), (25, 75))) < 1.5:
                    self.rows[side] = float(np.median(list(q.values())))
        if any(self.rows):
            self.between[self.other_row(np.stack(self.car.world(x, y), 1), (mine >= 0) & (self.sure[mine] > 2))] = -1
            j = len(self.p)
            while j > 4 and self.sure[j - 1] < 3 and self.n[j - 1] > 0:              # the last dashes of the chain, only seen from far
                j -= 1
            bad = np.nonzero(self.other_row(self.p[j:]))[0]
            if len(bad):
                for q in range(len(self.p) - 1, j + int(bad[0]) - 1, -1):
                    self.cut(q)
                mine[mine >= j + int(bad[0])] = -1

    def other_row(self, W, own=None):
        """Do these places of the map belong to the other row? The solid lines say it: to the one beyond the other row they are nearer than the chain is, from the one on this side they are further away.
        So does what goes on from there, dash by dash, past the end of the line. own: dashes of this chain, that is certain"""
        out, way = np.zeros(len(W), bool), np.zeros((len(W), 2))
        for k, sign in ((0, -1.0), (1, 1.0)):
            old, h = self.rim[k], self.now[k] or self.half[k]
            if len(W) and h and old is not None and self.car.t - old[1] < 0.5 and len(old[0]) > 5:
                _, d, i, nx, ny = self.beside(W[:, 0], W[:, 1], np.arange(len(old[0])) * 1.0, old[0])
                d = sign * d                                                         # from the line towards the middle of the road
                i = i & (((d < h - 0.55 * self.rows[k]) if self.rows[k] else False) | ((d > h + 0.65 * self.rows[1 - k]) if self.rows[1 - k] else False))
                out, way[i] = out | i, np.stack([-ny, nx], 1)[i]
        own = np.zeros(len(W), bool) if own is None else own
        todo = np.nonzero(out & ~own)[0].tolist()
        while todo:
            i = todo.pop()
            for z in (self.gap, -self.gap):
                d = np.hypot(*(W - W[i] - z * way[i]).T)
                j = int(d.argmin())
                if d[j] < 0.6 * self.gap and not out[j] and not own[j]:
                    out[j], way[j] = True, (W[j] - W[i]) / max(np.hypot(*(W[j] - W[i])), 1e-6)
                    todo.append(j)
        return out

    def fix_line(self, T, old):
        """No dash is near: the solid line, seen from here, must lie where it lay before. In a U-turn it also tells how far the car came."""
        x, y = T[:, 0], T[:, 1]
        r = np.hypot(x, y)
        wx, wy = self.car.world(x, y)
        _, d, i, nx, ny = self.beside(wx, wy, np.arange(len(old)) * 1.0, old)
        k = np.nonzero(i & (np.abs(d) < 2.0) & (r < 26))[0]
        if len(k) < 4:
            return
        k = k[np.linspace(0, len(k) - 1, min(len(k), 10)).astype(int)]
        H = np.zeros((len(k), 8))
        H[:, 0], H[:, 1], H[:, 2] = nx[k], ny[k], -nx[k] * (wy[k] - self.X[1]) + ny[k] * (wx[k] - self.X[0])
        self.car.correct(H, -d[k], np.diag((0.7 + 0.03 * r[k]) ** 2) + 0.2 ** 2)

    def look_down(self, walls, D, x, y, new):
        """The solid ink of this picture from above, and into the map with it. new = a picture later than the last one"""
        self.G = None
        if walls is None:
            return
        G = np.take(walls, self.cells)
        for a, b, n in ((0, 104, 9), (96, GX, 15)):                                  # wide patches are the floor beside the board, not lines
            patch = cv2.erode(G[a:b], np.ones((n, n), np.uint8))
            if patch.any():
                G[a:b][cv2.dilate(patch, np.ones((n + 6, n + 6), np.uint8)) > 0] = 0
        self.G, self.ground = G, G.tobytes()
        if new:
            k = D[:, 4] < 0.75
            self.scan.add(self.car.gone, self.car.bent, G[::2, ::2], x[k] + AHEAD, y[k])

    def mend(self, x, y, known):
        """The road that is believed now (a place every 0.5 cm, the first one 8 cm behind the car). Does it suddenly go somewhere else than a moment ago, does it not fit to the map of everything seen lately, and does the old
        one fit? Then dashes were lost for a moment, or a seam in the floor was followed: the chain goes on along the old road. True: the road ahead is another one now"""
        if self.ring is not None or self.G is None or len(self.p) < 3 or self.quality < TRUST:
            return False
        i, step = int(2 * (8.0 + ON_CM)), int(2 * scan.STEP)
        a, b = self.to_car((x[i::step], y[i::step]))
        n = min(int((max(known, 0.0) + 2.0 - ON_CM) / scan.STEP) + 1, 16, len(a))    # as far as something was seen of it, at most 34 cm
        old = self.scan.recall(ON_CM)
        if old is not None and len(a) > 5:
            u, v = old
            k = min(max(n, 6), len(u), len(a))
            if np.hypot(a[:k] - u[:k], b[:k] - v[:k]).max() > APART:
                half = [h for h in self.half if h] or [h for h in self.now if h] or [HALF]
                half = sum(half) / len(half)
                self.scan.ready(half)
                worse, (cost, marks) = self.scan.judge(a[:k], b[:k], half, self.gap)[0], self.scan.judge(u[:k], v[:k], half, self.gap)
                if worse > 0.0 > cost and worse - cost > BETTER:                     # both or none of them fit: the map does not know better
                    self.lay_on(u, v, marks)
                    return True
        if n > 5 and self.quality > GOOD:
            self.scan.keep(a[:n], b[:n])
        return False

    def lay_on(self, x, y, marks):
        """The road goes on along these places. Dashes of the chain that lie beside it are out, those that it goes through come in"""
        u, v = self.to_car(self.p.T)
        off = np.hypot(u[:, None] - x, v[:, None] - y).min(1)
        wrong = np.nonzero((u > x[0]) & (self.s > self.at) & (off > LAID))[0]
        for q in range(len(self.p) - 1, int(wrong[0]) - 1 if len(wrong) else len(self.p), -1):
            if len(self.p) > 3:
                self.cut(q)
        c, (u, v) = scan.STEP * np.arange(len(x)), self.to_car(self.p[-1])
        i = int(np.hypot(u - x, v - y).argmin())
        s = c + (self.s[-1] - c[i] if u > x[0] else self.at + ON_CM)                 # cm along the road for each of these places
        for q, a, b in marks:
            z = float(np.interp(q, c, s))
            if z > self.s[-1] + 0.6 * self.gap:
                w = np.array(self.car.world(a - AHEAD, b))
                far, side, look, _ = spread(np.array([a - AHEAD]), np.array([b]))
                self.add(len(self.p), w, self.info(far, side, look)[0], z)
        wx, wy = self.car.world(x - AHEAD, y)
        b = np.arange(int(math.ceil(s[0])), int(s[-1]) + 1)
        r = np.interp(b, s, np.hypot(x - AHEAD, y))
        self.fore[b % FORE_N] = np.stack([np.interp(b, s, wx), np.interp(b, s, wy), 1.0 / ((0.3 + 0.0012 * r * r) ** 2 + 0.3), np.full(len(b), self.car.t - FORE_S + LAID_S), b], 1)
        self.fore[np.arange(b[-1] + 1, b[-1] + 60) % FORE_N, 2] = 0.0                # what was believed further on belongs to the wrong road
        self.t_laid = self.car.t

    def follow_lines(self, walls, x, y, r, mine, t):
        """Each solid line is followed from where it lay in the picture before (or lies beside the known road) to where nobody saw a dash yet; the middle of the road is this line moved sideways by half a lane"""
        self.trace, self.between = [None, None], np.zeros(len(x), int)               # between the lines? 1 = yes, -1 = no: a piece of a line, or another lane, 0 = not known
        if self.G is None or self.ring is not None:
            return
        S, P = self.road(self.at - 12.0, self.at + 45.0)
        blind, bits, D, beside, found = not (mine[r < 20] >= 0).any(), list(zip(x.tolist(), y.tolist())), np.stack([x, y], 1), None, []
        for k, sign in ((0, 1.0), (1, -1.0)):
            old, go = self.rim[k], None
            fresh = old is not None and t - old[1] < 0.5 and len(old[0]) > 5
            if fresh:
                u, v = self.to_car(old[0].T)
                go = self.meet(u - AHEAD, v, *heading(u, v), ZIG[:11] * CELL)
            look = WIDER and (self.half[k] or OPEN) > OPEN - 0.3
            if go is None or look:                                                   # the first ink beside the middle is the line of this lane
                if beside is None:
                    g = np.arange(self.at + 5.0, S[-1] + 0.5 if len(S) > 1 else self.at, 1.0)      # no road there: nothing to look beside
                    beside = self.to_car((np.interp(g, S, P[:, 0]), np.interp(g, S, P[:, 1]))) if len(g) > 2 else ()
                if beside and look:
                    self.look_out(k, sign, beside[0] - AHEAD, beside[1])
                if beside and go is None:
                    far = self.open[k]
                    go = self.meet(beside[0] - AHEAD, beside[1], *heading(*beside), sign * np.arange(self.least(3.0), far + 3.0 if far else USUAL, CELL), far or self.half[k] or HALF)
            if go is None:
                continue
            T = np.array(self.follow(go[0], go[1], go[2] + math.pi, most=16)[:0:-1] + self.follow(*go, bits))
            if len(T) < 6:
                continue
            for _ in range(2):
                T[1:-1] = 0.25 * T[:-2] + 0.5 * T[1:-1] + 0.25 * T[2:]
            u, v = heading(T[:, 0], T[:, 1])
            if self.backwards(T, u, v, S, P):                                        # it was followed round the end of a turn into the line of the other side
                self.rim[k] = None
                continue
            N = np.stack([-v, u], 1)
            h = np.full(len(T), self.now[k] or self.half[k] or HALF)
            if len(D):                                                               # how far beside the dashes of this picture is it?
                q = T[None] - D[:, None]
                j = (q ** 2).sum(2).argmin(1)
                d = sign * (q[np.arange(len(j)), j] * N[j]).sum(1)
                i = (j > 0) & (j < len(T) - 1) & (r < 30)
                ok, sure = i & (d > self.least(3.0)) & (d < 9.8), i & (mine >= 0)
                if self.open[k]:                                                     # far from the line there is room for more than the dashes of the middle: only what lies about as far from it as they do is one of them
                    ok = i & (np.abs(d - h[j]) < 3.0)
                    self.between[i & (d < h[j] - 5.0)] = -1
                wide = sure & (d > self.least(3.0)) & (d < (WIDEST + self.open[k] - 7.0 if self.open[k] else WIDEST)) if fresh or (ok & sure).any() else ok & sure     # a wide corner: the line that was followed until here goes further out, the dashes do not
                if sure.sum() > 1 and not wide.any():                                # this is not the line of this lane
                    self.rim[k] = None
                    continue
                ok |= wide
                self.between[ok & (self.between == 0)] = 1
                self.between[i & (d < self.least(2.6))] = -1
                ok &= self.between > 0
                if ok.any():
                    K = np.exp(-np.abs(np.arange(len(T))[:, None] - j[ok]) / 8.0) / (0.3 + 0.03 * r[ok]) ** 2
                    h = (K @ d[ok] + 0.5 * h) / (K.sum(1) + 0.5)
                    self.now[k] = (self.now[k] or float(h.mean())) * 0.8 + 0.2 * float(np.median(d[ok]))
                    self.between[i & (self.between == 0) & (np.abs(d - h[j]) < 2.5)] = 1
            if blind and fresh:
                self.fix_line(T, old[0])
            found.append((k, sign, T, N, T - sign * h[:, None] * N, h))
        j = len(self.p)                                                              # the last dashes of the chain, only seen from far: do they lie between the lines?
        while j > 4 and self.sure[j - 1] < 3 and self.n[j - 1] > 0:
            j -= 1
        for k, sign, T, N, M, h in found:
            if j < len(self.p):
                u, v = self.to_car(self.p[j:].T)
                q = T[None] - np.stack([u - AHEAD, v], 1)[:, None]
                i = (q ** 2).sum(2).argmin(1)
                d = sign * (q[np.arange(len(i)), i] * N[i]).sum(1)
                bad = np.nonzero((i > 0) & (i < len(T) - 1) & ((d < self.least(2.6)) | (d > np.maximum(10.5, h[i] + (0.5 * h[i] if self.open[k] else 4.0)))))[0]
                if len(bad):
                    for q in range(len(self.p) - 1, j + int(bad[0]) - 1, -1):
                        self.cut(q)
                    mine[mine >= j + int(bad[0])] = -1
        for k, _, T, _, M, h in found:
            S, P = self.road(self.at - 12.0, self.at + 45.0)
            if len(S) < 2:
                break
            q = np.sqrt(((M[:, None] - T[None]) ** 2).sum(2).min(1)) > h - 0.6      # round a sharp corner of the outer line the middle would run in a loop: the points inside it are nearer to the line than half a lane
            if q.sum() < 6:
                continue
            M = M[q]
            wx, wy = self.car.world(M[:, 0], M[:, 1])
            z, d, i, _, _ = self.beside(wx, wy, S, P)
            c = np.r_[0.0, np.cumsum(np.hypot(np.diff(wx), np.diff(wy)))]
            on = np.nonzero(i & (np.abs(d) < 2.5))[0]
            if len(on):                                                              # as far as it goes on without a hole, and without a jump along the road: that would pull many cm of road together to one place
                on = on[:1 + int(np.r_[(np.diff(on) > 4) | (np.diff(z[on]) > 2.0 * np.diff(c[on]) + 2.0), True].argmax())]
            if len(on) > 1:                                                          # beside the road that was known before
                a, last = float(np.median((z - c)[on][-6:])), int(on[-1])
            else:                                                                    # it begins only past its end
                q = np.array([wx[0], wy[0]]) - P[-1]
                a, last = float(S[-1] + np.hypot(*q)), -1
                if np.hypot(*q) > 14.0 or abs(wrap(math.atan2(q[1], q[0]) - math.atan2(*(P[-1] - P[-2])[::-1]))) > 0.8:
                    self.rim[k] = None
                    continue
            z = np.where(np.arange(len(M)) <= last, z, c + a)
            z = np.maximum.accumulate(z) + 1e-6 * np.arange(len(z))
            self.trace[k], self.t_line = T, t
            w, old = np.stack(self.car.world(T[:, 0], T[:, 1]), 1), self.rim[k]
            if blind and old is not None and t - old[1] < 0.5:                       # without a dash the car holds on to the line as it was: only longer
                _, _, i, _, _ = self.beside(w[:, 0], w[:, 1], np.arange(len(old[0])) * 1.0, old[0])
                i = np.nonzero(i)[0]
                w = np.vstack([old[0], w[int(i[-1]) + 1:]])[-90:] if len(i) else w
            self.rim[k] = w, t
            b = np.arange(int(math.ceil(z[0])), int(z[-1]) + 1)
            if len(b) < 2:
                continue
            mx, my = np.interp(b, z, wx), np.interp(b, z, wy)
            q = np.hypot(np.interp(b, z, M[:, 0]), np.interp(b, z, M[:, 1]))
            v = 1.0 / ((0.3 + 0.0012 * q * q) ** 2 + (0.02 * np.maximum(b - self.s[-1], 0.0)) ** 2 + 0.04)
            F = self.fore[b % FORE_N]
            was, apart = (np.abs(F[:, 4] - b) < 0.5) & (t - F[:, 3] < FORE_S), np.hypot(F[:, 0] - mx, F[:, 1] - my)
            old = np.where(was & (apart < 1.5), F[:, 2] * 0.7, 0.0)
            new = np.stack([(F[:, 0] * old + mx * v) / (old + v), (F[:, 1] * old + my * v) / (old + v), old + v, np.full(len(b), t), b], 1)
            if math.hypot(*T[-1]) < ENDS and abs(T[-1, 1]) < 0.7 * T[-1, 0]:         # it ends near, in the middle of the picture: it turns there, and the road half a lane before that. Here it says nothing against a bend that was known
                turns = was & (apart >= 1.5) & (F[:, 2] > 0) & (b > z[-1] - h[-1])
                if turns.any() and apart[turns].max() > 2.0:
                    new[turns], mx[turns], my[turns] = F[turns], F[turns, 0], F[turns, 1]
            self.fore[b % FORE_N] = new
            q = np.arange(b[-1] + 1, b[-1] + 60)                                     # what was believed further on only counts if it still fits
            F = self.fore[q[0] % FORE_N]
            if F[4] == q[0] and math.hypot(F[0] - mx[-1], F[1] - my[-1]) > 2.0:
                self.fore[q % FORE_N, 2] = 0.0

    def backwards(self, T, u, v, S, P):
        """Does this line run against the road beside it? In 3.6 % of the pictures of 51 real first laps the right line was the left one, followed backwards"""
        if len(S) < 3:
            return False
        x, y = self.to_car(P.T)
        x = x - AHEAD
        a, b = heading(x, y)
        q = np.hypot(T[:, None, 0] - x[None], T[:, None, 1] - y[None])
        j = q.argmin(1)
        near = (q.min(1) < 10.0) & (j > 0) & (j < len(x) - 1)
        return near.sum() > 3 and float((u[near] * a[j[near]] + v[near] * b[j[near]]).mean()) < 0.0

    def place(self, s):
        """cm along the road -> number in the table of widths"""
        return ((s % self.ring if self.ring is not None else s) / WIDE_STEP).astype(int) % WIDE_N

    def width(self, s, usual):
        """Distance from the middle to the solid lines left and right at these places: as seen there, or the usual one"""
        b, out = self.place(np.maximum(np.asarray(s, float), 0.0) if self.ring is None else np.asarray(s, float)), []
        for k in (0, 1):
            h = self.half[k] or self.half[1 - k] or self.now[k] or self.now[1 - k] or usual
            w = np.clip(self.wide[k, b, 1] / 12.0, 0.0, 1.0)
            z = np.clip(self.wide[k, b, 0], 0.0 if self.open[k] else h - 2.2, h + 2.2) * w + h * (1 - w)       # a wide road may be narrower in places
            out.append(np.convolve(np.r_[z[0], z, z[-1]], [0.25, 0.5, 0.25], "valid") if len(z) > 2 else z)
        return out

    def beside(self, wx, wy, s=None, p=None):
        """Points of the map -> cm along the chain (or along the line of points p at cm s), cm beside it (+ = left), really beside a known piece?, normal"""
        if s is None:
            near = np.nonzero(np.abs(self.s - self.at) < self.reach(60.0))[0]
            if len(near) < 2:
                near = np.arange(max(0, len(self.p) - 6), len(self.p))
            s, p = self.s[near], self.p[near]
        A, G = p[:-1], np.diff(p, axis=0)
        n = np.maximum(np.hypot(G[:, 0], G[:, 1]), 1e-6)
        T = G / n[:, None]
        qx, qy = wx[:, None] - A[None, :, 0], wy[:, None] - A[None, :, 1]
        z = np.clip(qx * T[:, 0] + qy * T[:, 1], 0, n)
        fx, fy = qx - z * T[:, 0], qy - z * T[:, 1]
        i = (fx * fx + fy * fy).argmin(1)
        k = np.arange(len(wx))
        d = -fx[k, i] * T[i, 1] + fy[k, i] * T[i, 0]
        z = z[k, i]
        return s[i] + z, d, (z > 0.02) & (z < n[i] - 0.02) & (n[i] < 2.2 * self.gap), -T[i, 1], T[i, 0]

    # ---- the car on the road
    def where(self):
        """cm along the chain, cm beside it"""
        if len(self.p) < 2:
            return
        old = self.at
        S, P = self.road(self.at - self.reach(60.0), self.at + self.reach(60.0))     # past the last dash the solid lines show the road
        if len(S) < 2:
            S, P = self.s[-6:], self.p[-6:]
        s, d, *_ = self.beside(self.X[0:1], self.X[1:2], S, P)
        self.at, self.off = float(s[0]), float(d[0])
        if self.at <= self.s[0] + 0.05 and self.ring is None:                        # before the first dash
            ex, _ = self.to_car(self.p[0])
            self.at = float(self.s[0] - max(ex, 0.0))
        elif self.at >= S[-1] - 0.05 and self.ring is None:                          # past the end
            ex, _ = self.to_car(P[-1])
            self.at = float(S[-1] + max(-ex, 0.0))
        d = self.at - old
        if self.ring is not None:                                                    # round and round
            S = self.ring
            d = (d + S / 2) % S - S / 2
            self.at %= S
            self.since += d
        self.way += d

    def reach(self, cm):
        return cm if self.ring is None else min(cm, 0.45 * self.ring)

    # ---- the whole track
    def even(self, a, b, step=2.5):
        """The chain between cm a and b as points with equal steps (complex numbers) and their direction"""
        s = np.arange(a, b + 1e-6, step)
        z = np.interp(s, self.s, self.p[:, 0]) + 1j * np.interp(s, self.s, self.p[:, 1])
        d = np.unwrap(np.angle(np.gradient(z)))
        return s, z, d

    def know(self, road):
        """The whole road, as road.py worked it out: from here on the car drives on it"""
        self.fresh()
        self.track, self.ghost, self.half, self.fine = (road["q"], road["size"], road["S"]), road["ghost"], list(road["half"]), (road["z"], road["th"], road["k"])
        self.lay(*self.track)
        self.wide = road["wide"].copy()
        self.track_wide = self.wide.copy()
        self.open = list(road["open"])

    def carry(self, old, new, turn):
        """The car keeps its place beside the dash old when the map is moved so that this dash comes to new"""
        X, P = self.car.X, self.car.P
        z = new + turn * (X[0] + 1j * X[1] - old)
        X[0], X[1], X[2] = z.real, z.imag, X[2] + np.angle(turn)
        T = np.eye(8)
        T[0:2, 0:2] = [[turn.real, -turn.imag], [turn.imag, turn.real]]
        self.car.P = T @ P @ T.T + np.diag([0.3, 0.3, 0.001, 0, 0, 0, 0, 0])

    def lay(self, q, size, S):
        """The closed track three times in a row, so that the car always has road behind and before it"""
        p, n = np.stack([q.real, q.imag], 1), len(q)
        self.p, self.s = np.tile(p, (3, 1)), np.concatenate([size - S, size, size + S])
        self.L, self.n = np.tile(np.eye(2) * 6.0, (3 * n, 1, 1)), np.full(3 * n, 9)
        if self.ghost is not None and len(self.ghost) == n:
            self.n[np.tile(self.ghost, 3)] = 0
        self.hit, self.sure, self.miss, self.ring, self.bad = np.ones(3 * n), np.full(3 * n, 9), np.zeros(3 * n, int), S, 0.0
        self.at %= S
        self.since, self.found, self.fits = 0.0, False, np.full(5, 0.5)
        self.gap = float(np.median(np.abs(np.diff(q))))

    def find(self, piece=50.0):
        """The track is known but not where the car is: lay the last piece of road on it"""
        e = len(self.p) - 1
        while e > 0 and self.sure[e] < 3:
            e -= 1
        if e < 8 or self.s[e] - self.s[0] < piece:
            return
        q, size, S = self.track
        n = int(round(S / 2.5))
        g = np.arange(n) * S / n
        Q = np.interp(g, np.r_[0, size], np.r_[q[-1], q].real) + 1j * np.interp(g, np.r_[0, size], np.r_[q[-1], q].imag)
        _, z, _ = self.even(self.s[e] - piece, self.s[e], S / n)
        m = len(z)
        W = np.stack([np.roll(Q, -k)[:m] for k in range(n)])
        P, C = z - z.mean(), W.mean(1, keepdims=True)
        c = (np.conj(P) * (W - C)).sum(1)
        off = np.sqrt(np.maximum(((np.abs(P) ** 2).sum() + (np.abs(W - C) ** 2).sum(1) - 2 * np.abs(c)) / m, 0))
        j = int(off.argmin())
        came = self.s[e] - self.guess[0] if self.guess else -9.0
        if -1.0 < came < 90.0:                                                       # there was a first idea: does it still fit where the car must be now?
            k = (int(round(((self.guess[1] + came) % S) / S * n)) - m + 1 + np.arange(-2, 3)) % n
            i = int(k[off[k].argmin()])
            if off[i] > 0.65 or off[i] > off[j] + 0.2:
                self.guess = None
            elif came < 18.0:                                                        # it only counts when it still fits 18 cm further on
                return
            j = i if self.guess else j
        else:
            self.guess = None
        away = np.abs((np.arange(n) - j + n // 2) % n - n // 2) > 2
        if not self.guess and (off[j] > 0.6 or off[away].min() < min(2.2 * max(off[j], 0.2), off[j] + 0.6)):       # the first idea must fit very well here and clearly worse everywhere else
            return
        turn = c[j] / abs(c[j])
        end = float((g[j] + (m - 1) * S / n) % S)
        if not self.guess:
            self.guess = float(self.s[e]), end
            return
        self.guess = None
        Z = self.p[e, 0] + 1j * self.p[e, 1]
        self.carry(Z, C[j, 0] + turn * (Z - z.mean()), turn)
        self.at = (end + self.at - self.s[e]) % S
        self.lay(q, size, S)
        self.found = True
        if self.track_wide is not None:
            self.wide = self.track_wide.copy()

    def slip(self, x, y, r):
        """All dashes look the same: after a tight bend without a dash in the picture the car may believe to be one dash further on or back than it is.
        So every picture is also laid on the road one and two dashes further on and back; in the bends only the right place fits. If another one fits better for a while: there it is."""
        k = r < 32
        if k.sum() < 4:
            return False
        z, w = x[k] + AHEAD + 1j * y[k], 1.0 / (0.3 + 0.03 * r[k])
        near = (np.abs(self.s - self.at) < self.reach(75.0)) & (self.n > 0)
        s, Q = self.s[near], self.p[near, 0] + 1j * self.p[near, 1]
        X, best = self.car.X, []

        def road(a):
            c = np.interp([a, a - self.gap, a + self.gap], s, Q.real) + 1j * np.interp([a, a - self.gap, a + self.gap], s, Q.imag)
            return c[0], (c[2] - c[1]) / abs(c[2] - c[1])

        c, d = road(self.at)
        off, turn = (X[0] + 1j * X[1] - c) / d, np.exp(1j * X[2]) / d
        for i in range(5):
            c, d = road(self.at + (i - 2) * self.gap)
            P, H = c + off * d, turn * d
            for _ in range(2):
                W = P + H * z
                D = np.abs(W[:, None] - Q[None])
                j = D.argmin(1)
                ok = D[np.arange(len(z)), j] < 0.6 * self.gap
                if ok.sum() < 3:
                    break
                a, b, q = W[ok], Q[j[ok]], w[ok] / w[ok].sum()
                a0, b0 = (a * q).sum(), (b * q).sum()
                m = (np.conj(a - a0) * (b - b0) * q).sum()
                m /= max(abs(m), 1e-9)
                P, H = b0 + m * (P - a0), H * m
            e = np.abs((P + H * z)[:, None] - Q[None]).min(1)
            self.fits[i] += (float((np.minimum(e, 2.5) * w).sum() / w.sum()) - self.fits[i]) * 0.12
            best.append((P, H))
        i = int(self.fits.argmin())
        if i == 2 or self.fits[i] > 0.65 * self.fits[2] or self.fits[i] > self.fits[2] - 0.25:
            return False
        P, H = best[i]
        X[0], X[1], X[2] = P.real, P.imag, X[2] + float(np.angle(H / np.exp(1j * X[2])))
        self.car.P[:3, :3] += np.diag([0.5, 0.5, 0.003])
        self.at = (self.at + (i - 2) * self.gap) % self.ring
        self.fits = np.full(5, 0.5)
        self.bad, self.slips = 0.0, self.slips + 1
        return True

    def near_by(self, chain, wide=26.0):
        """The pictures do not fit any more: lay the chain of dashes that is seen now on the known road near by"""
        q = self.choose(chain, wrap(self.road_way() - self.X[2]))
        if q is None:
            return False
        x, y = self.on_floor(q)
        ok = np.hypot(x, y) < 34
        x, y = x[ok][:9], y[ok][:9]
        if len(x) < 4 or np.hypot(x[0], y[0]) > 22:
            return False
        z, w = x + AHEAD + 1j * y, 1.0 / (0.3 + 0.03 * np.hypot(x, y))
        w = w / w.sum()
        near = (np.abs(self.s - self.at) < self.reach(90.0)) & (self.n > 0)
        s, Q = self.s[near], self.p[near, 0] + 1j * self.p[near, 1]
        best = (9.0,)
        for i in np.nonzero(np.abs(s - self.at - abs(z[0])) < wide)[0]:
            j = np.arange(i, i + 3)
            if j[-1] >= len(Q):
                break
            a, b, u = z[:3], Q[j], w[:3] / w[:3].sum()
            for _ in range(3):                                                       # first the three nearest dashes in their order, then all of them
                a0, b0 = (a * u).sum(), (b * u).sum()
                m = (np.conj(a - a0) * (b - b0) * u).sum()
                m /= max(abs(m), 1e-9)
                W = b0 + m * (z - a0)
                D = np.abs(W[:, None] - Q[None])
                k = D.argmin(1)
                ok = D[np.arange(len(z)), k] < 0.6 * self.gap
                if ok.sum() < 3:
                    break
                a, b, u = z[ok], Q[k[ok]], w[ok] / w[ok].sum()
            e = float((np.minimum(np.abs(W[:, None] - Q[None]).min(1), 2.5) * w).sum())
            if e + 0.01 * abs(s[i] - self.at - abs(z[0])) < best[0]:
                best = e + 0.01 * abs(s[i] - self.at - abs(z[0])), e, b0 - m * a0, m, s[i] - abs(z[0])
        if best[0] > 8.0 or best[1] > 0.5:
            return False
        X = self.car.X
        X[0], X[1], X[2] = best[2].real, best[2].imag, X[2] + float(np.angle(best[3] / np.exp(1j * X[2])))
        self.car.P[:3, :3] += np.diag([1.0, 1.0, 0.005])
        self.at = float(best[4] % self.ring)
        self.fits, self.bad, self.slips = np.full(5, 0.5), 0.0, self.slips + 1
        return True

    def road_way(self):
        """Direction of the known road a little ahead of the car"""
        a, b = (np.array([np.interp(self.at + q, self.s, self.p[:, i]) for i in (0, 1)]) for q in (4.0, 14.0))
        return math.atan2(b[1] - a[1], b[0] - a[0])

    def check(self, t, r, mine, chain):
        """On the known track: do the pictures still fit? If not for a while, the place is wrong: learn anew what is ahead, look for the place again."""
        k = np.nonzero((np.abs(self.s - self.at) < self.reach(60.0)) & (self.n > 0))[0]
        a, b = self.to_car(self.p[k].T)
        a = a - AHEAD
        k = k[(a > 7.5) & (a < (28.0 if self.found and self.since < 60 else 18.0)) & (np.abs(b) < 0.55 * a)]       # these dashes must be in the picture (just found its place: also what is further ahead)
        if len(k) or (r < 20).sum() >= 3:
            fits = np.isin(k, mine).mean() if len(k) else 1.0 if (mine[r < 20] >= 0).any() else 0.5
            self.bad = max(0.0, self.bad + (0.1 if fits < 0.4 else 0.02 if fits < 0.6 else -0.1))
            if self.bad > 1.5:
                self.strikes = self.strikes + 1 if self.since < 0.4 * self.ring else 0
                self.fresh()
                if self.strikes >= 2:                                                # twice wrong soon after the place was found: this is another road, learn it from the beginning
                    self.track, self.track_wide, self.strikes = None, None, 0
                self.lost += 1
                self.t_near = t

    def lines_map(self):
        """The solid lines as the car saw them: left, right (n x 2, cm, axes of the map). The lap is closed: two closed lines (after the last point comes the first). Before that: the part seen so far"""
        if len(self.p) < 3:
            return np.zeros((0, 2)), np.zeros((0, 2))
        a, b = (0.0, self.ring - 1.0) if self.ring is not None else (float(self.s[0]), float(self.s[-1]))
        (x, y, th, _), _ = self.path(0.0, b - a, 1.0, at=a)
        left, right = self.width(a + np.arange(len(x)), HALF)
        return np.stack([x - np.sin(th) * left, y + np.cos(th) * left], 1), np.stack([x + np.sin(th) * right, y - np.cos(th) * right], 1)

    def path(self, back=14.0, ahead=60.0, step=0.5, smooth=2.6, at=None):
        """The middle line around the car (or around cm at) as a smooth curve: x, y, direction, bend, and up to which cm ahead of the car the road was really seen"""
        at = self.at if at is None else at
        if self.ring is not None and self.fine is not None:
            z, th, k = self.fine
            g = (np.arange(at - back, at + ahead + step / 2, step) % self.ring) / self.ring * len(z)
            i, f = np.floor(g).astype(int) % len(z), g % 1
            j = (i + 1) % len(z)
            p, h = z[i] * (1 - f) + z[j] * f, np.exp(1j * th[i]) * (1 - f) + np.exp(1j * th[j]) * f
            return (p.real, p.imag, np.unwrap(np.angle(h)), k[i] * (1 - f) + k[j] * f), 2 * self.ring
        k = np.nonzero((self.s > at - back - 22) & (self.s < at + ahead + 10))[0]
        s, p = self.s[k], self.p[k]
        w = np.trace(np.linalg.inv(self.L[k] + np.eye(2) * 1e-3), axis1=1, axis2=2) + 0.05          # unsure places count less
        h = max(smooth, 1.15 * self.gap)
        if self.ring is None and len(self.s):                                        # the solid lines: in a hole between the dashes and past the last one they carry the road on
            e, z = self.road(self.s[-1] - 1.0, at + ahead + 10)
            if len(e) > 1 and self.car.t - self.t_laid < LAID_S and math.hypot(*(z[1] - self.p[-1])) > e[1] - self.s[-1] + 3.0:       # just laid on by memory, and the first place behind the last dash lies further away than the road to it is long: it does not go on from there, it is the end of a line beside it
                e = e[:0]
            q, f, v = self.known(at - back - 10, e[-1] if len(e) else self.s[-1])
            real = self.n[k] > 0
            if real.sum() > 1:                                                       # between two dashes that are not far apart: a smooth curve from one to the other
                a, g = between(s[real], p[real], NEIGHBOUR)
                f, v = np.vstack([g, f]), np.r_[np.interp(a, s[real], w[real]), v]
                free = np.abs(q[:, None] - a[None]).min(1) > 1.0 if len(a) else np.ones(len(q), bool)
                near = real | (np.abs(s[:, None] - a[None]).min(1) > 1.0 if len(a) else True)
                s, p, w = s[near], p[near], w[near]
                q, free = np.r_[a, q], np.r_[np.ones(len(a), bool), free]
                q, f, v = q[free], f[free], v[free]
            if len(q) > 5:
                near = (np.abs(at - back + np.arange(int((back + ahead) / step) + 1) * step - q[:, None]) < 3.2).sum(0)
                s, p, w = np.r_[s, q], np.vstack([p, f]), np.r_[w, 3.0 * v]
                k = np.argsort(s, kind="stable")
                s, p, w = s[k], p[k], w[k]
                h = np.interp(np.convolve(np.pad(near, 4, "edge"), np.ones(9) / 9, "valid"), [2, 5], [h, FINE])
        if len(s) < 2:
            return None
        a = min(at - back, float(s[-1]) - 5.0)                                  # begins on the known part, also when the car is far past its end
        skip = int(round((at - back - a) / step))
        h = np.r_[np.full(skip, h[0]), h] if np.ndim(h) else h
        return tuple(q[skip:] for q in curve(s, p, w, at - back - skip * step, at + ahead, step, h)), float(s[-1] - at)


def between(s, p, most):
    """Places every cm on a smooth curve through the points p (at cm s), only between neighbours not further apart than most: cm, places"""
    L = np.maximum(np.diff(s), 1e-3)
    d = np.diff(p, axis=0) / L[:, None]                                              # direction from one to the next; at each point a mean of both sides, the nearer one counts more
    m = np.vstack([d[:1], (d[:-1] * L[1:, None] + d[1:] * L[:-1, None]) / (L[1:] + L[:-1])[:, None], d[-1:]])
    if len(d) > 1:
        m[0], m[-1] = 1.5 * d[0] - 0.5 * m[1], 1.5 * d[-1] - 0.5 * m[-2]
    q = np.arange(math.ceil(s[0]), s[-1], 1.0)
    i = np.clip(np.searchsorted(s, q, "right") - 1, 0, len(L) - 1)
    near = np.hypot(*np.diff(p, axis=0).T)[i] < most
    i, q = i[near], q[near]
    u, n = ((q - s[i]) / L[i])[:, None], L[i][:, None]
    return q, (1 + 2 * u) * (1 - u) ** 2 * p[i] + u * (1 - u) ** 2 * n * m[i] + u * u * (3 - 2 * u) * p[i + 1] + u * u * (u - 1) * n * m[i + 1]


def curve(s, p, w, a, b, step, h):
    """A smooth curve near the points p (at cm s, unsureness w), from a to b; past the points it goes on with the last bend. h = how many cm it smooths over (one number or one for each step)"""
    g = np.arange(a, b + step / 2, step)
    # direction and bend as a cubic spline would be too nervous: weighted local parabola for x(s) and y(s)
    h = np.broadcast_to(np.resize(h, len(g)) if np.ndim(h) else h, g.shape)[:, None]
    lo, hi = s[0], s[-1]
    c = np.clip(g, lo, hi)
    u = (s[None] - c[:, None]) / h
    K = np.exp(-0.5 * u * u) / w[None]
    Z = np.stack([np.ones_like(u), u, u * u], 2)
    A = np.einsum("ij,ijk,ijl->ikl", K, Z, Z) + np.diag([1e-9, 1e-9, 0.02])[None] * K.sum(1)[:, None, None]
    B = np.einsum("ij,ijk,jm->ikm", K, Z, p)
    C = np.linalg.solve(A, B)
    q, v, m = C[:, 0], C[:, 1] / h, 2 * C[:, 2] / h ** 2
    n = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-6)
    th, k = np.unwrap(np.arctan2(v[:, 1], v[:, 0])), (v[:, 0] * m[:, 1] - v[:, 1] * m[:, 0]) / n ** 3
    k = np.clip(k, -1.0 / TIGHTEST, 1.0 / TIGHTEST)
    for rng, sign in ((np.nonzero(g > hi)[0], 1), (np.nonzero(g < lo)[0][::-1], -1)):               # past the known part: an arc
        if len(rng):
            j = rng[0] - sign
            if 0 <= j < len(g):
                ka = float(np.clip(np.mean(k[max(0, j - 8):j + 1]), -FLAT, FLAT)) if sign > 0 else 0.0
                d = np.arange(1, len(rng) + 1) * step * sign
                t = th[j] + ka * d
                q[rng, 0], q[rng, 1] = q[j, 0] + np.cumsum(np.cos(t - ka * step * sign / 2)) * step * sign, q[j, 1] + np.cumsum(np.sin(t - ka * step * sign / 2)) * step * sign
                th[rng], k[rng] = t, ka
    return q[:, 0], q[:, 1], th, k
