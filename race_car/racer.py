"""Drives a planned line (x, y, heading, bend for every half centimetre). The place on the board comes from place.py."""
import math

import numpy as np

from place import BEND, WHEEL

SET = dict(reach_cm=10.0, damp=1.7, lead_s=0.07, v=30.0, v_straight=30.0, straight_r=30.0, brake=70.0, speed_up=45.0)
# speed straight ahead for a throttle byte (up to 0x96 measured on this car, above that estimated) and what is left of it at full steering
GAS, SPEED = np.array([0x89, 0x90, 0x92, 0x95, 0x98, 0x9C, 0xA4, 0xB4], float), np.array([2.0, 16.3, 18.9, 25.0, 27.5, 32.0, 43.0, 65.0])
BYTES = np.arange(0x8A, 0xB5)
KICK, KICK_S, STAND_S = 0xA4, 0.28, 0.65                # to begin to roll the car needs a push (every real start had one); if it stands, push again, a bit harder
TURNS = np.linspace(0, 1, 11)
KEEP = np.interp(BYTES, [0x90, 0x95], [0.75, 1.05])
TABLE = np.array([np.interp(BYTES, GAS, SPEED) * (1 - (1 - KEEP) * u * u) for u in TURNS])


def gas_for(v, turn):
    return float(np.interp(v, TABLE[int(round(min(turn, 1.0) * 10))], BYTES))


class Racer:
    def __init__(self, line, **cfg):
        self.c = dict(SET, **cfg)
        z = np.load(line) if isinstance(line, str) else line
        self.X, self.Y, self.K, self.TH = (np.asarray(z[q], float) for q in ("x", "y", "k", "th"))
        self.n, self.ds = len(self.X), float(z["ds"])
        k3 = np.concatenate([self.K] * 3)
        self.Ks = np.convolve(k3, np.ones(5) / 5, "same")[self.n:2 * self.n]
        self.plan()
        self.reset()

    def plan(self):
        """The speed for every point: slower where the line bends, braking in time."""
        c, n, ds = self.c, self.n, self.ds
        w = int(4 / ds)
        k = np.convolve(np.concatenate([np.abs(self.K)] * 3), np.ones(2 * w + 1) / (2 * w + 1), "same")[n:2 * n]
        v = np.where(k > 1.0 / c["straight_r"], c["v"], c["v_straight"]).astype(float)
        for _ in range(2):
            for i in range(n):
                v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * c["speed_up"] * ds))
            for i in range(n - 1, -1, -1):
                v[i] = min(v[i], math.sqrt(v[(i + 1) % n] ** 2 + 2 * c["brake"] * ds))
        self.V = v

    def reset(self):
        self.i, self.power, self.t_last, self.t_go, self.model, self.info = None, 1.0, None, None, 0.0, {}
        self.t_kick, self.t_roll, self.kicks = None, None, 0

    def nearest(self, x, y, th):
        near = np.arange(self.n) if self.i is None else (self.i + np.arange(-40, 80)) % self.n
        d = (self.X[near] - x) ** 2 + (self.Y[near] - y) ** 2 + 60.0 * (1 - np.cos(self.TH[near] - th))
        j = int(np.argmin(d))
        if self.i is not None and d[j] > 100.0:                                      # far away from where it was: look everywhere again
            self.i = None
            return self.nearest(x, y, th)
        self.i = int(near[j])
        return self.i

    def step(self, x, y, th, v, t, gains=(1.0, 1.0, 0.0), v_now=None, most=None):
        """x, y, th, v = where the car will be when this command begins to work. Returns wheel 0..100 and the throttle byte."""
        c, n = self.c, self.n
        i = self.nearest(x, y, th)
        e = -(x - self.X[i]) * math.sin(self.TH[i]) + (y - self.Y[i]) * math.cos(self.TH[i])      # + = left of the line
        a = (th - self.TH[i] + math.pi) % (2 * math.pi) - math.pi
        ff = float(self.Ks[(i + int(round(v * c["lead_s"] / self.ds))) % n])
        L = c["reach_cm"]
        want = ff - max(-6.0, min(6.0, e)) / L ** 2 - c["damp"] * a / L
        cmd = (want - gains[2]) / (gains[0] if want > 0 else gains[1])
        wheel = float(np.interp(-cmd, -BEND, WHEEL))
        turn = abs(wheel - 50.0) / 50.0
        goal = float(self.V[(i + int(round(v * 0.15 / self.ds))) % n])
        if most is not None:
            goal = min(goal, most)
        if abs(e) > 2.0:                                                             # more than 2 cm beside the planned line: slower until it is back
            goal = min(goal, max(20.0, goal * max(0.6, 1.0 - 0.15 * (abs(e) - 2.0))))
        v0 = v if v_now is None else v_now
        dt = 0.0 if self.t_last is None else min(max(t - self.t_last, 0.0), 0.2)
        if self.t_go is None:
            self.t_go = t
        self.t_last = t
        self.model += (goal - self.model) * min(1.0, dt / (0.45 if goal > self.model else 0.28))
        if t - self.t_go > 1.0 and v0 > 6.0:                                         # faster or slower than the table says? learn it (battery, floor)
            self.power = min(1.4, max(0.6, self.power * (1 + 0.5 * dt * (v0 - self.model) / max(goal, 10.0))))
        aim = goal + 0.5 * max(-8.0, min(8.0, goal - v0))
        gas = int(min(max(round(gas_for(max(aim, 5.0) / self.power, turn)), 0x80), 0xB4))
        if v0 - goal > 5.0:                                                          # much too fast for what comes: let go, that brakes best
            gas = 0x80
        if v0 > 4.0:
            self.t_roll = t
        if self.t_kick is None or (t - self.t_kick > STAND_S and (self.t_roll is None or t - self.t_roll > STAND_S)):
            self.kicks = 0 if self.t_kick is None or (self.t_roll or -9.0) > self.t_kick else self.kicks + 1
            self.t_kick = t
        if t - self.t_kick < KICK_S and v0 < 0.8 * max(goal, 15.0):
            gas = max(gas, min(KICK + 4 * self.kicks, 0xB4))
        self.info = dict(e=e, a=a, goal=goal, i=i)
        return wheel, gas