"""Line Car 2: v13's driving (pilot10.py, not changed) with Line Car's eyes.
In: one picture and its time. Out: steering byte, throttle byte, word for the screen."""
import numpy as np

import eyes
import pilot10

# The numbers of THIS car (WL_FPV_CAR_XXXXXXXX), 24 Dec 2026. In the 23:29 drive it missed two right corners: it began to turn about 0.4 s too late.
CHANGED = {
    "cruise_byte": 0x94, "cruise_min": 0x90, "cruise_max": 0x9A,      # 23:29 had 0x8E: it crawled and stood
    "speed_target_cm_s": 18.0, "speed_band_cm_s": 2.0, "boost_max": 4,
    # Its circles do not depend on the speed: left about 17 cm, right about 12 (shiral2571-alt measured this car; my view from above: left 18).
    # A little less than that here, so it turns in early: too early can still be corrected, too late cannot.
    "steer_map": [[0, 0.052], [12, 0.038], [31, 0.014], [50, -0.005], [67, -0.025], [83, -0.044], [100, -0.066]],
    "delay_s": 0.30,
    "look_cm": 12.5, "look_min_cm": 8.3, "look_tight": 1.08, "look_far_left_cm": 16.0, "look_far_right_cm": 16.0, "right_out_cm": 0.0,
    "smooth": 0.15, "extend_cm": 4.0,
}
# Line gone in a bend: keep turning this long. v13 stopped after 1.2 s, in the middle of the U-turn, where it cannot see the line.
# Idea (not code) from bnayaamitay, Haim-Barby and shiral2571-alt: their cars also keep turning through the blind part of a bend.
BEND_HOLD_S, STRAIGHT_HOLD_S = 5.0, 1.2


class Eyes(pilot10.Eyes):
    """v13 only accepts dashes up to 4.8 cm long. On the white board of 24 Dec they look longer, so it was blind there."""

    line, left_ok = [], False

    def look(self, picture):
        self.line = eyes.middle_line(picture, eyes.HORIZON, self.left_ok)
        self.chain = [(x, y) for x, y, _, _ in self.line]
        self.row_px = [(u, v) for _, _, u, v in self.line]
        self.n_marks = len(self.line)


class Pilot(pilot10.Pilot):
    """v13's pilot with a better speed reading. The old one took the nearest dash in the next picture for the same dash. If the car moves more than
    half a dash gap between two pictures (28 cm/s and 70 ms), that is the wrong dash: it read "standing" and gave more and more throttle."""

    def reset(self):
        super().reset()
        self.v_own, self.n_flip = 0.0, 0

    def _speed(self, prev, chain, t):
        """cm/s from the dashes of two pictures, or None. Looks for every dash where it should be by now at the last known speed."""
        if prev is None or not prev[1] or not chain or not 0.0 < t - prev[0] < 0.25:
            return None
        dt, B, d = t - prev[0], np.array(chain), []
        for x, y in prev[1]:
            e = np.hypot(B[:, 0] - (x - max(self.v_own, 0.0) * dt), B[:, 1] - y)
            j, r = int(e.argmin()), float(np.hypot(x, y))
            if e[j] < 2.2 and x > 0.7 * r:                       # not more than 45 degrees to the side
                d.append((r - float(np.hypot(*B[j]))) * r / x)   # how much closer it came, counted along the car's own direction
        return float(np.median(d)) / dt if len(d) >= 2 else None

    def _look(self, small, t):
        """Look once, and do not believe everything. Drives of 25 Dec 00:38: in a right bend it took the "#1" on the board for the line and
        steered hard left, off the board. So: from hard right to hard left only when the line is there in 3 pictures in a row."""
        side = 1.0 if eyes.CLOCKWISE else -1.0
        self.eyes.left_ok = side * self.s > 0.3 and t - self.t_seen < 0.3          # s: + = left
        self.eyes.look(small)
        want = self._steer_for(self.eyes.chain, t)[0] if self.eyes.chain else 0.0
        flip = side * self.s < -0.5 and side * want > 0.5
        self.n_flip = self.n_flip + 1 if flip else 0
        if 0 < self.n_flip < 3:
            self.eyes.chain, self.eyes.row_px = [], []
        if self.eyes.chain and t - self.t_seen > self.cfg["lost_s"]:
            if abs(want) > 0.3 and want * self.bend_mem < 0.0:   # the line is back and leads the other way: the old bend is behind the car now
                self.bend_mem = -self.bend_mem
            if abs(want) > 0.3 and want * self.turn_mem < 0.0:
                self.turn_mem = -self.turn_mem

    def step(self, small, t):
        pilot10.dash_speed = self._speed                         # the throttle, the push and the standstill check use this reading too
        before = self.prev
        self._look(small, t)
        self.eyes.look = lambda picture: None                    # already looked at this picture
        try:
            out = super().step(small, t)
        finally:
            del self.eyes.look
        if self.v is not None:
            self.v_own += (self.v - self.v_own) * min((t - before[0]) / 0.25, 1.0)
        self.v_show = self.info["v"] = max(self.v_own, 0.0)
        return out

class Driver:
    def __init__(self):
        self.pilot = Pilot(CHANGED)
        self.pilot.cam.f, self.pilot.cam.height_cm = eyes.FOCAL, eyes.CAM_H
        self.pilot.eyes = Eyes(self.pilot.cam, self.pilot.cfg)
        self.pilot.eyes.set_horizon(eyes.HORIZON)
        self.bend = self.speed = 0.0
        self.racing = False
        self.last = 0x80

    @property
    def line(self):
        return self.pilot.eyes.line

    def start(self):
        self.pilot.reset()
        self.last = 0x80
        self.racing = True

    def stop(self):
        self.racing = False

    def step(self, img, t):
        if not self.racing:                       # before G only look: from a standing car it would learn a far too high throttle
            self.pilot.eyes.look(img)
            return 0x80, 0x80, "LINE" if self.line else "NO LINE"
        self.pilot.cfg["hold_s"] = BEND_HOLD_S if abs(self.pilot.s) > 0.9 else STRAIGHT_HOLD_S
        wheel, gas, info = self.pilot.step(img, t)
        self.bend, self.speed = self.pilot._kappa_of(wheel), info["v"]
        return self._calm(int(round(64 + 1.28 * wheel))), gas, {"GO": "LINE", "HOLD": "HOLD"}.get(info["mode"], "NO LINE")

    def _calm(self, b):
        """No new command for tiny changes: below about 8 % the wheels do not move at all, the steering motor only buzzes."""
        if abs(b - 0x80) <= 5:
            b = 0x80
        elif abs(b - self.last) < 5 and b not in (0x40, 0xC0):
            b = self.last
        self.last = b
        return b
