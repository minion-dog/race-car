"""Follows the dashed line. In: one picture and its time. Out: steering byte, throttle byte, word for the screen."""
import cv2
import numpy as np

import eyes

LOOK = 13.0                    # aim this many cm ahead of the camera
AXLE = 3.5                     # camera to rear axle, cm
# measured on the old car, 20-21 Dec: bend (1/cm, + = left) for the steering byte
BYTES = [0xC0, 0x9A, 0x8A, 0x80, 0x75, 0x66, 0x40]
BENDS = [-0.105, -0.040, -0.0144, 0.0017, 0.0045, 0.025, 0.064]
PUSH, PUSH_S = 0xA4, 0.5       # from standing it needs a short push
PUSH_MAX, SOFT = 0xB8, 0x18
CRUISE, CRUISE_MAX = 0x96, 0xA2
BEND_GAS = 4                   # more throttle in bends, bytes
HOLD_S = 1.0                   # line gone: keep turning the same way this long, then stop


class Driver:
    def __init__(self, horizon=eyes.HORIZON):
        self.horizon = horizon
        self.start()

    def start(self):
        self.line, self.bend, self.cruise = [], 0.0, CRUISE
        self.t_seen = self.t_push = None
        self.seen = self.stuck = 0
        self.still_since, self.prev = None, None

    def _standing(self, img, t):
        """True when the floor has not moved in the picture for a second although it should drive."""
        g = cv2.resize(cv2.cvtColor(img[230:], cv2.COLOR_BGR2GRAY), (160, 33), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev is None or np.abs(g - self.prev).mean() > 2.0:
            self.prev, self.still_since = g, t
        return t - self.still_since > 1.0

    def step(self, img, t):
        self.line = eyes.middle_line(img, self.horizon)
        if self.line:
            self.seen += 1
            self.t_seen = t
            P = np.array([(x + AXLE, y) for x, y, _, _ in self.line])
            d = np.hypot(P[:, 0], P[:, 1])
            k = int(np.searchsorted(d, LOOK + AXLE))
            if k == 0:
                x, y = P[0]
            elif k == len(P):
                x, y = P[-1]
            else:
                w = (LOOK + AXLE - d[k - 1]) / max(d[k] - d[k - 1], 1e-6)
                x, y = P[k - 1] + w * (P[k] - P[k - 1])
            self.bend += 0.6 * (2 * y / (x * x + y * y) - self.bend)
            word = "LINE"
        elif self.t_seen is not None and t - self.t_seen < HOLD_S:
            if abs(self.bend) > 0.02:
                self.bend = float(np.sign(self.bend)) * 0.105                # it was turning: turn fully
            word = "HOLD"
        else:
            self.seen, self.t_push, self.prev = 0, None, None
            return 0x80, 0x80, "NO LINE"
        steer = int(round(np.interp(self.bend, BENDS, BYTES)))
        if self.seen < 3 and self.t_push is None:
            return steer, 0x80, word
        if self.t_push is None:
            self.t_push = t
        elif self._standing(img, t):
            self.t_push, self.prev = t, None
            self.stuck += 1
            self.cruise = min(self.cruise + 1, CRUISE_MAX)
        if t - self.t_push < PUSH_S:                       # turned wheels hold the car back: start with them nearly straight
            return int(np.clip(steer, 0x80 - SOFT, 0x80 + SOFT)), min(PUSH + 4 * self.stuck, PUSH_MAX), word
        return steer, self.cruise + int(round(BEND_GAS * min(1.0, abs(self.bend) / 0.07))), word
