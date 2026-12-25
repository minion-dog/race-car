"""Race pilot, started again from zero (21 Dec 2026).

Why from zero. REAL (our races of 20 Dec, 21:15 / 21:19 / 21:43, car with power, pilot v6.2):
  - the throttle ran away: it rose whenever the speed could not be read, and on the real car the speed reading was
    0 or a filler half the time. It reached 35 % in his hand and 50 % later; the car shot off the board.
  - it never stopped off the track: floor tile lines and wall edges counted as "road". 20 s driving on the bare floor.
  - the steering flipped from full left to full right, also on a straight road.

So this pilot has only three rules, and none of them needs the car's speed:
  1. It looks for ONE thing: the dashed centre line (a row of at least 3 short black marks on a bright board).
     Tile joints, wall edges and solid lines are long, so they can never be a dash.
  2. It moves only while it sees that row. Not seen for lost_s seconds -> throttle 0x80 (stop). It never drives blind.
  3. The throttle is one fixed, slow byte that the user sets with + and -. No push at the start (the push of the
     first version made the car 3 times too fast). If the car does not start, a few bytes are added, one at a time.
Steering: aim at the point of the dashed row look_cm ahead (pure pursuit), so the car straddles the dashes.

NOT tested on the real car yet. Tested on his real recordings only (see tests/test_pilot0_real.py).
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Cam:
    """Flat-floor camera at 640x360. REAL (our car, 20 Dec): horizon row 195, height 3.1 cm, f about 270 px."""
    w: int = 640
    h: int = 360
    f: float = 270.0
    cx: float = 320.0
    horizon: float = 195.0
    height_cm: float = 3.1

    def to_floor(self, u, v):
        dv = np.maximum(v - self.horizon, 1e-3)
        x = self.height_cm * self.f / dv
        return x, -(u - self.cx) * x / self.f                    # x ahead, y to the LEFT, in cm

    def to_image(self, x, y):
        x = np.maximum(x, 1e-3)
        return self.cx - y * self.f / x, self.horizon + self.height_cm * self.f / x


DEFAULTS = {
    # REAL (v7 run, 20 Dec 23:16, fresh battery, speed measured from how fast the dashes come closer):
    #   push 0xA4 for 0.5 s + cruise 0x96 -> the car stood 0.75 s, then 36 cm/s, then 25 cm/s at 0x96. Far too fast:
    #   the corner came 0.7 s after it was first seen and the car ran off the board.
    #   25 cm/s at 0x96 fits the other team's table for a healthy car: speed = 6 + 2.06 * (byte - 0x8E).
    "cruise_byte": 0x91,      # the slow throttle byte, about 12 cm/s on a fresh battery (+ / - change it)
    "nudge_max": 6,           # if the car does not start: one byte more every nudge_s, at most this many
    "nudge_s": 0.4,
    "stand_s": 1.2,           # "does not start" = the dashes have not moved for this long while it should drive
    "start_frames": 2,        # the row must be seen in this many pictures in a row before the car starts
    "lost_s": 0.25,           # the dashed row not seen for this long -> stop
    "look_cm": 13.0,          # aim at the dashed row this far ahead of the camera
    "r_lock_cm": 14.0,        # turning radius at full lock (another team's car: 12.9 right, 15.6 left; ours: not measured)
    "dead": 0.12,             # the steering does nothing in the first ~12 % around the middle
    "cam_ahead_cm": 3.5,      # camera ahead of the rear axle
    "smooth": 0.3,            # 0 = no smoothing of the steering
    "min_dashes": 3,          # how many marks in a row make "the dashed line"
    "far_cm": 40.0,           # marks farther than this are ignored
    "contrast": 0.55,         # a pixel belongs to a mark if it is darker than this share of the board around it
    "ink": 0.36,              # and the whole mark must be this dark: real ink is 0.10-0.30, a floor joint 0.4+
}


class Eyes:
    """Finds the dashed centre line in one 640x360 picture."""

    def __init__(self, cam, cfg):
        self.cam, self.cfg = cam, cfg
        self.dash_px = np.zeros((cam.h, cam.w), np.uint8)       # for the HUD: the marks of the row it follows
        self.chain = []                                         # [(x cm ahead, y cm left)] nearest first
        self.n_marks = 0                                        # dash-like marks in the picture
        self.n_other = 0                                        # dark things that are not dashes
        self.top = int(cam.horizon + cam.height_cm * cam.f / cfg["far_cm"])
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57))    # wider than the nearest dash (about 40 px)

    def look(self, bgr):
        cam, c = self.cam, self.cfg
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        roi = gray[self.top:]
        closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, self.kernel)            # the board with the marks painted out
        dark = ((roi.astype(np.float32) < c["contrast"] * closed.astype(np.float32)) & (closed > 70)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
        marks, other = [], 0
        H, W = roi.shape
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 14:
                continue
            if x <= 1 or x + w >= W - 1 or y <= 0 or w > 200 or h > 110:      # cut by the picture, or far too big
                other += 1
                continue
            sub = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            cnt = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            cnt = max(cnt, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)                                         # the mark as a turned rectangle
            box = cv2.boxPoints(rect) + np.array([x, y + self.top], np.float32)
            rw, rh = rect[1]
            fill = area / max(rw * rh, 1.0) if min(rw, rh) >= 1.5 else 1.0
            gx, gy = cam.to_floor(box[:, 0], np.maximum(box[:, 1], cam.horizon + 2.0))
            G = np.stack([gx, gy], 1)                                           # its four corners on the floor, cm
            s1 = 0.5 * (np.linalg.norm(G[0] - G[1]) + np.linalg.norm(G[2] - G[3]))
            s2 = 0.5 * (np.linalg.norm(G[1] - G[2]) + np.linalg.norm(G[3] - G[0]))
            long_, short = max(s1, s2), min(s1, s2)
            cx_, cy_ = float(G[:, 0].mean()), float(G[:, 1].mean())
            cut = y + h >= H - 1                                                # the nearest dash may be cut by the bottom edge
            # REAL marks (his recordings): white board 1#: about 1.0 x 0.6 cm, 2.3 cm apart, 0.10-0.24 as dark as the board.
            # Pink board: 2-4 cm long, 0.3-0.8 wide, 0.13-0.27. Floor joints and shadows are faint (0.4 and more).
            ink = float(roi[y:y + h, x:x + w][sub > 0].mean()) / max(float(closed[y:y + h, x:x + w][sub > 0].mean()), 1.0)
            ok = ((0.55 if not cut else 0.4) <= long_ <= 4.8 and 0.28 <= short <= 1.9 and long_ <= 11.0 * short
                  and fill >= 0.5 and cx_ <= 30.0 and ink <= c["ink"])
            if not ok:
                other += 1                                                      # a long line, a joint, a shadow, a wheel
                continue
            marks.append((cx_, cy_, float(long_), i))
        best = self._row(marks)
        self.n_marks, self.n_other = len(marks), other
        self.dash_px[:] = 0
        if len(best) >= c["min_dashes"]:
            self.chain = [(m[0], m[1]) for m in best]
            for m in best:
                self.dash_px[self.top:][lab == m[3]] = 255
        else:
            self.chain = []
        return None                                                             # (the old pilot returned a floor map here)

    @staticmethod
    def _row(marks):
        """The best row of marks: each next mark 1.5-8.5 cm from the last, no sharp kink, even steps, similar sizes.
        Among rows of 3 or more, the one that starts nearest to the car wins (then the longer one)."""
        if len(marks) < 3:
            return []
        P = np.array([(m[0], m[1]) for m in marks])
        D = np.linalg.norm(P[:, None] - P[None], axis=2)
        nb = [[j for j in np.argsort(D[i]) if j != i and 1.5 <= D[i, j] <= 8.5][:4] for i in range(len(marks))]
        best, best_key = [], None

        def grow(path):
            nonlocal best, best_key
            i = path[-1]
            grown = False
            for j in nb[i]:
                if j in path:
                    continue
                if len(path) >= 2:
                    a, b_ = P[path[-1]] - P[path[-2]], P[j] - P[path[-1]]
                    cosang = float(a @ b_) / (np.linalg.norm(a) * np.linalg.norm(b_) + 1e-9)
                    if cosang < np.cos(np.radians(50)):
                        continue
                    g1, g2 = np.linalg.norm(a), np.linalg.norm(b_)
                    if max(g1, g2) > 2.2 * min(g1, g2):                         # the steps of a dashed line are even
                        continue
                if not (0.4 <= marks[j][2] / marks[path[0]][2] <= 2.5):         # and its dashes have one size
                    continue
                grown = True
                if len(path) < 9:
                    grow(path + [j])
            if not grown and len(path) >= 3:
                key = (-round(float(np.hypot(*P[path[0]])) / 3.0), len(path))   # nearest start first, then longer
                if best_key is None or key > best_key:
                    best, best_key = [marks[k] for k in path], key

        order = np.argsort(np.hypot(P[:, 0], P[:, 1]))
        for s in order[:6]:                                                     # rows start at one of the nearest marks
            if np.hypot(*P[s]) <= 22.0:
                grow([int(s)])
        return best


def dash_speed(prev, chain, t):
    """Speed in cm/s from the dashes themselves: how much closer did each one come since the last picture.
    prev = (time, dash row of the last picture) or None. Returns None when it cannot be measured in this picture."""
    if not chain or prev is None or not prev[1] or not (0.0 < t - prev[0] < 0.25):
        return None
    A, B = np.array(prev[1]), np.array(chain)
    d = []
    for a in A:
        j = int(np.argmin(np.hypot(B[:, 0] - a[0], B[:, 1] - a[1])))
        if np.hypot(B[j, 0] - a[0], B[j, 1] - a[1]) < 2.5:
            d.append(np.hypot(a[0], a[1]) - np.hypot(B[j, 0], B[j, 1]))
    if len(d) < 2:
        return None
    return float(np.median(d) / (t - prev[0]))


class Pilot:
    """step(picture 640x360 BGR, time s) -> (wheel 0..100 with 0 = full left, throttle byte, info)."""

    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.cfg["cruise_cm_s"] = 0.0                            # (kept so the app's old telemetry column does not break)
        self.cam = Cam()
        self.eyes = Eyes(self.cam, self.cfg)
        self.map = None
        self.power = None
        self.reset()

    def reset(self):
        self.t_seen = -1e9
        self.t_go = None           # when it last started to move
        self.t_stop = -1e9         # when it last stopped
        self.moving = False
        self.n_seen = 0            # pictures in a row with the dashed row
        self.s = 0.0               # steering, +1 = full left
        self.prev = None           # (time, dash row) of the last picture, to measure the speed
        self.v = None              # measured speed cm/s (None = not measurable in this picture)
        self.v_show = 0.0
        self.stand_t = 0.0         # how long the dashes have not moved while it should drive
        self.t_nudge = -1e9
        self.moved = False
        if not hasattr(self, "nudge"):
            self.nudge = 0         # extra throttle bytes this car needs to start (kept for the whole session)
        self.info = {}

    def step(self, small, t):
        c = self.cfg
        self.eyes.look(small)
        chain = self.eyes.chain
        target = None
        self.n_seen = self.n_seen + 1 if chain else 0
        if chain:
            if self.moving or self.n_seen >= c["start_frames"]:
                self.t_seen = t
            P = np.array(chain)
            d = np.hypot(P[:, 0], P[:, 1])
            L = c["look_cm"]
            if d[0] >= L:
                target = P[0]
            elif d[-1] <= L:
                target = P[-1]
            else:
                k = int(np.searchsorted(d, L))
                w = (L - d[k - 1]) / max(d[k] - d[k - 1], 1e-6)
                target = P[k - 1] + w * (P[k] - P[k - 1])
            X, Y = target[0] + c["cam_ahead_cm"], target[1]
            kappa = 2.0 * Y / (X * X + Y * Y)                     # pure pursuit: the circle through the target
            s = float(np.clip(kappa * c["r_lock_cm"], -1.0, 1.0))
            if abs(s) > 0.04:
                s = float(np.sign(s) * (c["dead"] + (1.0 - c["dead"]) * abs(s)))
            else:
                s = 0.0
            self.s = c["smooth"] * self.s + (1.0 - c["smooth"]) * s
        # ---- the speed, measured from the dashes themselves: how much closer did each one come since the last picture ----
        self.v = None
        if chain and self.prev is not None and self.prev[1] and 0.0 < t - self.prev[0] < 0.25:
            A, B = np.array(self.prev[1]), np.array(chain)
            d = []
            for a in A:
                j = int(np.argmin(np.hypot(B[:, 0] - a[0], B[:, 1] - a[1])))
                if np.hypot(B[j, 0] - a[0], B[j, 1] - a[1]) < 2.5:
                    d.append(np.hypot(a[0], a[1]) - np.hypot(B[j, 0], B[j, 1]))
            if len(d) >= 2:
                self.v = float(np.median(d) / (t - self.prev[0]))
                self.v_show += (max(self.v, 0.0) - self.v_show) * 0.4
        dt = min(max(t - self.prev[0], 0.0), 0.25) if self.prev is not None else 0.0
        self.prev = (t, list(chain))
        seen = (t - self.t_seen) <= c["lost_s"]
        if not seen:
            if self.moving:
                self.moving = False
                self.t_stop = t
            thr = 0x80
            self.s = 0.0
            self.stand_t = 0.0
            self.moved = False
            self.v_show = 0.0
            state = "LOST"
        else:
            if not self.moving:
                self.moving = True
                self.t_go = t
            # No push. If the dashes do not move for stand_s, the throttle goes up ONE byte at a time, a few bytes at most,
            # and only while the row is in view and the car has not moved yet. Once it moves, nothing is added any more.
            if self.v is not None:
                if self.v > 4.0:
                    self.moved = True
                    self.stand_t = 0.0
                elif self.v < 1.5:
                    self.stand_t += dt
            if (not self.moved and self.stand_t > c["stand_s"] and self.nudge < c["nudge_max"]
                    and t - self.t_nudge > c["nudge_s"]):
                self.nudge += 1
                self.t_nudge = t
            cruise = int(np.clip(c["cruise_byte"], 0x80, 0xA8))
            thr = int(min(cruise + self.nudge, 0xA8))
            state = "GO"
        wheel = float(np.clip(50.0 - 50.0 * self.s, 0.0, 100.0))
        plan = None
        if chain:
            plan = np.array(list(chain) + ([tuple(target)] if target is not None else []), float)
        self.info = dict(state=state, u=self.s, v=self.v_show, v_now=self.v, nudge=self.nudge, standing=self.stand_t, yaw=0.0, free=(chain[-1][0] if chain else 0.0),
                         n_solid=0, n_dash=self.eyes.n_marks, n_row=len(chain), specks=self.eyes.n_other,
                         r_left=0.0, r_right=0.0, plan=plan, target=target, no_power=False, rolling=state == "GO")
        return wheel, thr, self.info
