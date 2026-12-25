"""Race pilot 9 (21 Dec 2026). Same eyes as pilots 7 and 8 (it follows the dashed centre row and nothing else).

Every change in the driving comes from something MEASURED, on our car unless it says otherwise:
  - the whole loop answers about 0.80 s late with the app's old video reader (20 Dec runs: 0.72 to 0.84 s). Most of that was
    the video decoder (one picture of delay for every decoder thread; the app now asks for one thread). The driver aims at
    where the car WILL be when its command arrives, not where the picture shows it.
  - steering: proportional, almost nothing between 42 and 58 %, and lopsided: full right turns on about 8.5 cm, full left on
    about 20 cm. The driver uses that measured curve instead of assuming both sides are equal.
  - turned wheels scrub: at 0x96 it does 23 cm/s straight and 2 to 6 cm/s near full lock. More throttle in turns.
  - from rest it needs a push: 0xA4 for 0.5 s started it 6 times out of 6; 0x97 without a push never did.
  - when the dashed row left the picture in a corner, pilot 7 centred the wheels and the car went straight off the board.
    Pilot 9 keeps turning the same way for a moment.

NOT driven on the real car yet. Checked on his real recordings (what it sees and sends) and in the replica of his boards.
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
    # ---- every number says where it comes from: OURS = measured on our car from his recordings,
    # ---- OTHER TEAM = measured by a classmate team on the same car model, GUESS = not measured ----
    "cruise_byte": 0x96,      # OURS (23:15 run, 20 Dec): 0x96 rolls at about 22.5 cm/s on a fresh battery. + / - change it
    "boost_max": 0,           # OTHER TEAM (Gashaw-ambaw): at full lock the front wheels scrub and 0x93-0x96 only crawls;
    "boost_from": 0.30,       #   0x9A at full lock gives a tight, fast circle. So: up to +4 bytes, growing with the steering
    "push_byte": 0xA4,        # OURS (23:15): from rest, 0xA4 for 0.5 s got it rolling; OURS (00:01): 0x91..0x97 without a push never did
    "push_s": 0.5,
    "push_cut_cm_s": 8.0,     # the push ends early once the dashes are seen moving this fast
    "stall_s": 0.9,           # the dashes not moving for this long while it should drive -> one more push
    "repush_s": 1.6,          # ... but not more often than this
    "start_frames": 2,        # the row must be seen in this many pictures in a row before the car starts
    "lost_s": 0.25,           # the dashed row not seen for this long -> it counts as lost
    "hold_s": 1.2,            # OURS (23:15): centring the wheels when the row was lost in the corner sent the car straight off.
    "hold_turn": 0.30,        #   Now: if it was turning more than this, it KEEPS turning that way (full lock) for hold_s at most
    "look_cm": 16.0,          # aim at the dashed row this far ahead of where the car will be ...
    "right_out_cm": 0.0,      # in a right bend aim this far to the OUTSIDE of the dashes (the right side turns very tight
                              #   and the car cuts across the inside of right hairpins)
    "look_tight": 1.0,       # in a tight bend the aim point comes nearer: look = look_tight x the bend's radius (never under
                              #   v10: 1.0, was 1.3. Driver 9 cut the tip of the right U-turn that follows the long left bend
    "look_min_cm": 8.0,       #   look_min_cm). Aiming 16 cm ahead in a 9 cm hairpin cuts 5 cm across its inside; at 10 cm it cuts 1.6
    "look_far_left_cm": 26.0, # ... and, for bends to the LEFT only, also check every point of the row up to this far: if one of
    "look_far_right_cm": 16.0,#   them needs a bigger share of what the steering can do, steer for that one. OURS: the left side
                              #   turns on about 20 cm, the right on 8.5, so a left bend has to be started much earlier
    "extend_cm": 14.0,        # the seen row is continued this far along its own bend (the car must know where the road goes
                              #   after the last dash it can see, or it straightens in the middle of a corner)
    "delay_s": 0.17,          # how late the car answers. OURS: 0.80 s with the old video reader. With one decoder thread the
                              #   picture part should fall from about 0.63 to 0.19 s (OTHER TEAM, maayancohen-coder) -> about 0.36
    "predict": True,          # move the seen row to where the car will be after delay_s (from the commands already sent)
    # OURS (338 rolling pictures of 20 Dec): curvature (1/cm, + = left) for a wheel command (0 = full left ... 100 = full right)
    "steer_map": [[0, 0.064], [30, 0.025], [42, 0.0045], [50, 0.0017], [58, -0.0144], [70, -0.040], [100, -0.105]],
    "cam_ahead_cm": 3.5,      # OTHER TEAM: camera ahead of the rear axle
    "smooth": 0.35,           # steering smoothing per picture (0 = none)
    "min_dashes": 3,          # how many marks in a row make "the dashed line"
    "far_cm": 40.0,           # marks farther than this are ignored
    "contrast": 0.55,         # a pixel belongs to a mark if it is darker than this share of the board around it
    "pale": True,             # second look for pale dashes, only when the first look finds no row
    "pale_contrast": 0.78,
    "pale_ink": 0.80,
    "ink": 0.36,              # and the whole mark must be this dark: real ink is 0.10-0.30, a floor joint 0.4+
    # ---- the camera does not sit the same way every run. The row read from the dashes was 177 to 208 in the runs of
    # ---- 20 Dec; the driver assumes 195. v9 only READS the row and logs it (columns horizon_read / horizon_used).
    # ---- Using it is switched off: in the replica, where the true row is known, the reading was up to 8 rows off after
    # ---- a put-back and the car did worse (fixed row: 3.4-4.0 laps and 2-7 exits a minute; with reading: 0.4-4.0 and 1-15).
    "horizon_row": 197.0,     # the camera row the driver starts with (REAL, NEW car 24 Dec: 194-202; old car 21 Dec: 205-212)
    "lane_row_auto": False,   # OFF: it needs the lane width, and that differs per board (map: pink 11.8, white 10.2 cm)
    "lane_cm": 11.8,          # middle of the left edge line to middle of the right one (board maps; his ruler: 12)
    "horizon_auto": False,    # True = use the row it reads (NOT ready, see above)
    "horizon_min": 184.0,     # GUESS: never use a row outside these two
    "horizon_max": 216.0,
    "horizon_need": 5,        # this many clear pictures, all within 6 rows of each other, make one reading
    "horizon_bias": 0.0,      # (only with horizon_auto) rows added when the row of dashes is put on the floor
    # ---- v10. REPLICA only (8 races of 30 s): driver 9 left the road 15 times, with these two changes 5 times.
    "hold_by_road": True,     # line lost: keep turning the way the ROAD was bending, not the way the wheel happened to be
                              #   (driver 9 used the wheel: after steering back to the dashes it could hold the wrong way)
    "hold_bend_rad": 0.30,
    # ---- v11 (21 Dec evening): the car sets its own throttle. REAL (21 Dec, 20:46 run): at 0x96 the car crawled 1-8 cm/s
    # ---- (on 20 Dec the same byte gave 23 cm/s). Rule: no keys during a race. So: measure the speed from the dashes and
    # ---- raise the cruise byte until the car really rolls; lower it if it is too fast.
    "speed_target_cm_s": 18.0,  # like the team in his 21:23 video: slow, steady, no exits (about 15 cm/s)
    "speed_band_cm_s": 3.0,   # inside target +- band: leave the byte alone
    "speed_step_s": 0.35,     # at most one byte step this often
    "cruise_min": 0x96,       # never below the old cruise byte (in the replica, lower bytes stalled in bends)
    "cruise_max": 0xA4,
}


class Eyes:
    """Finds the dashed centre line in one 640x360 picture."""

    def __init__(self, cam, cfg):
        self.cam, self.cfg = cam, cfg
        self.dash_px = np.zeros((cam.h, cam.w), np.uint8)       # for the HUD: the marks of the row it follows
        self.chain = []                                         # [(x cm ahead, y cm left)] nearest first
        self.n_marks = 0                                        # dash-like marks in the picture
        self.n_other = 0                                        # dark things that are not dashes
        self._last_row, self._since_row = None, 0
        self.row_px = []                                        # the same row in the picture: [(u, v)] nearest first
        self.out_bias = 0.0                                     # rows added to the horizon when the row is put on the floor
        self.top = int(cam.horizon + cam.height_cm * cam.f / cfg["far_cm"])
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57))    # wider than the nearest dash (about 40 px)

    @property
    def out_horizon(self):
        return self.cam.horizon + self.out_bias

    def set_horizon(self, row):
        self.cam.horizon = float(row)
        self.top = int(self.cam.horizon + self.cam.height_cm * self.cam.f / self.cfg["far_cm"])

    def look(self, bgr):
        cam, c = self.cam, self.cfg
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        best, marks, other, lab = self._find(gray, c["contrast"], c["ink"])
        self.pale = False
        if len(best) < c["min_dashes"] and c["pale"] and bgr.ndim == 3:          # REAL (24 Dec, pink, new car): lamps shine on the
            got = self._find(bgr[:, :, 2], c["pale_contrast"], c["pale_ink"])    #   dashes and they look grey. In RED the board stays bright
            if len(got[0]) >= c["min_dashes"] and self._real_pale(got[0]) and self._fits_last(got[0]):
                best, marks, other, lab = got
                self.pale = True
        if len(best) >= c["min_dashes"]:
            self._last_row, self._since_row = best, 0
        else:
            self._since_row += 1
        self.n_marks, self.n_other = len(marks), other
        self.dash_px[:] = 0
        if len(best) >= c["min_dashes"]:
            self.chain = [(m[0], m[1]) for m in best]
            self.row_px = [(m[4], m[5]) for m in best]
            if self.out_bias:                                                   # the same marks, measured with the shifted row
                hz = self.out_horizon
                ch = []
                for m in best:
                    dv = np.maximum(m[6][:, 1], hz + 2.0) - hz
                    gx = cam.height_cm * cam.f / dv
                    gy = -(m[6][:, 0] - cam.cx) * gx / cam.f
                    ch.append((float(gx.mean()), float(gy.mean())))
                self.chain = ch
            for m in best:
                self.dash_px[self.top:][lab == m[3]] = 255
        else:
            self.chain = []
            self.row_px = []
        return None                                                             # (the old pilot returned a floor map here)

    def _fits_last(self, row):
        """Just after a row was lost (a corner!) a pale row must lie on the old one, or it belongs to another lane.
        SIMULATION: without this check white 1# counter-clockwise got worse (36 fails against 21)."""
        if self._last_row is None or self._since_row > 80:                     # about 3 s of pictures: standing lost
            return True
        A = np.array([(m[0], m[1]) for m in self._last_row]); B = np.array([(m[0], m[1]) for m in row])
        ya = np.interp(B[:, 0], A[:, 0], A[:, 1]) if np.all(np.diff(A[:, 0]) > 0) else None
        return ya is not None and float(np.abs(B[:2, 1] - ya[:2]).max()) <= 2.0

    @staticmethod
    def _real_pale(row):
        """Pale rows can also be specks on the floor or things in a hand. Believe one only when it starts close in front of the
        car with a clear, dash-long mark, and at least two of its marks are clearly darker than the board."""
        a = row[0]
        return (np.hypot(a[0], a[1]) <= 14.0 and abs(a[1]) <= 7.0 and a[2] >= 0.9 and a[7] <= 0.66
                and sum(m[7] <= 0.70 for m in row) >= 2 and np.median([m[2] for m in row]) >= 0.8)

    def _find(self, gray, contrast, ink_max):
        """All dash-like marks in one grey picture and the best row of them."""
        cam = self.cam
        roi = gray[self.top:]
        closed = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, self.kernel)            # the board with the marks painted out
        dark = ((roi.astype(np.float32) < contrast * closed.astype(np.float32)) & (closed > 70)).astype(np.uint8)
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
                  and fill >= 0.5 and cx_ <= 30.0 and ink <= ink_max)
            if not ok:
                other += 1                                                      # a long line, a joint, a shadow, a wheel
                continue
            marks.append((cx_, cy_, float(long_), i, float(box[:, 0].mean()), float(box[:, 1].mean()), box, ink))
        return self._row(marks), marks, other, lab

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


HORIZON_ROWS = np.arange(172.0, 236.0, 1.0)


def horizon_from_dashes(row_px, cam):
    """Which horizon row makes the dashes of this row evenly spaced on the floor? Needs no size of anything, works in bends.
    Returns the row, or None when this picture does not say it clearly (few dashes, all at one distance, or many rows fit).
    REAL (20 Dec pictures): 23:15 pink 194 (rows 191-197 fit equally well), 00:01 white 204 (196-210)."""
    if len(row_px) < 5:
        return None
    P = np.asarray(row_px, float)
    if np.ptp(P[:, 1]) < 60.0:
        return None
    dv = P[None, :, 1] - HORIZON_ROWS[:, None]                               # rows below each candidate horizon
    ok = dv.min(axis=1) >= 6.0
    X = cam.height_cm * cam.f / np.maximum(dv, 1e-3)
    Y = -(P[None, :, 0] - cam.cx) * X / cam.f
    d = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))                     # the steps between the dashes, cm
    cost = np.where(ok, d.std(axis=1) / np.maximum(d.mean(axis=1), 1e-6), np.inf)
    k = int(np.argmin(cost))
    if not np.isfinite(cost[k]) or k == 0 or k == len(cost) - 1 or not np.isfinite(cost[k + 1]) or cost[k] > 0.13:
        return None
    good = HORIZON_ROWS[cost <= cost[k] + 0.02]
    if good.max() - good.min() > 16.0:                                      # many rows fit: this picture does not say
        return None
    return float(HORIZON_ROWS[k])


def lane_row(row_px, small, h_cm, lane_cm):
    """The camera row (horizon) from the LANE WIDTH: at picture row v the lane is lane_cm * (v - horizon) / h_cm pixels wide,
    whatever the lens is. Only on a straight piece with both edge lines in view; None otherwise.
    REAL films: 20 Dec 23:15 pink 197; 21 Dec white 20:46 211, 21:47 212, 22:53 205 (the camera moves between runs)."""
    q = np.array(row_px, float)
    if len(q) < 4:
        return None
    a = np.polyfit(q[:, 1], q[:, 0], 1)
    if np.abs(np.polyval(a, q[:, 1]) - q[:, 0]).max() > 6 or abs(a[0]) > 1.2:
        return None
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    V, D = [], []
    ker = np.ones((1, 81), np.uint8)
    for v in range(232, 320, 4):
        row = g[v:v + 1]
        bg = cv2.morphologyEx(row, cv2.MORPH_CLOSE, ker)[0].astype(float)
        dk = (row[0].astype(float) < 0.6 * bg) & (bg > 70)
        u0 = float(np.polyval(a, v))
        if not 60 < u0 < 580:
            continue
        L = np.flatnonzero(dk[:int(u0 - 40)]) if u0 > 41 else np.zeros(0, int)
        R = np.flatnonzero(dk[int(u0 + 40):]) + int(u0 + 40)
        if len(L) == 0 or len(R) == 0:
            continue
        l0 = l1 = int(L[-1])
        while l0 > 0 and dk[l0 - 1]:
            l0 -= 1
        r0 = r1 = int(R[0])
        while r1 < len(dk) - 1 and dk[r1 + 1]:
            r1 += 1
        l, r = 0.5 * (l0 + l1), 0.5 * (r0 + r1)
        if l < 3 or r > len(dk) - 4 or not 0.6 < (u0 - l) / max(r - u0, 1.0) < 1.65:
            continue
        V.append(v)
        D.append(r - l)
    if len(V) < 6:
        return None
    hz = np.array(V) - np.array(D) * h_cm / lane_cm
    if np.percentile(hz, 80) - np.percentile(hz, 20) >= 8:
        return None
    return float(np.median(hz))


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
    """step(picture 640x360 BGR, time s) -> (wheel 0..100 with 0 = full left, throttle byte, info).

    Driver 10 = driver 9 with two changes (look_tight, hold_by_road). Same eyes as before (the dashed centre row). What changed, each from a measured fact:
      START   a short push from rest, then the cruise byte            (the car does not start on the cruise byte)
      TURNS   more throttle the more the wheels are turned            (turned wheels scrub and stall the car)
      AIM     further ahead                                           (the car answers late; aiming near makes it swing)
      LOST    in a turn it keeps turning for a moment, never straight (straight on = off the board)
    States: STAND (no row yet, or stopped), GO (row in view), HOLD (row lost while rolling: keeps its turn), LOST."""

    def __init__(self, cfg=None):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.cfg["cruise_cm_s"] = 0.0                            # (kept so the app's old telemetry column does not break)
        self.cfg.setdefault("nudge_max", 0)
        self.cam = Cam()
        self.hz_read = None                                      # the horizon row as read from the dashes (None = not read yet)
        self.cam.horizon = float(self.cfg["horizon_row"])
        self.eyes = Eyes(self.cam, self.cfg)
        self.eyes.out_bias = float(self.cfg["horizon_bias"]) if self.cfg["horizon_auto"] else 0.0
        self.map = None
        self.power = None
        self.row_votes = []                                      # camera rows read from the lane width (kept over put-backs)
        self.n_pic = 0
        self.cruise_now = int(self.cfg["cruise_byte"])          # the throttle the car found it needs (kept over put-backs)
        self.t_adapt = -1e9
        self.reset()

    def reset(self):
        self.t_seen = -1e9         # last time the row counted as seen
        self.n_seen = 0            # pictures in a row with the dashed row
        self.s = 0.0               # steering, +1 = full left
        self.prev = None           # (time, dash row) of the last picture, to measure the speed
        self.v = None              # measured speed cm/s (None = not measurable in this picture)
        self.v_show = 0.0
        self.driving = False       # throttle is on (GO or HOLD)
        self.rolling = False       # the dashes were seen moving since the throttle went on
        self.t_go = -1e9           # when the throttle last went on from a stop
        self.t_push = -1e9         # when the last push began
        self.pushing = False
        self.stand_t = 0.0         # how long the dashes have not moved while it should drive
        self.t_hold = None         # when the row was lost while rolling
        self.pushes = 0
        self.turn_mem = 0.0        # the strongest steering of the last half second or so (signed)
        self.sent = []             # (time, wheel command) of the last second, to know what is still on its way to the car
        self.bend_mem = 0.0        # which way the road ahead was bending when it was last seen (+ = left), fades in half a second
        self.hz_votes = []         # horizon rows from the first clear pictures after this reset
        self.hz_done = False       # the row is read once per start (G, or after the car was moved) and then kept for the run
        self.info = {}

    def _kappa_of(self, wheel):
        m = self.cfg["steer_map"]
        return float(np.interp(wheel, [q[0] for q in m], [q[1] for q in m]))

    def _wheel_for(self, kappa):
        m = sorted(self.cfg["steer_map"], key=lambda q: q[1])
        return float(np.interp(kappa, [q[1] for q in m], [q[0] for q in m]))

    def _extend(self, chain):
        """The seen row, continued past its last dash along the bend of its last three dashes."""
        c = self.cfg
        P = [tuple(q) for q in chain]
        if len(P) < 3 or c["extend_cm"] <= 0:
            return P
        (x1, y1), (x2, y2), (x3, y3) = P[-3], P[-2], P[-1]
        a = np.hypot(x2 - x1, y2 - y1); b = np.hypot(x3 - x2, y3 - y2); cc = np.hypot(x3 - x1, y3 - y1)
        cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)        # + = the row bends to the left
        kap = 0.0 if a * b * cc < 1e-6 else float(np.clip(2.0 * cross / (a * b * cc), -1.0 / 7.0, 1.0 / 7.0))
        th = np.arctan2(y3 - y2, x3 - x2) + 0.5 * kap * b            # direction of the row at its last dash
        x, y, ds = x3, y3, 2.0
        for _ in range(int(c["extend_cm"] / ds)):
            x += ds * np.cos(th + 0.5 * kap * ds); y += ds * np.sin(th + 0.5 * kap * ds); th += kap * ds
            P.append((x, y))
        return P

    def _ahead(self, chain, t):
        """The seen row, moved to where the car will be when the command sent NOW arrives: the car keeps driving for delay_s
        with the commands that are already on their way. Returns the row in that future car frame."""
        c = self.cfg
        P = np.array(chain, float)
        D = float(c["delay_s"])
        v = float(self.v_show) if self.rolling else 0.0
        if not c["predict"] or D <= 0.0 or v < 3.0:
            return P
        x = y = th = 0.0
        hist = [h for h in self.sent if h[0] >= t - D] or [(t - D, 50.0)]
        if self.sent and self.sent[0][0] < t - D:
            before = [h for h in self.sent if h[0] < t - D]
            hist = [(t - D, before[-1][1])] + hist
        for i, (ti, wi) in enumerate(hist):
            t_end = hist[i + 1][0] if i + 1 < len(hist) else t
            dt_ = max(0.0, t_end - max(ti, t - D))
            k = self._kappa_of(wi)
            ds = v * dt_
            x += ds * np.cos(th + 0.5 * k * ds); y += ds * np.sin(th + 0.5 * k * ds); th += k * ds
        ca, sa = np.cos(th), np.sin(th)                           # world (now) -> future car frame; x/y are of the rear axle
        Xr = P[:, 0] + c["cam_ahead_cm"] - x
        Yr = P[:, 1] - y
        Xf = ca * Xr + sa * Yr - c["cam_ahead_cm"]
        Yf = -sa * Xr + ca * Yr
        Q = np.stack([Xf, Yf], 1)
        Q = Q[Q[:, 0] > -c["cam_ahead_cm"] + 0.5]                 # what is already behind the car does not count
        return Q if len(Q) else P[-1:]

    def _steer_for(self, chain, t):
        c = self.cfg
        P = self._ahead(self._extend(chain), t)
        if len(P) >= 2:                                           # the row as a fine line, a point every cm
            seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
            s_along = np.concatenate([[0.0], np.cumsum(seg)])
            q = np.arange(0.0, s_along[-1] + 1e-6, 1.0)
            P = np.stack([np.interp(q, s_along, P[:, 0]), np.interp(q, s_along, P[:, 1])], 1)
        X = P[:, 0] + c["cam_ahead_cm"]
        Y = P[:, 1]
        d = np.hypot(X, Y)
        L = c["look_cm"]
        if d[0] >= L:
            k0 = 0
        elif d[-1] <= L:
            k0 = len(d) - 1
        else:
            k0 = int(np.searchsorted(d, L))
        kap = 2.0 * Y / np.maximum(X * X + Y * Y, 1e-6)           # pure pursuit: the circle through each point
        if abs(kap[k0]) > 1e-3:                                   # a tight bend: aim nearer, so the car does not cut across its inside
            L2 = float(np.clip(c["look_tight"] / abs(kap[k0]), c["look_min_cm"], L))
            if L2 < L - 0.5:
                L = L2
                k0 = 0 if d[0] >= L else (len(d) - 1 if d[-1] <= L else int(np.searchsorted(d, L)))
        lock_l = max(self._kappa_of(0.0), 1e-4)
        lock_r = max(-self._kappa_of(100.0), 1e-4)
        share = np.where(kap >= 0, kap / lock_l, kap / lock_r)    # how much of the steering of that side each point needs
        best = k0
        far = (d > L) & (X > 0) & (((kap > 0) & (d <= c["look_far_left_cm"])) | ((kap < 0) & (d <= c["look_far_right_cm"])))
        if far.any():
            j = int(np.argmax(np.where(far, np.abs(share), -1.0)))
            if abs(share[j]) > abs(share[k0]):
                best = j
        target = P[best]
        k_t = float(kap[best])
        if k_t < 0 and c["right_out_cm"] > 0:
            out = c["right_out_cm"] * min(1.0, abs(float(share[best])) / 0.6)
            Xo, Yo = X[best], Y[best] + out                       # left of the row = outside of a right bend
            k_t = 2.0 * Yo / max(Xo * Xo + Yo * Yo, 1e-6)
            target = np.array([target[0], target[1] + out])
        wheel = self._wheel_for(k_t)                 # ... turned into a wheel command with the MEASURED curve
        return (50.0 - wheel) / 50.0, target

    def step(self, small, t):
        c = self.cfg
        self.eyes.look(small)
        self.n_pic += 1
        if c["lane_row_auto"] and (len(self.row_votes) < 8 or self.n_pic % 4 == 0):
            hz = lane_row(self.eyes.row_px, small, self.cam.height_cm, c["lane_cm"])
            if hz is not None and 186.0 <= hz <= 222.0:
                self.row_votes = (self.row_votes + [hz])[-25:]
                if len(self.row_votes) >= 4:
                    new = float(np.median(self.row_votes))
                    if abs(new - self.cam.horizon) >= 2.0:
                        self.eyes.set_horizon(new)
                        self.prev = None                           # the old dash places were measured with the old row
                        self.eyes.look(small)
        chain = self.eyes.chain
        if chain:                                                  # the horizon row as the dashes show it: logged, and used
            hz = horizon_from_dashes(self.eyes.row_px, self.cam)   # only if horizon_auto is on (it is off: see DEFAULTS)
            if hz is not None:
                self.hz_votes = (self.hz_votes + [hz])[-int(c["horizon_need"]):]
                if len(self.hz_votes) >= c["horizon_need"] and max(self.hz_votes) - min(self.hz_votes) <= 6.0:
                    self.hz_read = float(np.median(self.hz_votes))
                    if c["horizon_auto"] and not self.hz_done:     # once per start, then kept for the run
                        new = float(np.clip(self.hz_read, c["horizon_min"], c["horizon_max"]))
                        if abs(new - self.cam.horizon) >= 2.0:
                            self.eyes.set_horizon(new)
                            self.prev = None
                        self.hz_done = True
        target = None
        self.n_seen = self.n_seen + 1 if chain else 0
        row_ok = bool(chain) and (self.driving or self.n_seen >= c["start_frames"])
        if row_ok:
            self.t_seen = t
            s, target = self._steer_for(chain, t)
            self.s = c["smooth"] * self.s + (1.0 - c["smooth"]) * s
            self.turn_mem *= 0.90                                  # fades in about half a second of pictures
            if abs(self.s) > abs(self.turn_mem):
                self.turn_mem = self.s
            E = np.array(self._extend(chain), float)               # which way does the road itself go, from the car's nose?
            far = E[-1]
            self.bend_mem *= 0.90
            if far[0] > E[0][0] + 3.0:                             # (only a row that leads away from the car says where the road goes)
                bend = float(np.arctan2(far[1], max(far[0] + c["cam_ahead_cm"], 1e-3)))    # direction to the far end of the seen road
                if abs(bend) > abs(self.bend_mem):
                    self.bend_mem = bend
        # ---- the speed, measured from the dashes themselves ----
        self.v = dash_speed(self.prev, list(chain), t)
        if self.v is not None:
            self.v_show += (max(self.v, 0.0) - self.v_show) * 0.4
        dt = min(max(t - self.prev[0], 0.0), 0.25) if self.prev is not None else 0.0
        self.prev = (t, list(chain))
        seen = (t - self.t_seen) <= c["lost_s"]

        # ---- which state ----
        if seen:
            state = "GO"
            self.t_hold = None
        elif self.driving and self.rolling and (self.t_hold is None or t - self.t_hold <= c["hold_s"]):
            state = "HOLD"                                         # row lost while rolling: keep the turn for a moment
            if self.t_hold is None:
                self.t_hold = t
                if c["hold_by_road"]:
                    if abs(self.bend_mem) >= c["hold_bend_rad"]:
                        self.s = float(np.sign(self.bend_mem))     # the road went that way: full lock that way
                elif abs(self.turn_mem) >= c["hold_turn"]:
                    self.s = float(np.sign(self.turn_mem))         # it was turning: full lock the same way
        else:
            state = "LOST" if self.driving or self.t_hold is not None else "STAND"

        # ---- throttle ----
        if state == "GO" and abs(self.s) < 0.3 and (self.rolling or t - self.t_go > 1.0) and not self.pushing and self.v is not None and t - self.t_adapt >= c["speed_step_s"]:
            if self.v_show < c["speed_target_cm_s"] - c["speed_band_cm_s"]:
                self.cruise_now += 1; self.t_adapt = t
            elif self.v_show > c["speed_target_cm_s"] + 2 * c["speed_band_cm_s"]:
                self.cruise_now -= 3; self.t_adapt = t                  # much too fast: come down quickly
            elif self.v_show > c["speed_target_cm_s"] + c["speed_band_cm_s"]:
                self.cruise_now -= 1; self.t_adapt = t
            self.cruise_now = int(np.clip(self.cruise_now, c["cruise_min"], c["cruise_max"]))
        cruise = int(np.clip(self.cruise_now, 0x80, 0xA8))
        if state in ("GO", "HOLD"):
            if not self.driving:                                   # throttle goes on from a stop: push
                self.driving, self.rolling = True, False
                self.t_go = self.t_push = t
                self.pushing = True
                self.pushes += 1
                self.stand_t = 0.0
            if self.v is not None:
                if self.v > 4.0:
                    self.rolling = True
                    self.stand_t = 0.0
                elif self.v < 1.5:
                    self.stand_t += dt
            if self.pushing and (t - self.t_push >= c["push_s"]
                                 or (self.v is not None and self.v >= c["push_cut_cm_s"] and t - self.t_push >= 0.12)):
                self.pushing = False
            if (not self.pushing and state == "GO" and self.stand_t >= c["stall_s"] and t - self.t_push >= c["repush_s"]):
                self.pushing, self.t_push, self.stand_t = True, t, 0.0   # it stands although it should drive: push again
                self.pushes += 1
            turn = abs(self.s)
            boost = int(round(c["boost_max"] * float(np.clip((turn - c["boost_from"]) / max(1.0 - c["boost_from"], 1e-6), 0.0, 1.0))))
            thr = max(int(c["push_byte"]), cruise + boost) if self.pushing else cruise + boost
            thr = int(min(thr, 0xAC))
        else:
            thr = 0x80
            if self.driving:
                self.driving = self.rolling = self.pushing = False
            if state == "STAND":
                self.t_hold = None
            self.s = 0.0
            self.stand_t = 0.0
            self.v_show = 0.0 if not chain else self.v_show
        wheel = float(np.clip(50.0 - 50.0 * self.s, 0.0, 100.0))
        self.sent.append((t, wheel))
        while self.sent and self.sent[0][0] < t - 1.5:
            self.sent.pop(0)
        plan = None
        if chain:
            plan = np.array(list(chain) + ([tuple(target)] if target is not None else []), float)
        shown = {"GO": "GO", "HOLD": "HOLD", "LOST": "LOST", "STAND": "LOST"}[state]
        self.info = dict(state=shown, mode=state, u=self.s, v=self.v_show, v_now=self.v, nudge=0, pushes=self.pushes, pushing=self.pushing,
                         standing=self.stand_t, yaw=0.0, free=(chain[-1][0] if chain else 0.0),
                         n_solid=0, n_dash=self.eyes.n_marks, n_row=len(chain), specks=self.eyes.n_other,
                         r_left=0.0, r_right=0.0, plan=plan, target=target, no_power=False, rolling=self.rolling, cruise=self.cruise_now,
                         horizon=self.eyes.out_horizon, horizon_read=self.hz_read)
        return wheel, thr, self.info
