"""Simulated races for the new driver: drawn camera pictures, the real eyes of the program, simulated time (a busy laptop changes nothing).
SIMULATION, not a result. The maps from above are only the simulated world here, the driver never gets them.

sim.py <program folder> <board> <runs> <processes> <json {name: settings for RaceDriver}, or a .json file> [seed]
board: long, pink, white1, made01..16 (race/maps) or the path of any other .npz like them
As hard as the real drives of 25 Dec 05:50 (what was measured and how: done.txt): the camera takes 30 pictures a second, every 6th is dropped, and the one after that arrives 37 ms late; pictures are smeared by the movement, soft far away,
the car nods, is stronger or weaker from drive to drive and from second to second, the wheels do not come back to exactly the same place.
{"kind": 1} = the old, too kind world of Race Car 3 (even the old speed table). Every part can be switched off alone: {"off_parts": "clock blur soft nod wander wheel"}.
NEW in hs6: {"real": 0 ... 1} = how much of the faults of the real films it has (0 = exactly hs5, 1 = like the films, the default; what was measured: REAL6 below).
"real_off": "turn paper roll ink blur mount dirt steer brake late walls" switches single ones off; {"backs": 0} = a car that only brakes with the throttle backwards.
Settings only for the simulation: reverse (the other way round), look_ms (25: time for one picture), film (save the first run in tests/sim),
seconds (60), plan_s (0.8: time for planning a line), look (other colours, pens, floors, light from view2.py: a number, a dict, or "each" = another one for every run).
"{run}" in the memory folder becomes the number of the run.
off = the car's middle is over a solid line, or it stands still for 3 s. A hand puts it back after 1 s, the driver is not told."""
import csv
import ctypes
import importlib.util
import json
import math
import os
import re
import site
import sys
import time
import traceback
import types
from multiprocessing import Pool
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"                        # one race = one core
import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RACE_DIR = HERE.parent                                           # there is the folder maps
REAL = HERE / "real_times.npz"                                   # from the three drives (make_times.py): when every picture was taken and when it arrived, how long the program looked at it
VIDEO = 0.022                                                    # so long even the quickest picture is on its way (not measured alone, it is inside the delay of the commands)
OUT = HERE / "tests" / "sim"
LENS = (290.0, 0.50, 322.0, 180.0, 0.0210, -0.0170, 3.75)        # the real camera: zoom, bend, middle column and row, tilt, roll, height in cm
AHEAD, MIDDLE, HALF = 3.0, 1.9, 3.25                            # from the rear axle to the camera, to the middle of the car, half the width of the car (cm)
EDGE, K, TOP = 40, 10.0, 196                                    # floor around the board (cm), board pixels per cm, first picture row with floor
SCALE = {"long": 1.035, "pink": 1.03, "white1": 1.03, "teacher": 1.035}      # the photos from above are not exact: the size that the car's camera and its steering table say (25 Dec, 08:20; white1 anew at 13:10, with the measured tilt of the camera)
STEP = 0.005                                                    # seconds of one simulation step


def load(name, file):
    s = importlib.util.spec_from_file_location(name, str(file))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def full_speed():
    """Windows slows a program without a window down to save power. Not this one."""
    class Power(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        p = Power(1, 1, 0)
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(p), ctypes.sizeof(p))
    except Exception:
        pass


# ---- the simulated world
class Board:
    def __init__(self, name, reverse=False):
        self.file = Path(name) if name.endswith(".npz") else RACE_DIR / "maps" / (name + ".npz")
        z = np.load(self.file)
        f = SCALE.get(self.file.stem, 1.0)
        mid, left, right = (z[q].astype(float) * f for q in ("mid", "left", "right"))
        nxt = np.roll(mid, -1, 0)
        clockwise = bool(np.sum(mid[:, 0] * nxt[:, 1] - nxt[:, 0] * mid[:, 1]) < 0)
        if clockwise == bool(reverse):
            mid, left, right = mid[::-1], right[::-1], left[::-1]
        self.mid, self.left, self.right, self.dash, self.size, self.n = mid, left, right, z["dash"].astype(float) * np.array([f, f, 1.0, f] + [1.0] * (z["dash"].shape[1] - 4)), z["size"] * f, len(mid)
        if not self.file.stem.startswith("made"):
            self.dash[:, 3] = np.minimum(self.dash[:, 3], 4.3)                      # some of the longer ones are two dashes taken for one
        self.step = float(np.hypot(*(np.roll(mid, -1, 0) - mid).T).mean())
        self.lap = self.n * self.step
        t = np.roll(mid, -4, 0) - np.roll(mid, 4, 0)
        self.th = np.arctan2(t[:, 1], t[:, 0])
        self.normal = np.stack([-np.sin(self.th), np.cos(self.th)], 1)              # to the left
        self._out = shifted                                     # view2.py asks for it by this name
        self.hl = np.array([np.hypot(*(left - c).T).min() for c in mid])            # from the middle to the solid lines
        self.hr = np.array([np.hypot(*(right - c).T).min() for c in mid])


def shifted(P, d):
    """A closed line moved d cm to its left."""
    t = np.roll(P, -2, 0) - np.roll(P, 2, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return P + d * np.stack([-t[:, 1], t[:, 0]], 1)


def floor(u, v, lens):
    """Picture column, row -> cm ahead of the camera, cm to its left"""
    f, w, cx, cy, p, roll, h = lens
    du, dv = u - cx, v - cy
    c, s = math.cos(roll), math.sin(roll)
    du, dv = c * du + s * dv, -s * du + c * dv
    r = np.maximum(np.hypot(du, dv), 1e-6)
    a = np.arctan(w * r / f) / w
    rt, dn, z = np.sin(a) * du / r, np.sin(a) * dv / r, np.cos(a)
    down = dn * math.cos(p) - z * math.sin(p)
    k = np.where(down > 0.03, h / np.maximum(down, 0.03), np.nan)
    return (z * math.cos(p) + dn * math.sin(p)) * k, -rt * k


def read_picture(file):
    """cv2.imread does not find folders with Hebrew letters"""
    return cv2.imdecode(np.fromfile(str(file), np.uint8), cv2.IMREAD_COLOR)


_painted = {}


def paint(board, line=0.45):
    """The board from above, 10 pixels a cm. The long one is the real board (made from the phone film), the others are drawn from their map."""
    if board.file not in _painted:
        W, H = (int((q + 2 * EDGE) * K) for q in board.size)
        photo = board.file.with_name(board.file.stem + "_road.png")
        if photo.exists():
            a = cv2.resize(read_picture(photo), (int(board.size[0] * K), int(board.size[1] * K)), interpolation=cv2.INTER_AREA)
            B, e = np.full((H, W, 3), (128, 124, 122), np.uint8), int(EDGE * K)
            B[e:e + a.shape[0], e:e + a.shape[1]] = a[::-1]                         # row 0 of the photo is the top, y goes up
        else:
            px = lambda P: np.round((np.asarray(P, float) + EDGE) * K).astype(np.int32)
            B = np.full((H, W), 125, np.uint8)
            cv2.fillPoly(B, [px([[0, 0], [board.size[0], 0], board.size, [0, board.size[1]]])], 205)
            for P, d in ((board.left, 0.4), (board.right, -0.4)):
                cv2.polylines(B, [px(shifted(P, d)).reshape(-1, 1, 2)], True, 45, int(line * K), cv2.LINE_AA)
            for x, y, a, L in board.dash[:, :4]:
                d = 0.5 * (L - line) * np.array([math.cos(a), math.sin(a)])
                p, q = px([(x, y) - d, (x, y) + d]).tolist()
                cv2.line(B, p, q, 45, int(line * K), cv2.LINE_AA)
            B = cv2.cvtColor(cv2.GaussianBlur(B, (0, 0), 0.8), cv2.COLOR_GRAY2BGR)
        _painted[board.file] = B
    return _painted[board.file]


PENS = dict(white1=(0.30, 0.75, 0.78, 46, [(41.5, 63.5, "#1", 4.0)]), pink=(0.23, 0.50, 0.95, 58, []), long=(0.29, 0.50, 1.0, 32, []))      # measured in the real pictures: width of the solid lines and of the dashes (cm), their length against the map, how dark the ink is (board 205), what else is written on the board


# ---- what the real films of 25 Dec have and hs5 did not: measured with help/sim/stats.py, stats2.py, field.py, phys.py, back.py
REAL6 = dict(
    turn_left=(0.035, 0.020), turn_right=(0.012, 0.015),           # the walls show more turning than there was: share, middle and spread from drive to drive
    turn_place=0.0013, turn_waves=(4, 18), turn_slow=(0.0013, 6.0),  # things near the car: rad per cm driven, belonging to the place (comes back every lap; so many waves a lap); the same, but changing (rad/cm, lasts so many cm)
    turn_pic=(0.0025, 0.0050, 0.022), turn_bad=(0.002, 0.018, 0.09), # noise of one picture (rad: from, to from drive to drive; and share of the turning); quite wrong: share of the pictures (from, to), by how much (rad)
    paper=(dict(long=0.23, pink=0.27, white1=0.36, other=0.28), 26.0),   # the board is not flat: cm up and down (from the noise of the dashes in the films of each board), over so many cm. The car nods and rolls over it, and what lies higher looks nearer
    row=0.0,                                                         # s: every lower row of the picture is taken so much later (rolling shutter). 0: the films do not say it clearly (rows.py: other signs from the speed and from the turning)
    dash_ink=0.16,                                                   # a dash is not equally dark from end to end (share of the board's brightness)
    left=(1.00, 0.04), right=(1.00, 0.04), under=95.0,              # strength of the steering against the table at 20 cm/s; faster it turns less (at 45 cm/s 0.85 of it). delay.py, lockv.py
    dead=(0.120, 0.145), wheels=(0.01, 0.03))                        # delay from the command to the time of the picture, then the wheels follow (s)
# the camera of every real drive against LENS and AHEAD: tilt (rad), height (share), so far further ahead (cm), left of the line on which the car rolls (cm), looks to the left (rad). smooth.py; the last but one: reg.py
CAMERAS6 = dict(long=[(0.0130, -0.067, 0.35, 1.21, -0.026), (0.0114, -0.046, 0.42, 1.21, -0.027), (0.0006, 0.038, -0.21, 0.63, -0.021)],
                pink=[(0.0159, -0.140, 0.90, -0.20, -0.002), (-0.0025, -0.024, 0.97, 0.58, -0.006), (0.0062, -0.086, 0.67, 0.48, -0.034), (0.0036, -0.099, 0.90, 0.0, -0.007)],
                white1=[(0.0258, -0.112, 0.27, 0.0, -0.005), (0.0264, -0.107, 0.23, 0.11, -0.017), (0.0104, -0.121, 0.91, 0.13, 0.005)])
# board: brightness, ink of the solid lines, of the dashes (0 to 1 = like the board), softness of the picture (pixels), shutter (s)
LOOK6 = dict(long=(152, 0.24, 0.40, 0.85, (0.005, 0.009), 0.53), pink=(128, 0.30, 0.44, 1.30, (0.008, 0.014), 0.80), white1=(152, 0.35, 0.32, 1.0, (0.003, 0.006), 0.61))      # the last: the floor beside it against the board
PALE6 = dict(pink=((0, 10, 15, 21, 30, 60), (1.0, 1.0, 0.93, 0.89, 0.84, 0.84)))      # so much of the darkness of the ink is left at so many cm: only on pink it gets paler than the softness of the picture explains
LIGHT6 = ((0, 64, 192, 320, 448, 576, 639), (0.88, 0.91, 1.06, 1.11, 1.03, 0.85, 0.80))      # the picture is darker at the left and right edge (rim.py), the same in all films. No lamp spots: under 1 % of the board is 1.25 x as bright as the rest
STRIPS = dict(white1=[(44.4, 5.0, 1.5708, 12.0, 0.9)], long=[(54.0, 80.75, 0.0, 3.0, -0.35), (54.0, 80.75, 1.5708, 2.0, -0.5)])      # white1 has a line across the road (start): x, y, direction, length, width; long a stroke across a dash (- = in ink): there the program takes the dash for a solid line
DIRT = dict(long=0.6, pink=3.0, white1=1.7)                          # small dark things for every 1000 cm2 of the board; half as many beside it


def camera6(board, i):
    """One of the real drives lends its camera: seed 1 the first one of this board, seed 2 the second ..."""
    q = CAMERAS6.get(board.file.stem) or sum(CAMERAS6.values(), [])
    return q[i % len(q)]


def look6(board, rng):
    return LOOK6.get(board.file.stem) or (rng.uniform(125, 165), rng.uniform(0.24, 0.36), rng.uniform(0.32, 0.42), rng.uniform(0.85, 1.6), (0.005, 0.011), rng.uniform(0.53, 0.8))


def waves(board, rng, high, wide, cell=2.0):
    """Height of the paper (cm) every 2 cm, from -EDGE on"""
    w, h = (int((q + 2 * EDGE) / cell) + 2 for q in board.size)
    a = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), wide / cell / math.sqrt(2), borderType=cv2.BORDER_REFLECT)
    return a / a.std() * high


def paint_real(board, rng, r=0.0, rng6=None, look=None):
    """The board as the real pictures show it: every board has its own pens; a hand-drawn line is not equally wide and dark everywhere (far away it breaks up into pieces that look like dashes), specks of dirt"""
    line, wide, size, dark, words = PENS.get(board.file.stem) or (rng.uniform(0.23, 0.38), rng.uniform(0.45, 0.8), 1.0, rng.uniform(32, 60), [])
    paper, dark2 = 205, dark
    if r:                                                                           # less light, and ink that is not black
        paper = int(round(205 + r * (look[0] - 205)))
        dark, dark2 = (int(round(paper * (dark / 205 + r * (q - dark / 205)))) for q in look[1:3])
    W, H = (int((q + 2 * EDGE) * K) for q in board.size)
    F = 4                                                                           # thin lines need 1/4 pixels
    px = lambda P: np.round((np.asarray(P, float) + EDGE) * K * F).astype(np.int32)
    B = np.full((H, W), 125, np.uint8)
    cv2.fillPoly(B, [px([[0, 0], [board.size[0], 0], board.size, [0, board.size[1]]])], paper, shift=2)
    if r:
        B[B == 125] = int(round(125 + r * (look[5] * paper - 125)))                 # the floor beside it
    for P, d in ((board.left, 0.4), (board.right, -0.4)):
        Q, n = shifted(P, d), len(P)
        m = max(int(1.5 / board.step), 2)                                           # a new width and ink every 1.5 cm
        w, z = (np.convolve(np.r_[q[-1], q, q[0]], [0.25, 0.5, 0.25], "valid") for q in rng.normal(0, 1, (2, n // m + 1)))
        for i in range(0, n, m):
            j = i // m
            cv2.polylines(B, [px(Q[np.arange(i, i + m + 1) % n]).reshape(-1, 1, 2)], False, int(min(max(dark + 14 * z[j], 15), 110)), max(int(round(line * K * (1 + 0.25 * w[j]))), 2), cv2.LINE_AA, 2)
    for x, y, a, L in board.dash[:, :4]:
        d, s = 0.5 * size * L * np.array([math.cos(a), math.sin(a)]), 0.5 * wide * rng.uniform(0.85, 1.15) * np.array([-math.sin(a), math.cos(a)])      # a pen stroke with straight ends
        cv2.fillPoly(B, [px([(x, y) - d - s, (x, y) + d - s, (x, y) + d + s, (x, y) - d + s])], int(dark2 + rng.normal(0, 8)), cv2.LINE_AA, 2)
        if paper != 205 and rng6 is not None:                                       # 6 pieces, each a little lighter or darker than the one before
            z = np.cumsum(rng6.normal(0, 1, 6)) / 2.2
            for i in range(6):
                e = 2 * d / 6
                cv2.fillPoly(B, [px([(x, y) - d - s + i * e, (x, y) - d - s + (i + 1) * e, (x, y) - d + s + (i + 1) * e, (x, y) - d + s + i * e])], int(min(max(dark2 + paper * REAL6["dash_ink"] * (z[i] - z.mean()), 15), 0.8 * paper)), cv2.LINE_AA, 2)
    for x, y, text, high in words:
        t = np.zeros((int(1.6 * high * K), int(3 * high * K)), np.uint8)
        cv2.putText(t, text, (4, int(1.3 * high * K)), 0, high * K / 21, 255, int(0.45 * K), cv2.LINE_AA)
        t = t[np.ix_(t.any(1), t.any(0))][::-1]
        r, c = int((y + EDGE) * K), int((x + EDGE) * K)
        part = B[r:r + t.shape[0], c:c + t.shape[1]]
        part[:] = np.minimum(part, 255 - (t.astype(np.int32) * (255 - dark) // 255)).astype(np.uint8)
    for x, y, r in zip(rng.uniform(3, board.size[0] - 3, 4), rng.uniform(3, board.size[1] - 3, 4), rng.uniform(0.15, 0.45, 4)):      # specks: about one find in ten pictures near the car
        cv2.circle(B, tuple(int(v) for v in px((x, y))), int(r * K * F), 100 if paper == 205 else int(0.49 * paper), -1, cv2.LINE_AA, 2)
    if rng6 is not None:
        extras6(B, board, rng6, paper, px, F, look[5])
    return cv2.GaussianBlur(B, (0, 0), 0.5)


def extras6(B, board, rng, paper, px, F, beside=0.62):
    """The line across the road of white1, dirt on the board and beside it, joints of the floor"""
    for x, y, a, L, w in STRIPS.get(board.file.stem, ()):
        c, s = math.cos(a), math.sin(a)
        for g in np.arange(-L / 2, L / 2, 0.5):                                     # grey tape with a pattern
            q = [(x + c * (g + i) - s * j, y + s * (g + i) + c * j) for i, j in ((0, -w / 2), (0.5, -w / 2), (0.5, w / 2), (0, w / 2))]
            cv2.fillPoly(B, [px(q)], int(paper * (rng.uniform(0.45, 0.85) if w > 0 else 0.30)), cv2.LINE_AA, 2)
    much = DIRT.get(board.file.stem, 1.7) / 1000
    for n, on in ((rng.poisson(much * board.size[0] * board.size[1]), True), (rng.poisson(0.5 * much * 4 * 25 * (board.size[0] + board.size[1]) / 2), False)):
        for _ in range(n):
            x, y = (rng.uniform(1, q - 1) for q in board.size) if on else (rng.uniform(-25, q + 25) for q in board.size)
            if not on and -2 < x < board.size[0] + 2 and -2 < y < board.size[1] + 2:
                continue
            p, l = px((x, y)), (np.array([rng.uniform(0.3, 1.5), rng.uniform(0.1, 0.4)]) * K * F).astype(int)
            cv2.ellipse(B, tuple(int(v) for v in p), tuple(int(v) for v in l), float(rng.uniform(0, 180)), 0, 360, int((paper if on else beside * paper) * rng.uniform(0.35, 0.72)), -1, cv2.LINE_AA, 2)
    for _ in range(1):                                                              # a joint between the tiles
        a, x, y = rng.choice((0.0, 1.5708)) + 0.3, rng.uniform(-25, board.size[0] + 25), rng.uniform(-25, board.size[1] + 25)
        on = B == int(B[2, 2])
        M = np.zeros_like(B)
        cv2.line(M, *(tuple(int(v) for v in px((x + g * math.cos(a), y + g * math.sin(a)))) for g in (-300, 300)), 1, 3, cv2.LINE_AA, 2)
        B[on & (M > 0)] = int(beside * paper * 0.80)


def view2():
    """The board painter with other looks. It imports the old place.py, but painting does not need it."""
    old = sys.modules.get("place")
    sys.modules["place"] = old or types.ModuleType("place")
    try:
        return load("view2", HERE / "view2.py")
    finally:
        if old is None:
            del sys.modules["place"]


class View:
    """What the camera sees."""

    def __init__(self, board, rng, lens=LENS, look=None, expo=0.0, soft=False, nods=False, psf=0.75, jpg=30, real=0.0, rng6=None, parts=(), mount=None):
        """expo = s the shutter is open, soft = lose fine detail like the real pictures (they come as a small video), nods = the horizon may move (picture(..., nod=rad))"""
        self.rng, self.look, self.blur, noise, sky_color, self.rim = rng, look, (3, 0.7), 2.5, 140, (cv2.BORDER_CONSTANT, (120, 116, 114))
        self.expo, self.far, self.jpg = expo, soft, [cv2.IMWRITE_JPEG_QUALITY, jpg]
        self.real, self.wave, self.row, ink, self.near, self.v_now, self.at_row = real, None, 0.0, None, None, 0.0, 0
        if real:
            ink = look6(board, rng6)
            if "blur" in parts:
                psf, self.expo = psf + real * (ink[3] - psf), self.expo + real * (rng6.uniform(*ink[4]) - self.expo)
            if "paper" in parts:
                h = REAL6["paper"][0]
                self.wave = waves(board, rng6, real * (h.get(board.file.stem, h["other"]) if isinstance(h, dict) else h), REAL6["paper"][1])
            if "roll" in parts:
                self.row = REAL6["row"] * real
        printed = board.file.with_name(board.file.stem + "_photo.png")                # a printed mat: its picture (10 pixels a cm) lies on the floor
        if printed.exists():
            a = cv2.cvtColor(read_picture(printed), cv2.COLOR_BGR2GRAY)[::-1]
            f = SCALE.get(board.file.stem, 1.0) * K / 10
            a, e = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), int(EDGE * K)
            self.B = np.full((a.shape[0] + 2 * e, a.shape[1] + 2 * e), 125, np.uint8)
            self.B[e:-e, e:-e] = cv2.GaussianBlur(a, (0, 0), 0.5)
        elif look is None:
            self.B = paint_real(board, np.random.default_rng([7, int(rng.integers(1 << 30))]), real if "ink" in parts else 0.0, rng6 if "dirt" in parts else None, ink) if soft else paint(board)      # one colour: three times as quick, the eyes look at the brightness only
        else:
            other = view2()
            self.look = L = dict(other.PLAIN, **look) if isinstance(look, dict) else other.choose(look)
            self.B = other.paint(board, L, K)
            self.blur, noise, sky_color = (3 if L["blur"] <= 0.7 else 5, L["blur"]), L["noise"], self.B[:300].mean((0, 1))
            self.rim = (cv2.BORDER_CONSTANT, tuple(sky_color))
        v, u = np.mgrid[TOP:360, 0:640].astype(float)
        self.grids, self.fine = {}, {}
        if soft:
            self.blur = 3 if psf <= 0.8 else 5 if psf <= 1.1 or not real else 2 * int(math.ceil(2.5 * psf)) + 1, psf
        for i in range(-NODS, NODS + 1) if nods else (0,):
            for j in range(-1, 4 if soft else 0):                                   # -1 = whole picture; far away one row is a cm of floor: there every row is the mean of 4 thinner ones
                a = (v[FINE:] if soft else v) if j < 0 else v[:FINE] + (j - 1.5) / 4
                X, Y = floor(u[:len(a)], a, [*lens[:4], lens[4] + i * NOD_STEP, *lens[5:]])
                sky = ~np.isfinite(X)
                if mount:                                                           # the lens sits a little further ahead and beside the middle and looks a little sideways
                    X, Y = X * math.cos(mount[2]) - Y * math.sin(mount[2]) + mount[0], X * math.sin(mount[2]) + Y * math.cos(mount[2]) + mount[1]
                self.grids[i, j] = [np.where(sky, 500, q).astype(np.float32) * np.float32(K) for q in (X, Y)]
        deep = () if self.B.ndim == 2 else (3,)
        self.noise = [np.repeat(rng.normal(0, noise, (360 - TOP, 640, 1)), 3, 2).astype(np.int16) if deep else rng.normal(0, noise, (360 - TOP, 640)).astype(np.int16) for _ in range(8)]
        self.empty = np.zeros((360, 640, 3), np.uint8)
        self.empty[:] = sky_color
        self.px, self.py, self.q, self.soft = np.empty((360 - TOP, 640), np.float32), np.empty((360 - TOP, 640), np.float32), np.empty((360 - TOP, 640, *deep), np.uint8), np.empty((360 - TOP, 640, *deep), np.uint8)
        if soft:
            self.rim = (cv2.BORDER_CONSTANT, self.rim[1] if deep else int(self.B[2, 2]) if real and "ink" in parts else 117)
        self.light = self.pale = None
        if real:
            if "ink" in parts and board.file.stem in PALE6 and soft:
                q = floor(np.full(360 - TOP, 322.0), np.arange(TOP, 360, dtype=float), lens)[0]
                q = 1 + real * (np.interp(np.where(np.isfinite(q), q, 99), *PALE6[board.file.stem]) - 1)
                self.pale = [np.repeat(a[:, None], 640, 1).astype(np.float32) for a in (q, (1 - q) * ink[0])]
            if "ink" in parts:
                q = np.interp(np.arange(640), *LIGHT6)
                self.light = np.repeat((1 + real * (cv2.blur(q[None], (61, 1), borderType=cv2.BORDER_REPLICATE) - 1)).astype(np.float32), 360 - TOP, 0)
            self.ys = np.arange(TOP, 360, dtype=np.float32)
            self.coarse = [q[::6, ::16] / np.float32(K) for q in self.grids[0, 0 - 1]] if not soft else [cv2.resize(q, (40, 27), interpolation=cv2.INTER_AREA) / np.float32(K) for q in self.whole(0)]

    def whole(self, i):
        """All rows of one grid: far ones and near ones"""
        a, b = self.grids[i, 1], self.grids[i, -1]
        return [np.vstack([np.minimum(p, 120 * K) if n == 0 else np.clip(p, -120 * K, 120 * K), np.minimum(q, 120 * K) if n == 0 else np.clip(q, -120 * K, 120 * K)]) for n, (p, q) in enumerate(zip(a, b))]

    def hills(self, x, y, th):
        """How much nearer every spot of the floor looks because of the waves of the paper, against a flat floor under the car (share; 1 = the same)"""
        c, s = math.cos(th), math.sin(th)
        at = lambda px, py: cv2.remap(self.wave, ((px + EDGE) / 2.0).astype(np.float32), ((py + EDGE) / 2.0).astype(np.float32), cv2.INTER_LINEAR, None, cv2.BORDER_REPLICATE)
        q = np.array([[0.0, 5.0, 2.5, 2.5]]), np.array([[0.0, 0.0, 1.7, -1.7]])      # the car stands on it with wheels 5 cm apart along, 3.4 across
        w = at(x + c * q[0] - s * q[1], y + s * q[0] + c * q[1])[0]
        X, Y = self.coarse[0] + AHEAD, self.coarse[1]
        flat = 0.5 * (w[0] + w[1]) + (w[1] - w[0]) / 5.0 * (X - 2.5) + (w[2] - w[3]) / 3.4 * Y
        up = at(x + c * X - s * Y, y + s * X + c * Y) - flat
        return cv2.resize(1.0 - np.clip(up / LENS[6], -0.35, 0.35).astype(np.float32), (640, 360 - TOP), interpolation=cv2.INTER_LINEAR)

    def look_at(self, grid, x, y, th, d, k):
        """The floor from the place d cm further on"""
        if self.real and (self.row or self.near is not None):
            n, m = len(grid[0]), self.at_row
            X, Y = grid if self.near is None else [q * self.near[m:m + n] for q in grid]
            late = (self.row * (self.ys[m:m + n] - 280.0))[:, None]                  # s: this row was taken so much later than the middle of the floor
            D = d + self.v_now * late
            H = (th + k * D).astype(np.float32)
            a, b = np.cos(H), np.sin(H)
            self.px[:n] = X * a - Y * b + ((x + D * a + AHEAD * a + EDGE) * K).astype(np.float32)
            self.py[:n] = X * b + Y * a + ((y + D * b + AHEAD * b + EDGE) * K).astype(np.float32)
            return cv2.remap(self.B, self.px[:n], self.py[:n], cv2.INTER_LINEAR, None, *self.rim)
        h = th + k * d
        a, b = math.cos(h), math.sin(h)
        n = len(grid[0])
        cv2.addWeighted(grid[0], a, grid[1], -b, (x + d * a + AHEAD * a + EDGE) * K, self.px[:n])
        cv2.addWeighted(grid[0], b, grid[1], a, (y + d * b + AHEAD * b + EDGE) * K, self.py[:n])
        return cv2.remap(self.B, self.px[:n], self.py[:n], cv2.INTER_LINEAR, None, *self.rim)

    def take(self, grid, n, x, y, th, way, k, out):
        """The mean of n pictures while the shutter is open; the time of a picture is the middle of it"""
        for i in range(n):
            q = self.look_at(grid, x, y, th, way * ((i + 0.5) / n - 0.5), k)
            if i:
                cv2.addWeighted(out, i / (i + 1), q, 1 / (i + 1), 0, out)
            else:
                out[:] = q

    def picture(self, x, y, th, v=0.0, k=0.0, nod=0.0):
        """v, k = speed and bend of the car while the shutter is open"""
        g = min(max(int(round(nod / NOD_STEP)), -NODS), NODS) if len(self.grids) > 5 else 0
        way = v * self.expo                                                         # cm the car goes while the shutter is open
        n = 1 if way < 0.06 else 2 if way < 0.16 else 3 if way < 0.36 else 4
        if self.real:
            self.near, self.v_now, self.at_row = self.hills(x, y, th) if self.wave is not None else None, v, FINE if self.far else 0
            n = max(n, min(int(abs(way * k) * 290 / 3.0) + 1, 6))                    # the smear of the turning: no steps wider than 3 pixels
        self.take(self.grids[g, -1], n, x, y, th, way, k, self.q[FINE:] if self.far else self.q)
        if self.far:
            self.at_row = 0
            for j in range(4):
                q = self.look_at(self.grids[g, j], x, y, th, way * ((j + 0.5) / 4 - 0.5), k)
                far = q.astype(np.uint16) if j == 0 else cv2.add(far, q, dst=far, dtype=cv2.CV_16U)
            self.q[:FINE] = far // 4
        cv2.GaussianBlur(self.q, (self.blur[0],) * 2, self.blur[1], self.soft)
        if self.far:
            if self.light is not None and self.soft.ndim == 2:
                if self.pale is not None:
                    self.soft = cv2.add(cv2.multiply(self.soft, self.pale[0], dtype=cv2.CV_32F), self.pale[1], dtype=cv2.CV_8U)
                self.soft = cv2.multiply(self.soft, self.light, dtype=cv2.CV_8U)
            q = cv2.add(self.soft, self.noise[int(self.rng.integers(8))], dtype=cv2.CV_8U)
            img = self.empty.copy()
            q = cv2.imdecode(cv2.imencode(".jpg", q, self.jpg)[1], cv2.IMREAD_UNCHANGED)
            img[TOP:] = q if q.ndim == 3 else cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)
            return img
        img = self.empty.copy()
        img[TOP:] = cv2.add(self.soft, self.noise[int(self.rng.integers(8))], dtype=cv2.CV_8U)
        return img


NODS, NOD_STEP = 12, 0.0015                                       # the picture grids for the nodding: -0.018 to 0.018 rad
FINE = 44                                                         # so many rows from the top are far away: there one row is 0.4 cm of floor and more


class Planner:
    """raceline.plan in simulated time: the answer is there plan_s seconds after it was asked."""

    def __init__(self, clock, seconds):
        self.clock, self.seconds, self.line, self.due, self.took = clock, seconds, None, 0.0, []

    def ask(self, mid, hl, hr, **settings):
        import raceline
        t = time.perf_counter()
        self.line = raceline.plan(mid, hl, hr, **settings)
        self.took.append(time.perf_counter() - t)
        self.due = self.clock[0] + self.seconds

    def answer(self):
        if self.line is None or self.clock[0] < self.due:
            return None
        line, self.line = self.line, None
        return line

    def close(self):
        pass


class Film:
    """The first run of a setting for see_run.py: the pictures as mp4, all numbers as npz."""

    def __init__(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        self.name = str(OUT / re.sub(r"[^\w-]+", "_", name))
        self.mp4 = cv2.VideoWriter(self.name + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 29, (640, 360))
        self.words, self.path, self.pics, self.marks, self.info = [], [], [], [], []

    def drive(self, t, car, steer, gas, word, side, hand):
        if word not in self.words:
            self.words.append(word)
        self.path.append((t, car["x"], car["y"], car["th"], car["v"], steer, gas, self.words.index(word), side, hand))

    def picture(self, img, t, pose, b):
        self.mp4.write(img)
        own = (b.seen_map() or {}).get("car")
        self.pics.append((t, *pose, *(own if own is not None else (np.nan,) * 3)))
        self.marks += [(len(self.pics) - 1, float(q[0]), float(q[1])) for q in b.marks]
        self.info.append({k: v if isinstance(v, (bool, int, str)) or v is None else float(v) for k, v in dict(b.info).items() if np.isscalar(v) or v is None})

    def save(self, b, board, reverse, places, text):
        self.mp4.release()
        m = b.seen_map() or {}
        own = {k: np.zeros((0, 2)) if m.get(k) is None else np.asarray(m[k], float)[:, :2] for k in ("mid", "line")}
        np.savez_compressed(self.name + ".npz", path=np.array(self.path), pictures=np.array(self.pics), marks=np.array(self.marks).reshape(-1, 3), words=np.array(self.words),
                            own_mid=own["mid"], own_line=own["line"], info=json.dumps(self.info), board=str(board.file), reverse=reverse, places=json.dumps(places), text=text)
        return self.name + ".npz"


# what the real drives showed (done.txt says how it was measured)
POWER = (0.84, 1.02)                                              # strength against the speed table, one number a drive
WANDER = 0.05                                                     # and so much stronger or weaker for a second or so
PLAY = 0.0025                                                     # the front wheels come back to a slightly different place every time (1/cm)
EXPO = (0.006, 0.012)                                             # s, the shutter
NOD, NOD_S = 0.0035, 0.08                                         # rad up and down, for how long (s)


class Walls:
    """The turning as turned.py reads it from the walls: a wrong scale, things near the car that move when it drives past them (the same in every lap, and changing ones), noise, now and then quite wrong"""

    def __init__(self, rng, level):
        self.rng, self.level, R = rng, level, REAL6
        self.scale = rng.normal(*R["turn_left"]), rng.normal(*R["turn_right"])
        self.many = np.arange(R["turn_waves"][0], R["turn_waves"][1] + 1)
        self.a = rng.normal(0, 1, (2, len(self.many)))
        self.noise, self.often = rng.uniform(*R["turn_pic"][:2]), rng.uniform(*R["turn_bad"][:2])
        self.slow, self.last = 0.0, None

    def see(self, d, shot, board, old):
        R, x, y, th = REAL6, *shot[1:4]
        if self.last is None:
            self.last = x, y
        way = (x - self.last[0]) * math.cos(th) + (y - self.last[1]) * math.sin(th)
        self.last = x, y
        way = way if abs(way) < 8 else 0.0                                          # a hand moved it
        i = int(np.argmin((board.mid[:, 0] - x) ** 2 + (board.mid[:, 1] - y) ** 2))
        g = 2 * math.pi * self.many * i / board.n
        here = float(self.a[0] @ np.cos(g) + self.a[1] @ np.sin(g)) / math.sqrt(len(self.many))
        keep = math.exp(-abs(way) / R["turn_slow"][1])
        self.slow = self.slow * keep + float(self.rng.normal(0, math.sqrt(1 - keep * keep)))
        e = d * self.scale[0 if d > 0 else 1] + way * (R["turn_place"] * here + R["turn_slow"][0] * self.slow) + float(self.rng.normal(0, math.sqrt(max((self.noise + R["turn_pic"][2] * abs(d)) ** 2 - (0.003 + 0.02 * abs(d)) ** 2, 0))))
        if self.rng.random() < self.often and abs(way) > 0.3:
            e += float(self.rng.normal(0, R["turn_bad"][2]))
        return old + self.level * e


def v_nod(car):
    """A standing car does not nod"""
    return min(abs(car["v"]) / 15.0, 1.0)


def few_cm(board, cm, rng):
    """A place with about so many cm of straight road ahead, then a bend begins (the place with the shortest straight that is long enough)"""
    k = np.gradient(np.unwrap(np.r_[board.th, board.th, board.th])) / board.step
    k = np.abs(np.convolve(k, np.ones(7) / 7, "same")[board.n:2 * board.n])
    k = np.r_[k, k]
    ahead = np.array([int(np.argmax(k[i:] > 0.02)) if (k[i:] > 0.02).any() else 0 for i in range(board.n)]) * board.step
    good = np.nonzero(np.abs(ahead - cm) < 1.0)[0]
    return int(rng.choice(good)) if len(good) else int(np.argmax(ahead))


def numbered(b, n):
    return [n] if hasattr(b, "beat") else []                                        # Race Car 10 and later work out by it when the picture was taken


def rounds(shots, here):
    """Only whole rounds of the camera's rhythm, four steps of 33 ms and one of 67. In the three recorded drives a picture that the laptop left out has no number: the rhythm jumped there, and again where the film of times
    begins anew. The real camera never does that (36 drives, 26 Dec), only after a hole in the WiFi"""
    g, late, k, S, H = np.diff(shots), here - shots, 0, [], []
    while k + 5 < len(shots):
        if g[k + 4] > 0.055 and (g[k:k + 4] < 0.045).all():
            S, H, k = S + list(0.2 * (len(S) // 5) + shots[k:k + 5] - shots[k]), H + list(late[k:k + 5]), k + 5
        else:
            k += 1
    return np.array(S), np.array(S) + np.array(H)


def race(job):
    folder, board_name, name, settings, run, seed = job
    started = time.perf_counter()
    cv2.setNumThreads(1)
    full_speed()
    if folder not in sys.path:
        sys.path.insert(0, folder)
    s = dict(settings)
    level, off6, backs = float(s.pop("real", 1.0)), s.pop("real_off", "").split(), float(s.pop("backs", 1.0))
    parts6 = [q for q in ("turn", "paper", "roll", "ink", "blur", "mount", "dirt", "steer", "brake", "late", "walls") if q not in off6]
    level = 0.0 if s.get("kind") else level
    REAL6.update({k: tuple(v) if isinstance(v, list) else v for k, v in s.pop("real6", {}).items()})      # {"real6": {"paper": [0.3, 26]}} = one of the numbers another way
    kind, parts = bool(s.pop("kind", 0)), s.pop("off_parts", "")                    # the old kind world; single hard parts switched off
    hard = {q: not kind and q not in parts for q in ("clock", "blur", "soft", "nod", "wander", "wheel")}
    reverse, look, film, seconds, plan_s = s.pop("reverse", False), s.pop("look_ms", 25 if kind else None), s.pop("film", False), s.pop("seconds", 60.0), s.pop("plan_s", 0.8)
    colors, slack, few = s.pop("look", None), s.pop("slack", 0.0), s.pop("few", 0.0)
    kick = float(s.pop("kick", 0.0))                                                # how much the speed jumps by itself (cm/s per root second): see car_model7.step
    tyres = s.pop("tyres", None)                                                    # so much sideways acceleration the tyres hold (cm/s2); None = as car_model7 says (400, a guess)
    free = s.pop("free", None)                                                      # throttle off: so quickly (s) the speed goes; None = as it was (0.13). The films of 26 Dec say 0.06
    sticks, above, force = float(s.pop("sticks", 0.0)), float(s.pop("above", 0.0)), s.pop("power", None)      # sticks: 1 = turned wheels hold the car as in 23 real drives; above: cm/s more for every throttle step over 0xB4 (a guess); power: exactly this strength (the drives: 0.68 weak battery .. 1.05)
    holds = float(s.pop("holds", 0.0))                                              # 1 = the car as six real races show it (26 Dec): see car_model7.top_speed
    pull = float(s.pop("pull", 1.0))                                                # 1 = the car as it is since 25 Dec 11:50 (it pulls to the right), 0 = as it was before
    knock = float(s.pop("knock", 0.0))                                              # somebody pushed the camera: it looks so much higher (rad)
    slows = float(s.pop("slows", 2.1))                                              # with a weaker throttle the real car gets slower only half as quickly as was believed until 26 Dec (12 drives, driven by hand); 1 = as before
    aside = float(s.pop("aside", 0.0))                                              # it looks so far to the left of where the car drives (rad)
    rolled, sight = float(s.pop("rolled", 0.0)), s.pop("sight", None)               # ... and it is turned sideways so much (rad); sight = exactly this tilt, whatever the board
    again, other = s.pop("again", []), s.pop("other", None)                         # at these seconds: stop, put down somewhere else, G. other = from the first of them on another board
    colors = 100 * seed + run if colors == "each" else colors
    at_point, still_s = s.pop("at", None), float(s.pop("still_s", 3.0))             # the car starts at this point of the middle line (None: anywhere); standing for so long = it is stuck
    if isinstance(s.get("memory"), str):
        s["memory"] = s["memory"].replace("{run}", str(run))
    world = s.pop("world", "new")                                                   # old = the car as it was believed to be until 25 Dec 04:55
    cm = load("car_measured", (HERE / "car_model7.py") if not kind else HERE / ("car_model3.py" if world == "new" else "car_model.py"))
    if free is not None:
        cm.FREE = float(free)
    real = np.load(REAL)
    board = Board(board_name, reverse)
    rng = np.random.default_rng([seed, run])                                        # the same worlds for every setting
    left, right, power, stall = rng.uniform(0.92, 1.08), rng.uniform(0.92, 1.08), rng.uniform(0.85, 1.12), int(rng.choice((-1, 0, 0, 1)))
    if not s.pop("weak", 0) and not kind:                                            # measured in the real films of 25 Dec: left 1.04 to 1.07, right 1.12 to 1.15 of the table
        left, right = 1.045 + 0.6 * (left - 1), 1.045 + 0.6 * (right - 1)            # 1.00 to 1.10 of the new table
    lens = list(LENS)                                                               # the camera is never exactly as measured
    lens[0] *= 1 + rng.normal(0, 0.01)
    lens[4] += rng.normal(0, 0.006) if world == "old" else rng.normal(-0.003, 0.007)                   # tilt: 0.011 to 0.031 in the real drives
    lens[6] *= 1 + rng.normal(0, 0.015)
    rng3, rng4 = np.random.default_rng([seed, run, 3]), np.random.default_rng([seed, run, 4])
    own = {} if world == "old" else dict(dead=rng3.uniform(0.11, 0.16), wheels=rng3.uniform(0.02, 0.06), grip=rng3.uniform(300, 500))
    drive = int(rng4.integers(3))                                                   # which of the three real drives lends its times
    looks, shots, here = real["look%d" % drive], real["shot%d" % drive], real["here%d" % drive]
    shots, here = rounds(shots, here) if hard["clock"] else (shots, here)
    looks = looks * float(s.pop("slow", 1.0))                                      # 2 = the laptop on its battery (white 1, 26 Dec): it needs twice as long for a picture, and some are never looked at
    holes = [list(q) for q in s.pop("gaps", [])]                                   # [[20, 0.35], ...]: at 20 s no picture comes for 0.35 s, those are gone for good and have no number
    at, end = int(rng4.integers(len(shots))), 0.2 * len(shots) / 5 if hard["clock"] else shots[-1] + 1 / 30
    shots, here = (np.r_[q[at:], end + q[:at]] - shots[at] for q in (shots, here))  # another moment of the film to begin with
    video = float(VIDEO + (here - shots).mean()) if hard["clock"] else 0.0          # the mean delay of the pictures is already in the measured delay of the commands
    if not kind:
        power = rng4.uniform(*POWER)
        power = power if force is None else float(force)
        own.update(dead=own["dead"] - video, dead_gas=rng4.uniform(0.13, 0.17) - video, rub=rng4.uniform(0.85, 1.2), down=rng4.uniform(0.19, 0.27) * slows, wander=WANDER if hard["wander"] else 0.0, play=PLAY if hard["wheel"] else 0.0, rng=rng4)
    if kick and not kind:
        own.update(kick=kick)
    rng6 = np.random.default_rng([seed, run, 6])
    if holds and not kind:                                                          # wheels at their stop rub: no share of the speed is lost, the car is held. In gentle bends almost nothing is lost
        own.update(rub=rng6.uniform(0.1, 0.5), holds=(holds * rng6.uniform(7, 16), holds * rng6.uniform(14, 28)))
        rng6 = np.random.default_rng([seed, run, 6])
    if sticks and not kind:
        own.update(stick=sticks * float(np.random.default_rng([seed, run, 11]).uniform(0.9, 1.6)))
    if above and not kind:
        own.update(above=above)
    if level:                                                                       # like the films
        q = [rng6.normal(*REAL6["left"]), rng6.normal(*REAL6["right"]), rng6.uniform(*REAL6["dead"])]
        if "steer" in parts6:
            left, right = left + level * (q[0] - left), right + level * (q[1] - right)
            own.update(under=REAL6["under"] / math.sqrt(level) if REAL6["under"] else 0.0, wheels=own["wheels"] + level * (rng6.uniform(*REAL6["wheels"]) - own["wheels"]))
        if "late" in parts6:
            own["dead"] += level * (q[2] - video - own["dead"])
        own.update(real=level if "brake" in parts6 else 0.0, backs=backs, pull=pull * (1 + float(np.random.default_rng([seed, run, 10]).normal(0, 0.12))))
        wall = Walls(np.random.default_rng([seed, run, 8]), level)
    eye = dict(real=level, rng6=np.random.default_rng([seed, run, 9]), parts=parts6) if level else {}
    if level and "mount" in parts6:
        q = camera6(board, seed + run - 1)
        lens[0] += level * (LENS[0] - lens[0])
        lens[4], lens[6] = lens[4] + level * (LENS[4] + q[0] - lens[4]), lens[6] + level * (LENS[6] * (1 + q[1]) - lens[6])
        eye["mount"] = [level * a for a in q[2:]]
        eye["mount"][2] += aside
    lens[4], lens[5] = lens[4] + knock if sight is None else float(sight), lens[5] + rolled
    eye.update(expo=rng4.uniform(*EXPO) if hard["blur"] else 0.0, soft=hard["soft"], nods=hard["nod"])
    view = View(board, np.random.default_rng([seed, run, 1]), lens, colors, **eye)

    def put(i, side=0.0, angle=0.0):
        th = float(board.th[i]) + angle
        p = board.mid[i] + side * board.normal[i] - MIDDLE * np.array([math.cos(th), math.sin(th)])
        return cm.new(float(p[0]), float(p[1]), th, 0.0, power=power, **dict(own, **({"grip": float(tyres)} if tyres else {})))

    idx = int(rng.integers(board.n))
    if few:                                                                         # the student: "he would most likely start where he has a few cm of straight"
        idx = few_cm(board, few, rng)
    aside_cm, turned = rng.uniform(-2.5, 2.5), math.radians(rng.uniform(-6, 6))
    idx, car = (idx, put(idx, aside_cm, turned)) if at_point is None else (int(at_point), put(int(at_point), 0.2 * aside_cm, 0.3 * turned))
    clock = [1000.0]                                                                # the clock of the driver, seconds
    planner = Planner(clock, plan_s)
    r = dict(laps=0.0, off=0, stuck=0, lap_times=[], race_laps=[], places=[], first_race=None, in_race=0.0, crash=None, film=None, own_laps=0.0, v=0.0, most=0.0, mostly=0.0, body=0.0, look=view.look)
    film = Film("%s_%s_%d" % (name, board.file.stem, seed)) if film and run == 0 else None
    n_see, t_see, t_draw, t_act, ticks, raced = 0, 0.0, 0.0, 0.0, 0, 0
    speeds, sides, body, way, mark, lap_from, lap_ticks, still, hand = [], [], [], 0.0, 0.0, 0.0, [0, 0], 0.0, None
    steer, gas, word, side, turns = 0x80, 0x80, "STOP", 0.0, 0
    next_picture, next_act, newest, looking, ready_at, t_pic, t = 0.0, 0.0, None, None, 0.0, 0.0, 0.0
    coming, n_pic, count, nod, nod_t, pic0 = [], 0, 0, 0.0, 0.0, 0.0                           # pictures that are taken but not here yet
    b, seen_th, moved, rng2 = None, None, False, np.random.default_rng([seed, run, 2])
    walls_scale = 1 + rng2.normal(0, 0.02)
    try:
        import race_driver
        b = race_driver.RaceDriver(planner=planner, **s)
        for _ in range(15):
            b.wait(view.picture(car["x"], car["y"], car["th"]), clock[0], *numbered(b, count)); count += 1
            clock[0] += 1 / 29
        b.start()
        zero = clock[0]
        for k in range(int(round(seconds / STEP))):
            t = k * STEP + 1e-9
            clock[0] = zero + t
            if again and t >= again[0]:                                             # stopped, carried away, put down, started again
                again.pop(0)
                b.stop()
                if other:
                    board, other = Board(other, reverse), None
                    view = View(board, np.random.default_rng([seed, run, 7]), lens, colors, **eye)
                idx = int(rng.integers(board.n))
                car = put(idx, rng.uniform(-2.5, 2.5), math.radians(rng.uniform(-6, 6)))
                for _ in range(20):
                    b.wait(view.picture(car["x"], car["y"], car["th"]), clock[0], *numbered(b, count)); count += 1
                    zero, clock[0] = zero + 1 / 29, clock[0] + 1 / 29
                b.start()
                r.setdefault("starts", []).append([round(t, 1), None])
                hand, still, mark, lap_from, lap_ticks, newest, looking, seen_th, steer, gas = None, 0.0, way, t, [0, 0], None, None, None, 0x80, 0x80
                coming, pic0, next_picture = [], t - shots[n_pic % len(shots)], t
            if t >= next_picture:                                                   # the camera takes a picture
                shot, i = (car["x"], car["y"], car["th"], car["v"], car["k"]), n_pic % len(shots)
                if hard["nod"]:                                                     # the nodding: up and down around the usual tilt, half forgotten after NOD_S
                    keep = math.exp(-(t - nod_t) / NOD_S)
                    nod, nod_t = nod * keep + float(rng4.normal(0, NOD * math.sqrt(1 - keep * keep))) * v_nod(car), t
                if n_pic and not i:
                    pic0 += end                                                     # the film of times begins again
                n_pic += 1
                now = pic0 + (here[i] + VIDEO if hard["clock"] else here[i])        # without "clock": the time stamp is the time of the picture, as it was believed
                next_picture = pic0 + (shots if hard["clock"] else here)[i + 1] if i + 1 < len(shots) else pic0 + end
                if not any(a <= t < a + long for a, long in holes):
                    count += 1                                                      # counted where it arrives
                    coming.append((now if hard["clock"] else t, *shot, nod, count))
            while coming and t >= coming[0][0]:                                     # it is here; only the newest one waits to be looked at
                newest = coming.pop(0)
            if looking is not None and t >= ready_at:                               # looking at a picture takes a while
                q = time.perf_counter()
                img = view.picture(*looking[1:7])
                q1 = time.perf_counter()
                if hand is not None or seen_th is None or moved:                     # the simulated room has no walls: the turning they would show, not quite exact
                    b.turn_given = None
                else:
                    d = math.remainder(looking[3] - seen_th, 2 * math.pi)            # a hand puts it back with the direction of the road there: that may be a whole turn away
                    b.turn_given = d * walls_scale + float(rng2.normal(0, 0.003 + 0.02 * abs(d))) if abs(d) < 0.6 else None      # so much from one picture to the next: the walls do not tell that either
                    if b.turn_given is not None and level and "turn" in parts6:
                        b.turn_given = wall.see(d, looking, board, b.turn_given)
                seen_th, moved = looking[3], hand is not None
                b.see(img, zero + looking[0], *numbered(b, looking[7]))              # the number of the picture: some are never looked at
                q2 = time.perf_counter()
                n_see, t_draw, t_see, t_pic = n_see + 1, t_draw + q1 - q, t_see + q2 - q1, looking[0]
                if film:
                    film.picture(img, looking[0], looking[1:4], b)
                elif n_see % 25 == 0:
                    b.seen_map()                                                    # the window asks for it too
                looking, next_act = None, t                                         # a command goes out right after every picture
            if looking is None and newest is not None:
                looking, newest, ready_at = newest, None, t + (float(rng4.choice(looks)) if look is None else look / 1000)
            if t >= next_act:                                                       # and every 25 ms, from another thread
                q = time.perf_counter()
                old = steer
                steer, gas, word = b.act(clock[0])
                turns += steer != old
                t_act += time.perf_counter() - q
                next_act = t + 0.025
                if t - t_pic > 0.5:                                                 # the program lets go when there is no picture
                    gas = 0x80
                ticks, raced = ticks + 1, raced + (word == "RACE")
                lap_ticks = [lap_ticks[0] + 1, lap_ticks[1] + (word == "RACE")]
                if word == "RACE" and r.get("starts") and r["starts"][-1][1] is None:
                    r["starts"][-1][1] = round(t - r["starts"][-1][0], 1)
                if word == "RACE" and r["first_race"] is None:
                    r["first_race"] = t
                if film:
                    film.drive(t, car, steer, gas, word, side, hand is not None)
            if hand is None:
                car["bend"] = left if steer < 0x80 else right                       # this car's own strength to either side
                car = cm.step(car, steer, gas - stall if gas > 0x80 else gas, STEP)
            elif t >= hand:                                                         # put back by hand
                car, hand, still, mark, lap_from, lap_ticks = put(idx), None, 0.0, way, t, [0, 0]
            if k % 2 or hand is not None:
                continue
            mx, my = car["x"] + MIDDLE * math.cos(car["th"]), car["y"] + MIDDLE * math.sin(car["th"])
            near = (idx + np.arange(-14, 26)) % board.n
            j = int(np.argmin((board.mid[near, 0] - mx) ** 2 + (board.mid[near, 1] - my) ** 2))
            way, idx = way + (j - 14) * board.step, int(near[j])
            side = float((mx - board.mid[idx, 0]) * board.normal[idx, 0] + (my - board.mid[idx, 1]) * board.normal[idx, 1])
            room = board.hl[idx] - side if side > 0 else board.hr[idx] + side
            still = still + 2 * STEP if abs(car["v"]) < 0.5 else 0.0
            if room < 0 and not r.get("out"):                                       # half of the car is over a solid line: this counts as leaving the road
                r.setdefault("outs", []).append((round(t, 1), word, round(mx), round(my)))
            r["out"] = room < (0.5 if r.get("out") else 0.0)
            r["over"], r["over_s"] = max(r.get("over", 0.0), -room), r.get("over_s", 0.0) + (room < 0) * 2 * STEP
            if room < -slack or still > still_s:
                r["off"], r["stuck"] = r["off"] + (room < -slack), r["stuck"] + (room >= -slack)
                r["places"].append((round(mx), round(my), "off" if room < 0 else "stuck", word, round(t, 2)))
                hand = t + 1.0
                continue
            speeds.append(car["v"])
            sides.append(abs(side))
            body.append(room < HALF)
            if way - mark >= board.lap:                                             # a whole lap without a hand
                r["lap_times"].append(t - lap_from)
                if lap_ticks[1] > 0.95 * lap_ticks[0]:
                    r["race_laps"].append(t - lap_from)
                mark, lap_from, lap_ticks = mark + board.lap, t, [0, 0]
        b.stop()
        r["own_laps"] = float(b.laps)
    except Exception:
        r["crash"] = "after %.1f s: %s" % (t, traceback.format_exc())
    r.update(laps=way / board.lap, in_race=raced / max(ticks, 1), turns=turns / seconds)
    if sides:
        r.update(v=float(np.mean(speeds)), most=max(sides), mostly=float(np.quantile(sides, 0.95)), body=float(np.mean(body)))
    r["real"] = dict(all=time.perf_counter() - started, draw=1000 * t_draw / max(n_see, 1), see=1000 * t_see / max(n_see, 1), act=1000 * t_act / max(ticks, 1), pictures=n_see, plan=max(planner.took, default=0.0), plans=len(planner.took))
    if film and film.pics:
        r["film"] = film.save(b, board, reverse, r["places"], "%s, %s, seed %d: %.1f laps in %.0f s, off %d, stuck %d" % (name, board_name, seed, r["laps"], seconds, r["off"], r["stuck"]))
    return r


def show(board, name, seconds, R):
    laps, first = sum(max(q["laps"], 0) for q in R), [q["first_race"] for q in R if q["first_race"] is not None]
    lap, fast = [x for q in R for x in q["lap_times"]], [x for q in R for x in q["race_laps"]]
    n = len(R)
    where = {}
    for q in R:
        for x, y, what, word, _ in q["places"]:
            p = (round(x / 10) * 10, round(y / 10) * 10, what, word)
            where[p] = where.get(p, 0) + 1
    print("%s | %s | %.1f laps in %.0f s (its own count %.1f) | off %.2f, stuck %.2f a lap | without a hand %d of %d" % (
        board, name, laps / n, seconds, np.mean([q["own_laps"] for q in R]), sum(q["off"] for q in R) / max(laps, 0.1), sum(q["stuck"] for q in R) / max(laps, 0.1), sum(q["off"] + q["stuck"] == 0 and not q["crash"] for q in R), n))
    print("    lap %s s, laps all in RACE %s s (best %s) | %.0f cm/s | RACE after %s s in %d of %d, %.0f %% of the time | beside the middle at most %.1f cm, 95 %% under %.1f, body over a line %.0f %% of the time" % (
        "%.1f" % np.median(lap) if lap else "-", "%.1f" % np.median(fast) if fast else "-", "%.1f" % min(fast) if fast else "-", np.mean([q["v"] for q in R]), "%.1f" % np.median(first) if first else "-",
        len(first), n, 100 * np.mean([q["in_race"] for q in R]), max(q["most"] for q in R), np.mean([q["mostly"] for q in R]), 100 * np.mean([q["body"] for q in R])))
    if where:
        print("    left the road at x,y cm: " + "  ".join("%d,%d %s in %s x%d" % (*a, c) for a, c in sorted(where.items(), key=lambda q: -q[1])[:6]))
    w = [q["real"] for q in R]
    print("    real time %.0f s a race: drawing %.1f, looking %.1f ms a picture (%d pictures), act %.2f ms%s" % (np.mean([q["all"] for q in w]), *(np.mean([q[k] for q in w]) for k in ("draw", "see")), np.mean([q["pictures"] for q in w]),
          np.mean([q["act"] for q in w]), ", planning %.1f s at most, %.1f plans a race" % (max(q["plan"] for q in w), np.mean([q["plans"] for q in w])) if any(q["plans"] for q in w) else ""))
    for i, q in enumerate(R):
        if q["look"]:
            print("    run %d: %.1f laps, off %d, stuck %d | " % (i, q["laps"], q["off"], q["stuck"]) + ", ".join("%s %s" % a for a in q["look"].items() if a[1]))
        if q["film"]:
            print("    film: " + q["film"])
    bad = [q["crash"] for q in R if q["crash"]]
    if bad:
        print("    THE DRIVER CRASHED in %d of %d races. The first one %s" % (len(bad), n, bad[0]))
    sys.stdout.flush()


if __name__ == "__main__":
    folder, board_name, runs, processes = str(Path(sys.argv[1]).resolve()), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    V = json.loads(Path(sys.argv[5]).read_text(encoding="utf-8-sig") if sys.argv[5].endswith(".json") else sys.argv[5])
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    jobs = [(folder, board_name, name, s, run, seed) for name, s in V.items() for run in range(runs)]
    T = time.time()
    pool = Pool(min(processes, len(jobs))) if processes > 1 and len(jobs) > 1 else None
    done = []
    for q in pool.imap(race, jobs) if pool else map(race, jobs):
        done.append(q)
        if len(done) % runs == 0:
            name = jobs[len(done) - 1][2]
            show(board_name, name, V[name].get("seconds", 60.0), done[-runs:])
    if pool:
        pool.close()
        pool.join()
    print("(%.0f s)" % (time.time() - T))
