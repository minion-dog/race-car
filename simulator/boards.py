"""The maps: which there are, their names, their pictures, the best results in the simulator, and the maps that people draw themselves.

A map is a file .npz: mid, left, right (n, 2) in cm = the middle of the road and its two solid lines, dash (m, 4) = x, y, heading, length of every dash, size = the sheet"""
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

import ui
from sim import sim
from worlds import WORLDS

HERE = Path(__file__).resolve().parent
MAPS, RESULTS = HERE / "maps", HERE / "results.json"
STEP, HALF = 0.5, 4.5                                               # our own maps: cm from point to point, from the middle of the road to its lines (9 cm between the lines)
DASH, GAP = 2.6, 5.2                                                # length of a dash and from dash to dash (cm), like on the real boards
WHITE, PINK, GREY = (236, 240, 242), (204, 188, 240), (170, 168, 164)      # the paper (BGR)
REAL = [("pwhite1", "Road #1", WHITE), ("camel", "Camel", WHITE), ("easy14", "Easy pink", PINK), ("long", "Long easy", WHITE), ("ppink", "Hard pink", PINK),
        ("pwhite2", "White #2", WHITE), ("mat", "Race mat", GREY), ("plong", "Long blue (impossible)", WHITE), ("teacher", "Teacher's drawing", WHITE)]
TOO_TIGHT = "real/mat", "real/plong"                                # these have bends that the car cannot take: the real one has not done them either


known = {}                                                          # file -> Map


class Map:
    """One map of the list: its file, the group (real, practice, mine) and the name on the screen"""

    def __init__(self, file, group, name, paper=WHITE):
        self.file, self.group, self.name, self.paper, self.key = Path(file), group, name, paper, "%s/%s" % (group, Path(file).stem)
        self.tile, self.lap = {}, None
        self.world = ([q[0] for q in REAL].index(self.file.stem) if group == "real" else max(number(self.name), 1)) % len(WORLDS)      # neighbours in the list stand in different worlds; the visitor can change it

    def board(self, reverse=False):
        """The map ready to drive on: point 0 of all lines is the start, clockwise (reverse: the other way round)"""
        b = sim.Board(str(self.file), reverse)
        at = start_place(b)
        for k in ("mid", "left", "right", "th", "normal", "hl", "hr"):
            setattr(b, k, np.roll(getattr(b, k), -at, 0))
        b.paper, b.name, b.at = self.paper, self.name, at           # at = where the start is in the file: the simulator needs it
        b.world = self.world                                        # the room it lies in (worlds.py)
        b.start = float(b.mid[0, 0]), float(b.mid[0, 1]), float(b.th[0])
        return b

    def picture(self, w, h):
        """A small picture of the road for the list. Made once; then the length of a lap (cm) is known too"""
        if (w, h) not in self.tile:
            b = self.board()
            self.lap, self.tile[w, h] = b.lap, small_picture(b, w, h)
        return self.tile[w, h]


def all_maps():
    """Every map once: the real boards, the practice boards, the ones people have drawn here. A file that cannot be read is left out"""
    out = [(MAPS / "real" / (f + ".npz"), "real", name, paper) for f, name, paper in REAL]
    practice = sorted((MAPS / "practice").glob("new*.npz")) + sorted((MAPS / "practice").glob("made*.npz"))
    out += [(f, "practice", "Practice %d" % (i + 1)) for i, f in enumerate(practice)]
    out += [(f, "mine", "My map %d" % number(f)) for f in sorted((MAPS / "mine").glob("my*.npz"), key=number)]
    for q in out:                                                   # a map that is known already keeps its picture
        if q[0] not in known and readable(q[0]):
            known[q[0]] = Map(*q)
    return [known[q[0]] for q in out if q[0] in known and q[0].exists()]


def number(file):
    """my12.npz -> 12"""
    return int("0" + "".join(c for c in Path(file).stem if c.isdigit()))


def readable(file):
    try:
        with np.load(file) as z:
            return all(k in z.files for k in ("mid", "left", "right", "dash", "size"))
    except Exception:
        return False


def find(what):
    """A map by its key ("real/camel"), by its file, or a Map as it is"""
    if isinstance(what, Map):
        return what
    what = str(what).replace("\\", "/")
    what = what[:-4] if what.endswith(".npz") else what
    return next((m for m in all_maps() if what.endswith(m.key)), None)


def bends(P, step, smooth):
    """How sharply a closed line bends at every point (1/cm, + = to the left), over about so many cm"""
    n = max(int(round(smooth / step)), 1)
    t = np.roll(P, -n, 0) - np.roll(P, n, 0)
    th = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))
    turn = np.roll(th, -n) - np.roll(th, n)
    return (turn + math.pi) % (2 * math.pi) / (2 * n * step) - math.pi / (2 * n * step)


def start_place(b):
    """Where the car starts: on the longest straight, a few cm after it begins (so somebody would put it down there)"""
    straight = np.abs(bends(b.mid, b.step, 3.0)) < 0.022
    if straight.all() or not straight.any():
        return 0
    first, best = int(np.argmin(straight)), (0, 0)                  # a point in a bend: from there every straight is in one piece
    run = 0
    for i in range(1, b.n + 1):
        run = run + 1 if straight[(first + i) % b.n] else 0
        best = max(best, (run, first + i - run + 1))
    return int(best[1] + min(best[0] * 0.35, 12.0 / b.step)) % b.n


def small_picture(b, w, h):
    """The board as it lies there, seen from above: w x h pixels"""
    f, P = 2, np.vstack([b.left, b.right])                          # drawn twice as big, then made smaller: smooth lines
    turn = np.array([[0, -1], [1, 0]]) if np.ptp(P[:, 1]) > 1.1 * np.ptp(P[:, 0]) else np.eye(2)      # a tall board lies on its side: so it is seen larger
    lo, hi = (P @ turn).min(0), (P @ turn).max(0)
    k = f * min((w - 26) / (hi[0] - lo[0]), (h - 22) / (hi[1] - lo[1]))
    dot = lambda Q: np.round((Q @ turn - (lo + hi) / 2) * (k, -k) + (f * w / 2, f * h / 2)).astype(np.int32).reshape(-1, 1, 2)
    img = ui.ground_of(b.name, f * w, f * h, ui.PINKISH if tuple(b.paper) == tuple(PINK) else None)
    road = [dot(b.left), dot(b.right)]
    cv2.polylines(img, road, True, ui.WHITE, 5 * f, cv2.LINE_AA)    # white rims, dark asphalt
    cv2.fillPoly(img, road, ui.ASPHALT, cv2.LINE_AA)
    cv2.polylines(img, road, True, ui.WHITE, f + 1, cv2.LINE_AA)
    for x, y, a, long in b.dash[:, :4]:
        d = 0.5 * long * np.array([math.cos(a), math.sin(a)])
        cv2.polylines(img, [dot(np.array([(x, y) - d, (x, y) + d]))], False, (225, 225, 225), 1 if k < 2.4 * f else f, cv2.LINE_AA)
    a, c = dot(b.left[:1])[0, 0], dot(b.right[:1])[0, 0]            # the start: a thick white line across the road
    cv2.line(img, tuple(int(q) for q in a), tuple(int(q) for q in c), ui.WHITE, 5 * f, cv2.LINE_AA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


# ---- the best results in the simulator
def results():
    """{key of the map: dict laps (in 60 s), lap (best lap in s), who, reverse}"""
    try:
        q = json.loads(RESULTS.read_text(encoding="utf-8"))
        return {k: v for k, v in q.items() if isinstance(v, dict) and "laps" in v}
    except Exception:
        return {}


def write_results(q):
    try:
        new = RESULTS.with_suffix(".new")
        new.write_text(json.dumps(q, indent=1), encoding="utf-8")
        os.replace(new, RESULTS)                                    # never half a file
    except OSError:
        pass                                                        # a folder that cannot be written: then there is no list of the best ones


def add_result(key, laps, lap, who, reverse):
    """Keeps it when it is the best one so far on this map. -> the best one before, or None"""
    q = results()
    old = q.get(key)
    if old is None or laps > old["laps"]:
        write_results(dict(q, **{key: dict(laps=round(laps, 2), lap=lap and round(lap, 2), who=who, reverse=reverse)}))
    return old


# ---- own maps
def road(mid):
    """A closed line (n, 2) in cm -> everything a map needs: a road of the real width with dashes"""
    n = np.roll(mid, -2, 0) - np.roll(mid, 2, 0)
    n = np.stack([-n[:, 1], n[:, 0]], 1) / np.maximum(np.hypot(*n.T), 1e-9)[:, None]          # to the left
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(np.vstack([mid, mid[:1]]), axis=0).T))]
    many = max(int(round(s[-1] / GAP)), 4)
    at = (np.arange(many) + 0.5) * s[-1] / many
    P = np.stack([np.interp(at, s, np.r_[mid[:, i], mid[0, i]]) for i in (0, 1)], 1)
    Q = np.stack([np.interp((at + 0.5) % s[-1], s, np.r_[mid[:, i], mid[0, i]]) for i in (0, 1)], 1) - P
    return dict(mid=mid, left=mid + HALF * n, right=mid - HALF * n, dash=np.column_stack([P, np.arctan2(Q[:, 1], Q[:, 0]), np.full(many, DASH)]))


def save_mine(mid):
    """Saves a drawn road as "My map 1", "My map 2" ... -> the new Map"""
    folder = MAPS / "mine"
    folder.mkdir(parents=True, exist_ok=True)
    n = max([number(f) for f in folder.glob("my*.npz")], default=0) + 1
    shift = mid.min(0) - HALF - 6.0                                 # so much paper is left beside the road
    file = folder / ("my%02d.npz" % n)
    np.savez(file, size=mid.max(0) - shift + HALF + 6.0, **road(mid - shift))
    known[file] = Map(file, "mine", "My map %d" % n)
    return known[file]


def delete_mine(m):
    """Only own maps can be deleted, and their result with them"""
    if m.group == "mine":
        m.file.unlink(missing_ok=True)
        known.pop(m.file, None)                                     # the next one may get the same number
        write_results({k: v for k, v in results().items() if k != m.key})
