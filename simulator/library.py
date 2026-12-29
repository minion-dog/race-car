"""All past drives of the car: finds them, reads their tables and says what is in them.

drive.csv has one line for every picture of original.mp4. Older programs wrote fewer columns, and a drive can be broken or still being written:
what is missing stays empty (nan), nothing in this file ever fails because of a drive.
  Shelf()         all drives, the newest first. What is in them is found out in the background and kept in drives.json, so the second start is quick
  Drive(folder)   one drive with everything the film page needs: a value for every picture"""
import csv
import json
import math
import os
import re
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEEP = HERE / "drives.json"
FORMAT = 8                       # another number here: drives.json is made anew
RACE_S = 60.0                    # a race is so long
HALF_ROAD, STEP = 4.5, 2.0       # from the middle of the road to its solid lines, and from point to point of a road (cm)
TRAIL_CM = 120.0                 # so much of the way behind the car is shown
TROUBLE = {"WRONG WAY": "WRONG WAY", "NO LINE": "LOST", "BACK": "PULLS BACK", "HOLD": "LOST", "BLIND": "LOST"}      # words of the program -> the warning; the worst first
JOIN_S, SHORT_S, LEAST_S = 0.5, 0.15, 0.8      # trouble with less than this in between is one; a line gone for so short is none; a warning stays for so long


# ---- finding them
def places():
    """Folders in which programs with a folder "Drives" lie: beside this program and in Downloads"""
    return list(dict.fromkeys([HERE.parent, Path.home() / "Downloads"]))


def inside(folder):
    """The folders in a folder; none if there is no such folder"""
    try:
        with os.scandir(folder) as d:
            return [q.path for q in d if q.is_dir()]
    except OSError:
        return []


def find():
    """All folders <program>\\Drives\\Drive_..., the newest first, also those of a folder with the whole program in it: <folder>\\race_car\\Drives. What the Virtual Car saves was never driven by the real car: it stays out"""
    programs = [q for place in places() for q in inside(place) if os.path.basename(q).lower() != "virtual_car"]
    every = [d for q in programs for program in (q, os.path.join(q, "race_car")) for d in inside(os.path.join(program, "Drives")) if os.path.basename(d).startswith("Drive_")]
    return sorted(dict.fromkeys(every), key=os.path.basename, reverse=True)


def stamp(folder):
    """Changes when something is written into the drive"""
    out = []
    for name in ("drive.csv", "original.mp4", "overlay.mp4"):
        try:
            s = os.stat(os.path.join(folder, name))
            out += [s.st_size, int(s.st_mtime)]
        except OSError:
            out += [0, 0]
    return out


def has_film(mark):
    """From the sizes in its stamp: is there a film? (one that was ended at once has a few bytes)"""
    return max(mark[2], mark[4]) > 1000


def names(folder):
    """(program, day as 2026-12-27, time as 05:14) from the names of the folders"""
    folder = Path(folder)
    m = re.search(r"(\d{4})(0[1-9]|1[0-2])([0-3]\d)_([0-2]\d)([0-5]\d)", folder.name)
    program = folder.parent.parent
    program = program.parent if program.name.lower() == "race_car" else program      # inside a folder with the whole program: that one has the version in its name
    return program.name.replace("_", " "), "%s-%s-%s" % m.groups()[:3] if m else "", "%s:%s" % m.groups()[3:] if m else ""


# ---- reading one
def number(q):
    """The number in a field of the table; nan if there is none"""
    try:
        return float(q) if math.isfinite(float(q)) else math.nan
    except (TypeError, ValueError):
        return math.nan


def read_table(folder):
    """{column: list of texts} of drive.csv; {} when there is nothing in it. The last line may be half written: it is left out"""
    try:
        with open(os.path.join(folder, "drive.csv"), newline="", encoding="utf-8-sig", errors="replace") as f:
            head, *rows = list(csv.reader(f)) or [[]]
    except (OSError, csv.Error):
        return {}
    rows = [r for r in rows if len(r) == len(head)]
    return dict(zip(head, map(list, zip(*rows)))) if rows and "time" in head else {}


def filled(q):
    """Holes (nan) get the value before them"""
    good = np.flatnonzero(np.isfinite(q))
    return q if not len(good) else q[good[np.maximum(np.searchsorted(good, np.arange(len(q)), "right") - 1, 0)]]


def runs(mask):
    """[(first, last)] of the pieces where it is true"""
    d = np.flatnonzero(np.diff(np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(d[::2], d[1::2])]


def smooth(z, closed, k=5):
    """A line of points (complex numbers), a little rounder"""
    if len(z) <= 2 * k:
        return z
    wide = np.concatenate([z[-k:], z, z[:k]] if closed else [[z[0]] * k, z, [z[-1]] * k])
    w = np.hanning(k + 2)[1:-1]
    return np.convolve(wide, w / w.sum(), "same")[k:-k]


def with_edges(mid, closed):
    """(middle, [left, right]) as arrays (n, 2): the solid lines lie half a road beside the middle"""
    t = np.roll(mid, -1) - np.roll(mid, 1)
    if not closed:
        t[0], t[-1] = mid[1] - mid[0], mid[-1] - mid[-2]
    n = 1j * t / np.maximum(np.abs(t), 1e-6)
    return points(mid), [points(mid + HALF_ROAD * n), points(mid - HALF_ROAD * n)]


def points(z):
    return np.stack([z.real, z.imag], 1)


class Drive:
    """What the table of one drive says. All arrays have one value for every picture of the film; n = 0: there is no usable table.
    t seconds   v cm/s   steer, gas -1 to 1   word   laps, last, best (of the race)   gear   car (x, y, heading)   warning   race = (first, last) picture of the race or None"""

    def __init__(self, folder):
        self.folder, (self.program, self.day, self.clock) = str(folder), names(folder)
        T = read_table(folder)
        self.n, self.race, self.kind, self.rings, self.pieces, self.troubles, self.lap_ends, self.jumps, self.marks = len(T.get("time", ())), None, "drive", {}, [], [], [], [], []
        if not self.n:
            return
        col = lambda *which: np.array([number(q) for q in next((T[k] for k in which if k in T), [""] * self.n)])
        t = filled(col("time"))
        if not np.isfinite(t).any():
            self.n = 0
            return
        self.t = np.maximum.accumulate(t - t[0])
        self.word = [q.strip() for q in T.get("word", T.get("state", [""] * self.n))]
        self.steer, self.gas = (np.clip((np.nan_to_num(col(k), nan=128.0) - 128) / 127, -1, 1) for k in ("steer_byte", "gas_byte"))
        self.v, self.gear = np.nan_to_num(col("v", "cm_s")), col("gear")
        self.z, self.th = col("x") + 1j * col("y"), np.unwrap(filled(col("heading")))
        self.z = np.where(np.isfinite(self.z), self.z, np.nan)
        self.along, self.beside, self.sure = col("along"), col("beside"), np.fmin(col("quality"), np.nan_to_num(col("sure"), nan=1.0))
        self.astray = np.nan_to_num(col("lost")) > 0                             # the program did not know its place on the road
        more = T.get("more", [""] * self.n)
        if any("known=" in q for q in more):
            self.known = np.array(["known=True" in q for q in more])
        else:                                                                   # the first programs did not say it: they know the road from the first RACE on
            self.known = np.cumsum([q == "RACE" for q in self.word]) > 0
        self._count(np.nan_to_num(col("laps")))
        if np.isfinite(self.z).any():
            self._map(col("map_dashes"))
        self._trouble()
        self.says = list(self.word)                                              # the word on the screen: one that stays for less than 0.3 s would only flicker
        cuts = [0] + [k for k in range(1, self.n) if self.word[k] != self.word[k - 1]] + [self.n]
        for a, b in zip(cuts[1:], cuts[2:]):
            if self.t[b - 1] - self.t[a] < 0.3:
                self.says[a:b] = [self.says[a - 1]] * (b - a)

    def _count(self, way):
        """Laps, lap times and the race, counted like race_car.py does: from the first RACE on; if it knew the road before, from the start. Race Car 1 and 2 counted from the start"""
        words, first = self.word, 0
        if any(w == "MANUAL" for w in words):
            self.kind = "manual"
        elif any(w.startswith("TEST") for w in words):
            self.kind = "test"
        elif "RACE" in words or self.known[0] and "FIND" in words:
            self.kind, old = "race", re.fullmatch(r"Race Car [12]", self.program)
            first = 0 if old or self.known[0] else words.index("RACE")
            last = int(np.searchsorted(self.t, self.t[first] + RACE_S + 0.1)) - 1
            self.race = first, min(max(last, first), self.n - 1)
        elif {"LEARN", "FIND"} & set(words):
            self.kind = "warm-up"
        begin = way[first] if first else 0.0
        self.laps = np.maximum(way - begin, 0.0)
        if self.race:
            self.laps[:first], self.laps[self.race[1] + 1:] = 0.0, self.laps[self.race[1]]
        self.last, self.best, before, best = np.full(self.n, np.nan), np.full(self.n, np.nan), self.t[first], math.inf
        for k in range(1, int(self.laps.max()) + 1 if self.kind in ("race", "manual") else 1):
            i = int(np.argmax(self.laps >= k))                                  # the first picture after the line
            lap, before = float(self.t[i] - before), self.t[i]
            best = min(best, lap)
            self.lap_ends.append((i, lap))
            self.last[i:], self.best[i:] = lap, best

    def _map(self, dashes):
        """Everything in one map. While the program knows its place on the road it has learned, all places lie in the map of that road, and map_dashes is always the number of its dashes.
        In the warm-up lap, and while it is lost, it uses another map: such a piece is turned and moved so that the car goes on where it was"""
        known = np.cumsum(np.diff(self.known.astype(int), prepend=0) == 1) * self.known          # 0, or the how manieth road it has learned
        number_, self.ring = np.where((known > 0) & (dashes >= 20), known * 1000 + np.nan_to_num(dashes).astype(int), 0), np.zeros(self.n, int)
        for q in np.unique(number_[number_ > 0]):
            road = self._round(number_ == q)
            if road is not None:
                self.rings[int(q)] = with_edges(road, True)
                self.ring[number_ == q] = q
        for a, b in runs(self.ring == 0)[::-1]:
            if b + 1 < self.n and np.isfinite(self.z[b] + self.z[b + 1]):
                turn = np.exp(1j * (self.th[b + 1] - self.th[b]))
                self.z[a:b + 1], self.th[a:b + 1] = (self.z[a:b + 1] - self.z[b]) * turn + self.z[b + 1], self.th[a:b + 1] + self.th[b + 1] - self.th[b]
        step = np.nan_to_num(np.abs(np.diff(self.z)), nan=99.0)
        far = step > 5.0 + 1.5 * np.maximum(self.v[1:], self.v[:-1]) * np.diff(self.t)       # it found out that it was somewhere else: no line between the two places
        self.jumps = (np.flatnonzero(far & np.isfinite(np.diff(self.z))) + 1).tolist()
        self.way = np.concatenate([[0.0], np.cumsum(np.where(far, 1e4, step))])
        for a, b in runs(self.ring == 0):
            same = [int(q) for q in (self.ring[min(b + 1, self.n - 1)], self.ring[max(a - 1, 0)]) if q and q // 1000 == known[a]]
            if same:                                                            # lost on a road that it knows: that road stays in the map
                self.ring[a:b + 1] = same[0]
                continue
            m = self.z[a:b + 1] - 1j * self.beside[a:b + 1] * np.exp(1j * self.th[a:b + 1])
            keep = np.flatnonzero(np.isfinite(m) & (np.abs(self.beside[a:b + 1]) < 8) & (self.sure[a:b + 1] > 0.3))
            if len(keep) > 20:
                keep = keep[np.concatenate([[True], np.diff(np.floor(self.way[a + keep] / STEP)) > 0])]      # a point every 2 cm
            if len(keep) > 20:
                self.pieces.append((a, b, *with_edges(smooth(m[keep], False), False), self.way[a + keep]))

    def _round(self, on):
        """The middle of a road that goes round, from the places of the car in all laps of the race: a point every 2 cm of it. None if a piece of it was never driven"""
        m = self.z - 1j * self.beside * np.exp(1j * self.th)
        good = np.flatnonzero(on & np.isfinite(self.along + m) & (np.abs(self.beside) < 8) & (self.sure > 0.3) & [w == "RACE" for w in self.word])
        long = float(np.nanquantile(self.along[on], 0.995))
        if len(good) < 50 or not long > 60:
            return None
        n = int(long / STEP)
        k = np.clip((self.along[good] / long * n).astype(int), 0, n - 1)
        good = good[np.argsort(k, kind="stable")]
        there, first = np.unique(np.sort(k), return_index=True)
        if len(there) < 10 or np.diff(there, append=there[0] + n).max() * STEP > 24:
            return None
        middle = np.array([np.median(q.real) + 1j * np.median(q.imag) for q in np.split(m[good], first[1:])])
        return smooth(np.interp(np.arange(n), there, middle, period=n), True)

    def _trouble(self):
        """[(first, last, warning)]: where the program lost the road, backed up or stood the wrong way round"""
        self.warning, self.warned = [None] * self.n, np.zeros(self.n, int)      # the words, and the picture where that trouble began
        spots = []
        for a, b in runs([w in TROUBLE for w in self.word]):
            if spots and self.t[a] - self.t[spots[-1][1]] < JOIN_S:
                spots[-1][1] = b
            else:
                spots.append([a, b])
        for a, b in spots:
            worst = next(k for k in TROUBLE if k in self.word[a:b + 1])
            if worst in ("HOLD", "BLIND") and self.t[b] - self.t[a] < SHORT_S:
                continue
            until = max(b, int(np.searchsorted(self.t, self.t[a] + LEAST_S)) - 1)
            self.troubles.append((a, b, TROUBLE[worst]))
            self.warning[a:until + 1] = [TROUBLE[worst]] * (min(until, self.n - 1) - a + 1)
            self.warned[a:until + 1] = a

        self.jumps = [] if self.kind == "test" else self.jumps                    # in a turning test the place means nothing
        lost = []                                                                # and for the time bar also where it did not know its place, or where the place jumps
        for a, b in runs(self.astray):
            if lost and self.t[a] - self.t[lost[-1][1]] < JOIN_S:
                lost[-1] = lost[-1][0], b, "LOST"
            else:
                lost.append((a, b, "LOST"))
        self.marks = self.troubles + [q for q in lost if not any(a <= q[1] and q[0] <= b for a, b, _ in self.troubles)] + [(k, k, "PLACE JUMPS") for k in self.jumps]

    # ---- for the film page
    def road(self, i):
        """(middle, [left, right], does it go round) of the road at picture i. In the warm-up lap: the piece near the car"""
        if self.ring[i]:
            return *self.rings[int(self.ring[i])], True
        for a, b, mid, edges, way in self.pieces:
            if a <= i <= b:
                near = slice(*np.searchsorted(way, [self.way[i] - TRAIL_CM, self.way[i] + TRAIL_CM]))
                return mid[near], [q[near] for q in edges], False
        return None, None, False

    def trail(self, i):
        """The way it has just driven"""
        q = self.z[np.searchsorted(self.way, self.way[i] - TRAIL_CM):i + 1]
        return points(q[np.isfinite(q)])

    def start(self):
        """(x, y, heading) of the line where the laps are counted, on the middle of the road; None without a race"""
        if not self.race or not self.rings or not self.ring[self.race[0]]:
            return None
        mid = self.rings[int(self.ring[self.race[0]])][0]
        mid = mid[:, 0] + 1j * mid[:, 1]
        k = int(np.abs(mid - self.z[self.race[0]]).argmin())
        return float(mid[k].real), float(mid[k].imag), float(np.angle(mid[(k + 1) % len(mid)] - mid[k - 1]))

    def shape(self):
        """(points, does it go round): the road of this drive for a small picture of it; without one the way of the car"""
        if self.rings:
            return self.rings[max(self.rings, key=lambda q: int((self.ring == q).sum()))][0], True
        if self.pieces:
            return max((p[2] for p in self.pieces), key=len), False
        z = self.z[np.isfinite(self.z)]
        return points(z[::max(1, len(z) // 160)]), False

    def about(self):
        """What the list needs, small enough for drives.json"""
        out = dict(program=self.program, day=self.day, clock=self.clock, kind=self.kind, pictures=self.n, film=has_film(stamp(self.folder)))
        if self.n:
            shape, closed = self.shape()
            large = len(shape) > 10 and np.ptp(shape, 0).max() > 15                  # cm; a shorter way is no picture of a road
            out.update(seconds=round(float(self.t[-1]), 1), laps=float(self.laps[-1]), learned=bool(self.known[-1]),
                       best=round(min(q[1] for q in self.lap_ends), 2) if self.lap_ends else None,
                       length=round(len(shape) * STEP / 100, 2) if closed else None, map=np.round(shape, 1).tolist() if large else None, closed=closed)
        return out


# ---- all of them
class Shelf:
    """All drives. folders = their paths, the newest first; about[path] = what is in it, or None as long as it has not been read"""

    def __init__(self):
        self.folders, self.about, self.marks, self.busy = [], {}, {}, False
        try:
            q = json.loads(KEEP.read_text(encoding="utf-8"))
            if q["format"] == FORMAT:
                self.about, self.marks = q["about"], q["marks"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.look()

    def look(self):
        """Are there new drives? Quick. What it does not know yet it reads in the background"""
        self.folders = find()
        if not self.busy:
            self.busy = True
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            new = 0
            for f in list(self.folders):
                mark = stamp(f)
                if self.marks.get(f) != mark or f not in self.about:
                    try:
                        self.about[f] = Drive(f).about()
                    except Exception as e:                                      # a table that breaks everything: the drive is still in the list, with its film
                        print("%s: %s" % (f, e), flush=True)
                        program, day, clock = names(f)
                        self.about[f] = dict(program=program, day=day, clock=clock, kind="drive", pictures=0, film=has_film(mark))
                    self.marks[f], new = mark, new + 1
                    if new % 10 == 0:                                           # now and then: if the window is closed early, the next start still knows these
                        self._save()
            if new:
                self._save()
        finally:
            self.busy = False

    def _save(self):
        there, new = set(self.folders), KEEP.with_suffix(".new")
        still = lambda q: {k: v for k, v in q.items() if k in there}            # without the drives that have been deleted
        try:                                                                    # first beside it, then in its place: so it is never half written
            new.write_text(json.dumps(dict(format=FORMAT, about=still(self.about), marks=still(self.marks))), encoding="utf-8")
            os.replace(new, KEEP)
        except (OSError, ValueError):                                           # a folder where nothing may be written: then it reads them again the next time
            pass

    def empty(self, f):
        """Nothing to see: a drive that was ended at once. As long as it has not been read: no"""
        a = self.about.get(f)
        return a is not None and not a["pictures"] and not a["film"]

    def real(self):
        """Those with something to see, the newest first"""
        return [f for f in self.folders if not self.empty(f)]


_shelf = None


def shelf():
    """The one shelf of the program: made once, looked through again every time a page asks for it"""
    global _shelf
    if _shelf is None:
        _shelf = Shelf()
    else:
        _shelf.look()
    return _shelf
