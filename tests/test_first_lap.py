"""Has the car come round? (TC-LAP): survey.py, how it recognises the start of its first lap, and the map that comes out of that lap. Unit tests, no camera, no window.

On 27 Dec the real car needed 2.6 laps on the pink board until it knew its road. In the tight bends no dash is in the picture, and there it judged its turning up to 15 % wrong.
After one lap it believed to be 35 cm away from where it really was. It laid the last 65 cm of road as one stiff piece on what it had seen at the start: with such a bend inside that never fits.
Now it goes back along both laps piece by piece.

The car of this file drives along the dashes of a made-up board, once round and a bit further. What it sees is worked out from the true board. In the tight bends it sees nothing at all
and measures its turning wrongly, so after a lap it is as lost as the real one was.

Run only this file:  python -m unittest discover -s tests -p test_first_lap.py -v
"""

import copy
import functools
import math
import unittest
from typing import NamedTuple

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next three)
import lane
import sim
import survey

# =====================================================================
# CONSTANTS
# =====================================================================

# seed, shape, against the clock?, bends tighter than this (1/cm): no dash in the picture, share by which the car believes to turn more than it does there (on the real pink board up to 0.15).
# The free shape is the shortest road, 237 cm. With no dash from 0.03 on it cannot be sure there within 1.3 laps, and drives on until it is
BOARDS = {"L": (5601, "L", False, 0.03, 0.12), "bean": (5602, "bean", False, 0.03, 0.12), "S, against the clock": (5603, "S", True, 0.03, 0.12), "free shape": (5604, "free", False, 0.04, 0.12)}
# made-up roads with two places that look alike: here the ways of Race Car 10 believed a wrong place, half a meter or one dash beside the right one
TRAPS = {"bean, half a meter": (5612, "bean", False, 0.04, 0.12), "L, half a meter": (5628, "L", False, 0.04, 0.12), "free shape, one dash": (5604, "free", False, 0.03, 0.12)}
PICTURE_CM = 1.0                    # so far the car drives from one picture to the next
LAPS = 1.3                          # so far it drives at most
RATE = 30                           # pictures a second
LOOK, FIRST_LOOK = 10, 0.7          # the program looks for the start in every tenth picture, and not before the car has turned round far enough
SEEN_CM, LINE_CM = 22.0, 16.0       # dashes and points of the solid lines are seen up to so far away
WIDE, HIGH = 640, 360               # the picture (pixels)
SAME_CM = 1.5                       # two places on the board that are nearer to each other than this are the same dash
LATE = 1.25                         # after so many laps it must have noticed
MAP_CM = 1.2                        # so exact the map must be, after turning, moving and scaling it (root mean square)

# =====================================================================
# PUBLIC
# =====================================================================


class ComeRoundTest(unittest.TestCase):
    """The car has judged its tight bends wrongly and recognises the start of its lap all the same (R3)."""

    def test_tc_lap_1_really_lost(self) -> None:
        """TC-LAP-1: these drives are hard like the real one: after one lap the car believes to be 8 to 40 cm away from where it is, and looks more than 0.25 rad (14 degrees) past its true direction."""
        for name in BOARDS:
            with self.subTest(name):
                cm, rad = drive(name).lost
                self.assertGreater(cm, 8.0)
                self.assertGreater(rad, 0.25)

    def test_tc_lap_2_notices_it_in_time(self) -> None:
        """TC-LAP-2: it notices that it has come round, not later than a quarter of a lap after the start."""
        for name in BOARDS:
            with self.subTest(name):
                self.assertIsNotNone(drive(name).same, "it never noticed")
                self.assertLess(drive(name).laps, LATE)

    def test_tc_lap_3_never_too_early(self) -> None:
        """TC-LAP-3: before the lap is over it never believes that it has come round, although pieces of a road look like others."""
        for name in BOARDS:
            with self.subTest(name):
                self.assertGreater(drive(name).laps, 1.0)

    def test_tc_lap_4_the_same_dashes(self) -> None:
        """TC-LAP-4: every dash that it recognises really is the one that it saw a lap ago, not its neighbour."""
        for name in BOARDS:
            with self.subTest(name):
                run = drive(name)
                self.assertGreaterEqual(len(run.same or []), 5)
                self.assertLess(beside(run, run.then, run.same), SAME_CM)

    def test_tc_lap_7_two_places_look_alike(self) -> None:
        """TC-LAP-7: on these roads the older ways alone were sure of a wrong place. Now they only count where going back along both laps says the same: it recognises the right place or drives on, but never believes the wrong one."""
        for name in TRAPS:
            with self.subTest(name):
                run = drive(name)
                self.assertGreater(run.trapped, SAME_CM, "no trap: the older ways are right here too")
                if run.same:
                    self.assertGreater(run.laps, 1.0)
                    self.assertLess(beside(run, run.then, run.same), SAME_CM)


class MapTest(unittest.TestCase):
    """The map from that one lap (R3)."""

    def test_tc_lap_5_both_laps_on_each_other(self) -> None:
        """TC-LAP-5: before anything else the way of the car is bent so that the recognised dashes lie on each other. Before 27 Dec they began up to 40 cm apart."""
        for name in BOARDS:
            with self.subTest(name):
                run = drive(name)
                believed = np.array(run.then.pose)
                self.assertGreater(gaps(run, believed).max(), 10.0)
                self.assertLess(gaps(run, run.then.bent_round(believed, run.same, np.array(run.then.how))).max(), 1.0)

    def test_tc_lap_6_map_is_right(self) -> None:
        """TC-LAP-6: the way of the car on the map lies on the true board, although every tight bend was measured wrongly."""
        for name in BOARDS:
            with self.subTest(name):
                self.assertLess(map_error(drive(name)), MAP_CM)

# =====================================================================
# HELPERS
# =====================================================================


@functools.lru_cache(maxsize=None)
def board(name: str) -> sim.Board:
    """Makes one of the boards."""
    seed, shape, reverse = (BOARDS | TRAPS)[name][:3]
    return sim.Board(seed, shape, reverse=reverse)


@functools.lru_cache(maxsize=None)
def true_way(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the true places of the rear axle in every picture (cm, complex), the true directions (rad) and in which pictures the car sees nothing."""
    road = board(name)
    mid = road.mid[:, 0] + 1j * road.mid[:, 1]
    way = np.unwrap(road.way)
    whole = 2 * math.pi * round((way[-1] - way[0]) / (2 * math.pi))
    at = np.arange(int(LAPS * road.lap / PICTURE_CM)) * PICTURE_CM / road.step
    i, lap = at.astype(int) % road.n, at // road.n
    turned = np.roll(way, -4) - way + whole * (np.arange(road.n) >= road.n - 4)
    return mid[i], way[i] + whole * lap, np.abs(turned[i]) / (4 * road.step) > (BOARDS | TRAPS)[name][3]


class Drive(NamedTuple):
    """One drive along the dashes, a lap and a bit more."""

    seen: survey.Survey             # what the car believes at the end
    places: np.ndarray              # where its rear axle really was in every picture (cm, complex)
    ways: np.ndarray                # its true direction in every picture (rad)
    lost: tuple[float, float]       # how far it is from where it believes to be when it stands at the start again (cm), and by how much its direction is wrong (rad)
    laps: float                     # after so many laps it noticed for the first time that it has come round. LAPS = never
    same: list | None               # the dashes that it recognised then: (of now, of a lap ago)
    then: survey.Survey | None      # what it believed at that moment
    trapped: float                  # how far beside the right dashes the ways of Race Car 10 alone would have been, at the worst (cm)


@functools.lru_cache(maxsize=None)
def drive(name: str) -> Drive:
    """Drives along the dashes and looks for the start in every tenth picture, as the program does."""
    road = board(name)
    places, ways, blind = true_way(name)
    dashes = road.dash[:, 0] + 1j * road.dash[:, 1]
    lines = np.concatenate([edge[::2, 0] + 1j * edge[::2, 1] for edge in (road.left, road.right)])
    wrong = (BOARDS | TRAPS)[name][4]
    seen, laps, same, then, lost, trapped = survey.Survey(), LAPS, None, None, (0.0, 0.0), 0.0
    for k, (place, way) in enumerate(zip(places, ways)):
        cm = abs(place - places[k - 1]) if k else 0.0
        turn = way - ways[k - 1] if k else 0.0
        if blind[k]:
            marks, points, turn = [], [], turn * (1 + wrong)
        else:
            marks = [(*q, 1.0, 3.0, 0.5) for q in in_picture(dashes, place, way, SEEN_CM)]
            points = in_picture(lines, place, way, LINE_CM)
        seen.add(k / RATE, cm, turn, marks, points, not blind[k])
        if k == int(road.lap / PICTURE_CM):
            (x0, y0, th0), (x, y, th) = seen.pose[0], seen.pose[-1]
            lost = abs((complex(x, y) - complex(x0, y0)) * np.exp(1j * (ways[0] - th0)) - (place - places[0])), abs((th - th0) - (way - ways[0]))
        if k % LOOK == 0 and same is None and k * PICTURE_CM > FIRST_LOOK * road.lap:
            now = seen.light()
            same = now.round()
            if same:
                laps, then = k * PICTURE_CM / road.lap, copy.deepcopy(seen)
            if name in TRAPS and now.far_enough():
                before = now.by_edges() or now.by_dashes()
                if before:
                    trapped = max(trapped, beside(Drive(seen, places, ways, lost, laps, same, then, trapped), seen, before))
    return Drive(seen, places, ways, lost, laps, same, then, trapped)


def in_picture(points: np.ndarray, place: complex, way: float, far: float) -> list[tuple[float, float]]:
    """Returns the column and row of all these points of the board that the camera sees from there, up to so far away."""
    ahead = (points - place) * np.exp(-1j * way) - lane.AHEAD
    ahead = ahead[(ahead.real > 4.0) & (np.abs(ahead) < far)]
    column, row = lane.picture(ahead.real, ahead.imag)
    inside = (column > 5) & (column < WIDE - 5) & (row < HIGH - 5)
    return list(zip(column[inside].tolist(), row[inside].tolist()))


def from_car(seen: survey.Survey, dash: int) -> tuple[int, complex]:
    """Returns the picture in which a dash was seen from nearest, and where it lay then: cm ahead of the rear axle + 1j cm to the left."""
    k = int(seen.near[dash, 1])
    x, y, way = seen.pose[k]
    return k, (complex(*seen.L[dash]) - complex(x, y)) * np.exp(-1j * way)


def on_board(run: Drive, seen: survey.Survey, dash: int) -> complex:
    """Returns where a dash of the survey really lies on the board (cm)."""
    k, there = from_car(seen, dash)
    return run.places[k] + there * np.exp(1j * run.ways[k])


def beside(run: Drive, seen: survey.Survey, same: list) -> float:
    """Returns how far apart on the board two dashes lie at the most that were taken for the same one (cm)."""
    return max(abs(on_board(run, seen, a) - on_board(run, seen, b)) for a, b in same)


def gaps(run: Drive, places: np.ndarray) -> np.ndarray:
    """Returns how far the recognised dashes lie apart if the car was at these places: x, y, direction in every picture (cm)."""
    def lies(dash: int) -> complex:
        """Returns where the dash lies then."""
        k, there = from_car(run.then, dash)
        return complex(*places[k, :2]) + there * np.exp(1j * places[k, 2])
    return np.array([abs(lies(a) - lies(b)) for a, b in run.same])


def map_error(run: Drive) -> float:
    """Works out the map from the first lap. Returns how far the way of the car on it is from the true one: root mean square, after it was turned, moved and scaled onto the board (cm)."""
    seen = copy.deepcopy(run.then)                                  # fit() changes it
    for _ in seen.fit(list(run.same)):
        pass
    begin = round(seen.t[0] * RATE)                                 # what was seen long before the lap began is forgotten
    a = seen.P[:, 0] + 1j * seen.P[:, 1]
    b = run.places[begin:begin + len(a)]
    a, b = a - a.mean(), b - b.mean()
    scale = (np.conj(a) @ b) / (np.conj(a) @ a)
    return float(np.sqrt((np.abs(scale * a - b) ** 2).mean()))


if __name__ == "__main__":
    unittest.main()
