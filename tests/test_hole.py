"""A piece of the road that nobody has seen (TC-HOL): road.py, unseen(), and race_driver.py, close_lap(). Unit tests, no camera, no window.

On 27 Dec the real car (Race Car 11, drive 032021) ran out of a sharp turn of the pink board in its warm-up lap and was pulled back. It never saw 30 cm of the road there. The lap was closed all the same,
the piece was guessed, up to 13.5 cm wrong, and in the race the car crossed a line there again and again. Since Race Car 12 such a road is not believed: the warm-up goes on until the car has seen the piece.

The car of this file drives along the dashes of a made-up board, as in test_first_lap.py. What it sees is worked out from the true board. On one piece of the road there is nothing to see.

Run only this file:  python -m unittest discover -s tests -p test_hole.py -v
"""

import collections
import copy
import functools
import unittest
from typing import NamedTuple

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next four)
import lane
import race_driver
import sim
import survey
from test_first_lap import LINE_CM, RATE, SEEN_CM, in_picture

# =====================================================================
# CONSTANTS
# =====================================================================

BOARDS = {"L": (5601, "L"), "oval": (5702, "oval")}
HOLE_CM = 32.0                      # so long is the piece that nobody sees, as in drive 032021
HOLE_AT = 0.45                      # and there it begins (share of the lap)
SHORTEST, LONGEST = 0.7, 1.35       # so much of it the program must find: the dash before it and the one behind it are seen, and dashes lie up to 9 cm apart
END_CM = 8.0                        # so exactly it must know where the piece ends
FIRST, SECOND = 1.0, 1.9            # laps: the warm-up lap is over; in the second one the car has seen the piece as well
MORE_LAPS, LOOK = 0.5, 10           # so much further it drives until it notices that it has come round (laps). It looks in every tenth picture
NEVER = 3.0                         # it is never refused for ever: after so many laps at the latest the race begins, also when the piece was never seen

# =====================================================================
# PUBLIC
# =====================================================================


class UnseenTest(unittest.TestCase):
    """What does the program know about a piece of road that it has not seen?"""

    def test_tc_hol_1_finds_the_piece(self) -> None:
        """TC-HOL-1: on 32 cm of the road there was no dash and no line in any picture: the program finds this piece, how long it is and where it ends."""
        for name in BOARDS:
            with self.subTest(name):
                run = learned(name, HOLE_CM, FIRST)
                (length, end), scale = run.answer["hole"], run.answer["road"]["S"] / run.lap
                self.assertGreater(length / scale, SHORTEST * HOLE_CM)
                self.assertLess(length / scale, LONGEST * HOLE_CM)
                off = (run.at(end) - HOLE_AT * run.lap - HOLE_CM + run.lap / 2) % run.lap - run.lap / 2
                self.assertLess(abs(off), END_CM, "cm beside the true end of the piece")

    def test_tc_hol_2_normal_gaps(self) -> None:
        """TC-HOL-2: everything was seen. The gaps between the dashes are no hole, on no board: the road is accepted after the first lap."""
        for name in BOARDS:
            with self.subTest(name):
                driver, run = closed(name, 0.0, FIRST)
                self.assertLess(run.answer["hole"][0], race_driver.HOLE_CM)
                self.assertEqual(1, driver.roads, "the road was refused")


class RefusedTest(unittest.TestCase):
    """The lap is over and the road is closed, but a piece of it was never seen (R3)."""

    def test_tc_hol_3_warm_up_goes_on(self) -> None:
        """TC-HOL-3: the road is refused: no race on it. The car goes on with the warm-up and looks at it again when it has come past that piece, not before and not much later."""
        for name in BOARDS:
            with self.subTest(name):
                driver, run = closed(name, HOLE_CM, FIRST)
                self.assertEqual(0, driver.roads, "it races on a road with a piece that it has only guessed")
                self.assertIsNone(driver.place)
                self.assertIsNone(driver.lane.track)
                to_go = (run.answer["hole"][1] - run.at_end) % run.answer["road"]["S"]              # from where it is to the end of the piece
                self.assertGreater(driver.look_cm - driver.cm, to_go)
                self.assertLess(driver.look_cm - driver.cm, to_go + 15.0)

    def test_tc_hol_4_seen_at_last(self) -> None:
        """TC-HOL-4: in the second lap the car sees the piece that was missing: now the road is accepted."""
        for name in BOARDS:
            with self.subTest(name):
                driver, _ = closed(name, HOLE_CM, SECOND, seen_later=True)
                self.assertEqual(1, driver.roads, "it saw everything, and the road is refused all the same")

    def test_tc_hol_5_not_for_ever(self) -> None:
        """TC-HOL-5: the piece is never seen, for example because light shines on it. Then the car must not go on with the warm-up for ever: after three laps at the latest it races with what it has."""
        for name in BOARDS:
            with self.subTest(name):
                driver, _ = closed(name, HOLE_CM, NEVER)
                self.assertEqual(1, driver.roads, "it would never race here")


# =====================================================================
# HELPERS
# =====================================================================


class Run(NamedTuple):
    """One warm-up lap and the road that came out of it."""

    seen: survey.Survey
    answer: dict                    # what whole_road() returned
    lap: float                      # the length of the true road (cm)
    begin: float                    # and where on it the car was when its map began (cm)
    pose: tuple                     # where it believes to be at the end

    def at(self, cm: float) -> float:
        """Returns the true place on the road (cm) that belongs to a place on the map: through the car, which was near it once."""
        z = self.answer["road"]["z"]
        there = z[int(cm / self.answer["road"]["S"] * len(z)) % len(z)]
        P = self.answer["went"][1]
        k = int(np.abs(P[:, 0] + 1j * P[:, 1] - there).argmin())
        return (self.begin + k) % self.lap                          # the car has driven 1 cm from one picture to the next

    @property
    def at_end(self) -> float:
        """Returns where on the map the car is at the end (cm)."""
        z = self.answer["road"]["z"]
        return float(np.abs(z - complex(*self.answer["end"][:2])).argmin()) * self.answer["road"]["S"] / len(z)


@functools.lru_cache(maxsize=None)
def driven(name: str, hole: float, laps: float, seen_later: bool = False) -> tuple[survey.Survey, list, float]:
    """Drives along the dashes, a picture every cm, so many laps and then on until it notices that it has come round. On `hole` cm nothing of the road is ever seen, with seen_later only in the first lap.

    Returns what the car believes, the dashes that it has recognised, and the length of the lap.
    """
    board = sim.Board(*BOARDS[name])
    mid, way = board.mid[:, 0] + 1j * board.mid[:, 1], np.unwrap(board.way)
    whole = way[-1] - way[0] + np.angle(np.exp(1j * (way[0] - way[-1])))
    dashes = board.dash[:, 0] + 1j * board.dash[:, 1]
    lines = np.concatenate([edge[::2, 0] + 1j * edge[::2, 1] for edge in (board.left, board.right)])

    def there(points: np.ndarray) -> np.ndarray:
        """Returns the points that do not lie on the hidden piece of the road."""
        at = np.abs(points[:, None] - mid).argmin(1) * board.step
        return points[(at - HOLE_AT * board.lap) % board.lap >= hole]
    shown = there(dashes), there(lines)
    seen, before = survey.Survey(), None
    for k in range(int((laps + MORE_LAPS) * board.lap)):
        i, lap = int(k / board.step) % board.n, int(k / board.step) // board.n
        place, turned = mid[i], way[i] + whole * lap
        marks, points = (dashes, lines) if seen_later and k > board.lap else shown
        marks = [(*q, 1.0, 3.0, 0.5) for q in in_picture(marks, place, turned, SEEN_CM)]
        seen.add(k / RATE, abs(place - before[0]) if before else 0.0, turned - before[1] if before else 0.0, marks, in_picture(points, place, turned, LINE_CM), True)
        before = place, turned
        if k >= laps * board.lap and k % LOOK == 0 and (same := seen.light().round()):
            return seen, same, board.lap
    raise ValueError("it never noticed that it has come round")


@functools.lru_cache(maxsize=None)
def learned(name: str, hole: float, laps: float, seen_later: bool = False) -> Run:
    """Works out the road of such a drive as the program does it."""
    seen, same, lap = driven(name, hole, laps, seen_later)
    work = race_driver.whole_road(list(lane.LENS), copy.deepcopy(seen), same)
    while True:
        try:
            next(work)
        except StopIteration as end:
            answer = end.value
            break
    return Run(seen, answer, lap, len(seen.t) - len(answer["went"][0]), answer["end"])


def closed(name: str, hole: float, laps: float, seen_later: bool = False) -> tuple[race_driver.RaceDriver, Run]:
    """Returns the driver after it has worked out this road and decided what to do with it."""
    run = learned(name, hole, laps, seen_later)
    driver = race_driver.RaceDriver(auto=True)
    driver.survey, driver.cm, driver.film = copy.deepcopy(run.seen), float(len(run.seen.t)), collections.deque()          # film: what the camera saw while the other process computed. Here nothing

    def calculate(*_):
        """The other process has the answer at once."""
        yield
        return copy.deepcopy(run.answer), None
    driver.calculate = calculate
    for _ in driver.close_lap([], copy.deepcopy(driver.lane.car)):
        pass
    return driver, run


if __name__ == "__main__":
    unittest.main()
