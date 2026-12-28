"""Moments of a drive that are made up, without pictures: what more than one test file needs.

    driver, board = knows("pink")               a driver that has learned this board without a mistake
    ring = known_ring(sim.Board(1, "pink"))     the same road as place.py keeps it
    remembers(lane, dashes, along, 10.0)        the memory of a car in its first lap: it has seen these dashes
    x, y, way = half_circle(8.0)                a road with a tight turn

A made-up moment is not a drive: the simulated drives are in simulations.py. Nothing here is a result of the real car."""

import math

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next five)
import boards
import lane
import place
import race_driver
import sim

# =====================================================================
# CONSTANTS
# =====================================================================

GAP_CM, HALF_CM = 4.5, 6.0          # from the middle of one dash to the next, and from the dashes to the solid lines (cm)
STEP_CM = 0.1                       # the made-up roads have a point every so many cm
BEFORE_CM, AFTER_CM = 45.0, 25.0    # straight road before and behind the turn (cm)

# =====================================================================
# A ROAD THAT IT HAS LEARNED
# =====================================================================


def knows(name: str) -> tuple[race_driver.RaceDriver, sim.Board]:
    """Returns a driver that has learned this board without a mistake, and the board."""
    board = sim.Board(1, name)
    dashes, size, (middle, way, bend, *half) = learned(board)
    cells = (np.arange(board.n) * board.step / lane.WIDE_STEP).astype(int)
    driver = race_driver.RaceDriver(auto=True)
    wide = np.zeros((2, driver.lane.wide.shape[1], 2))
    for side in (0, 1):
        for cell in np.unique(cells):
            wide[side, cell] = np.median(half[side][cells == cell]), 40.0
    driver.lane.know(dict(q=dashes, size=size, S=board.lap, ghost=np.zeros(len(size), bool), gap=float(np.median(np.diff(size))),
                          half=[float(np.median(q)) for q in half], open=[None, None], wide=wide, z=middle, th=way, k=bend))
    return driver, board


def known_ring(board: sim.Board) -> place.Ring:
    """Returns the road of this board as place.py keeps it, learned without a mistake."""
    dashes, size, (middle, _, _, left, right) = learned(board)
    return place.Ring(dashes, size, board.lap, middle, left, right)


def learned(board: sim.Board) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """A learned map begins at its last dash. Returns the dashes (complex, cm), how far along the road each of them lies (cm), and for every point of the middle line: the point (complex, cm), the direction
    of the road, its bend (1/cm), and the room to the left and to the right line (cm)."""
    middle, dashes = (q[:, 0] + 1j * q[:, 1] for q in (board.mid, board.dash))
    at = np.sort(np.abs(dashes[:, None] - middle).argmin(1))
    lines = [np.roll(q, -at[-1]) for q in (middle, np.unwrap(board.way), boards.bend(board.mid), board.half_left, board.half_right)]
    size = np.sort(np.r_[(at[:-1] - at[-1]) % board.n, board.n]) * board.step
    return lines[0][(size / board.step).round().astype(int) % board.n], size, lines


# =====================================================================
# THE FIRST LAP
# =====================================================================


def remembers(own: lane.Lane, dashes: np.ndarray, along: np.ndarray, at: float) -> None:
    """This car has surely seen these dashes (x and y of each, cm), one after the other, each so far along the road (cm). It is itself `at` cm along the road."""
    n, own.p, own.s = len(dashes), np.array(dashes, float), np.array(along, float)
    own.L, own.n, own.hit, own.sure, own.miss = np.tile(np.eye(2) * 6.0, (n, 1, 1)), np.full(n, 9), np.ones(n), np.full(n, 9), np.zeros(n, int)
    own.gap, own.half, own.quality, own.at = GAP_CM, [HALF_CM, HALF_CM], 1.0, at


def half_circle(radius: float, side: int = -1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the middle of a road that is straight, turns by half a circle and is straight again: x, y (cm) and the direction, a point every STEP_CM. side: 1 = to the left, -1 = to the right."""
    bend = np.r_[np.zeros(int(BEFORE_CM / STEP_CM)), np.full(int(math.pi * radius / STEP_CM), side / radius), np.zeros(int(AFTER_CM / STEP_CM))]
    way = np.cumsum(bend) * STEP_CM
    return np.cumsum(np.cos(way)) * STEP_CM, np.cumsum(np.sin(way)) * STEP_CM, way


def dashes_of(x: np.ndarray, y: np.ndarray, along: np.ndarray) -> np.ndarray:
    """Returns the places so many cm along such a road, x and y of each (cm)."""
    return np.stack([np.interp(along / STEP_CM, np.arange(len(x)), q) for q in (x, y)], 1)
