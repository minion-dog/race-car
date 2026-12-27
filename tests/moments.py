"""Moments of a drive that are made up, without pictures: what more than one test file needs.

    driver, board = knows("pink")               a driver that has learned this board without a mistake
    ring = known_ring(sim.Board(1, "pink"))     the same road as place.py keeps it

A made-up moment is not a drive: the simulated drives are in simulations.py. Nothing here is a result of the real car."""

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next five)
import boards
import lane
import place
import race_driver
import sim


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
                          half=[float(np.median(q)) for q in half], wide=wide, z=middle, th=way, k=bend))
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
