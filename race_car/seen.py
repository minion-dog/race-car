"""Points on the solid lines, from the "walls" mask of eyes.dashes. Pixel positions, middle of the ink."""
import numpy as np

import eyes

CAM_H, FOCAL = 3.2, 352.0
ROWS = np.array([206, 212, 219, 227, 236, 246, 257, 270, 285, 302, 321, 342])
COLS = np.arange(16, 640, 32)
MANY = 300                                                    # so many points are no solid lines but a disturbed picture


def _runs(M):
    d = np.diff(np.pad(M.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    r, a = np.nonzero(d == 1)
    _, b = np.nonzero(d == -1)
    return r, a, b - 1


def line_points(walls, horizon=None, thick=2.0):
    """[(u, v)] where a solid line crosses some fixed rows and columns. thick = widest ink in cm that still counts as a line"""
    horizon = eyes.HORIZON if horizon is None else horizon
    r, a, b = _runs(walls[ROWS])
    v = ROWS[r].astype(np.float32)
    ok = (a > 1) & (b < 638) & ((b - a + 1) < thick * (v - horizon) / CAM_H)
    P = np.stack([(a + b)[ok] / 2.0, v[ok]], 1)
    top = horizon + 14
    c, a, b = _runs(walls[top:, COLS].T)
    a, b = a + top, b + top
    far, near = CAM_H * FOCAL / (np.maximum(a, horizon + 6) - horizon), CAM_H * FOCAL / (b + 1.0 - horizon)
    ok = (a > top + 1) & (b < 357) & (far - near < thick) & (far < 40)
    mid = CAM_H * FOCAL / ((far + near) / 2) + horizon
    P = np.concatenate([P, np.stack([COLS[c][ok].astype(np.float64), mid[ok]], 1)]).astype(np.float32)
    return P if len(P) < MANY else P[:0]
