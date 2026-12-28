"""How far did the car turn between two pictures? Read from the walls and furniture above the floor: when the car turns, they all move sideways together."""
import math

import cv2
import numpy as np

F, CX = 352.0, 330.0                                                                # zoom and middle column of this camera
TOP, BOTTOM = 40, 176                                                               # picture rows that never show the board
DEG = 0.1                                                                           # one step of the unrolled picture (degrees)
A = np.arange(-40.0, 40.0 + DEG / 2, DEG)
COL = (CX + F * np.tan(np.radians(A) * 0.56) / 0.56).astype(np.float32)            # same lens as lane.py
GAIN = 1.23                                                                         # F is not the zoom of lane.LENS: that alone asks for 1.21. Measured on 23 closed laps of real drives: with 1.265 every one of them had read 3 % too much
PARTS = (-26.0, -13.0), (-6.5, 6.5), (13.0, 26.0)                                   # left, middle and right of the picture (degrees). A thing near the car moves by on its side when the car drives past it, the middle one of three does not follow it
ASIDE = 0.5, 0.25                                                                   # but never further from what the whole picture says than so many degrees, and so much of it: on a bare wall a small part finds nothing
MOST = 14.0                                                                         # more than this between two pictures cannot be (degrees)


class Turned:
    def __init__(self):
        self.last = None

    def rows(self, img):
        g = cv2.cvtColor(img[TOP:BOTTOM], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (640, 8), interpolation=cv2.INTER_AREA)                    # 8 strips
        v = np.repeat(np.arange(8, dtype=np.float32)[:, None], len(COL), 1)
        g = cv2.remap(g, np.repeat(COL[None], 8, 0), v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 3.0, sigmaY=0.01) - cv2.GaussianBlur(g, (0, 0), 25.0, sigmaY=0.01)
        return g / (g.std(1, keepdims=True) + 4.0)

    def see(self, img):
        """radians turned since the last picture (+ = to the left), or None"""
        new, old = self.rows(img), self.last
        self.last = new
        whole = None if old is None else self.shift(new, old, -26.0, 26.0, 0.5)
        if whole is None:
            return None
        parts = [self.shift(new, old, a, b, 0.3) for a, b in PARTS]
        q, most = float(np.median([whole if z is None else z for z in parts])), ASIDE[0] + ASIDE[1] * abs(whole)
        return GAIN * math.radians(min(max(q, whole - most), whole + most))               # things move to the right when the car turns left

    @staticmethod
    def shift(new, old, a, b, least):
        """How far did what lay from a to b in the old picture move (degrees)? None = it is not found again"""
        m, a, b = int(MOST / DEG), int(round((a - A[0]) / DEG)), int(round((b - A[0]) / DEG)) + 1
        r = cv2.matchTemplate(new[:, a - m:b + m], old[:, a:b], cv2.TM_CCORR_NORMED)[0]
        j = int(r.argmax())
        if r[j] < least or j in (0, len(r) - 1):
            return None
        a, b, c = r[j - 1], r[j], r[j + 1]
        return (j + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0) - m) * DEG
