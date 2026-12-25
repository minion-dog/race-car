"""How far did the car turn between two pictures? Read from the walls and furniture above the floor: when the car turns, they all move sideways together."""
import math

import cv2
import numpy as np

F, CX = 352.0, 330.0                                                                # zoom and middle column of this camera
TOP, BOTTOM = 40, 176                                                               # picture rows that never show the board
DEG = 0.1                                                                           # one step of the unrolled picture (degrees)
A = np.arange(-40.0, 40.0 + DEG / 2, DEG)
COL = (CX + F * np.tan(np.radians(A) * 0.56) / 0.56).astype(np.float32)            # same lens as lane.py
GAIN = 1.265                                                                        # measured: in the turning test the room looks the same again after a full circle
MOST = 14.0                                                                         # more than this between two pictures cannot be (degrees)


class Turned:
    def __init__(self):
        self.last, self.sure = None, 0.0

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
        if old is None:
            return None
        m = int(MOST / DEG)
        n = len(A)
        r = cv2.matchTemplate(new, old[:, m:n - m], cv2.TM_CCORR_NORMED)[0]          # old middle part, searched in the new picture
        j = int(r.argmax())
        self.sure = float(r[j])
        if self.sure < 0.5 or j in (0, len(r) - 1):
            return None
        a, b, c = r[j - 1], r[j], r[j + 1]
        sub = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
        return GAIN * math.radians((j + sub - m) * DEG)                                   # things move to the right when the car turns left