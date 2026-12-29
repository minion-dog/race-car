"""Which hand is which: from the points of hand_points.py to the place of the wheel hand (left) and of the stick hand (right).

    eyes = HandEyes(); eyes.see(picture, time)        eyes.found = [wheel hand or None, stick hand or None]

Nothing is learned and no circle has to be filled: a hand is a hand, open or as a fist, wherever it is, and a face is none. Until 29 Dec 2026 this file looked for the colour of the skin and had to learn the
hands and the empty place first. With real hands it saw both of them in only half of the pictures."""
import math
from collections import namedtuple

import cv2
import numpy as np

import hand_points as hp

Place = namedtuple("Place", "x y r points", defaults=(None,))      # the middle of the palm and half its width, in shares of the width of the mirrored picture; points: all 21, the same way
SMALL = 0.018                                            # a hand smaller than this is somebody far behind
NEAR_S, JUMP = 0.6, 0.22                                 # one hand alone is the one that was so near, so short ago. Else its side of the picture counts


class HandEyes:
    def __init__(self):
        self.points = None                               # the two networks are loaded with the first picture: that takes a moment
        self.forget()

    def forget(self):
        self.found, self.old, self.view, self.last, self.state, self.high = [None, None], [None, None], None, None, "LOOK", 9 / 16
        if self.points:
            self.points.forget()

    def see(self, img, t):
        """One picture as the camera gives it, BGR. -> False: it is the same picture again, so nothing new was seen"""
        few = img[::16, ::16].copy()
        if self.last is not None and np.array_equal(few, self.last):
            return False
        self.last, self.view, self.high = few, cv2.flip(img, 1), img.shape[0] / img.shape[1]
        self.points = self.points or hp.HandPoints()
        w, hands = img.shape[1], []
        for q in self.points.look(self.view):
            x, y, r = hp.middle(q.at)
            if r / w > SMALL:
                hands.append(Place(x / w, y / w, r / w, q.at / w))
        self.found = self.whose(sorted(hands, key=lambda q: q.x), t)
        self.old = [(q, t) if q else old for q, old in zip(self.found, self.old)]
        return True

    def whose(self, hands, t):
        """The left one holds the wheel, the right one the stick"""
        if len(hands) != 1:
            return hands or [None, None]
        way = [math.hypot(hands[0].x - q[0].x, hands[0].y - q[0].y) if q and t - q[1] < NEAR_S else 9.0 for q in self.old]
        stick = way[1] < way[0] if min(way) < JUMP else hands[0].x > 0.5
        return [None, hands[0]] if stick else [hands[0], None]