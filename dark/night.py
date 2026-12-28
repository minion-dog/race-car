"""Night eyes: makes a dark camera picture readable for the race program. An option: only the night start file uses it (see add_night.py).

    night = Night()
    img = night.lift(img)                       every camera picture goes through here before the driver sees it

In normal light the very same picture comes back, so nothing changes. When the floor stays dark for a second, the camera cannot turn itself up any further. Then:
1. the three colours are mixed into one grey picture, the brightest colour counts most. That takes away noise. And the lamps of the car are blue in its own camera,
   while the eyes of the race program look at red and at a mixture with hardly any blue: they would not see that light at all
2. the noise is smoothed, more in a darker picture. More sideways than up and down: a dash far away is wide, but only a few rows high
3. every part is made as bright as a board in normal light, but at most MOST times brighter: what is black stays black, because there is nothing to see
Whether it is dark is decided by green and red alone. Until 28 Dec the brightest of the three colours decided. That day the real car stood in a dark room with its blue lamps on, and the picture stayed dark: the blue light counted as a bright room.
THE REPAIR IS TESTED ONLY WITH DARKENED PICTURES, NOT WITH THE CAR IN THE DARK."""
import cv2
import numpy as np

ON, OFF, WAIT = 75, 95, 29                                      # darker than this for so many pictures in a row: on. Brighter than that for as many: off. In 67 real drives the floor was darker than 80 for at most 18 pictures
FLOOR = 200                                                     # from this row on the picture shows floor
GOAL, MOST = 150.0, 20.0                                        # so bright a board becomes, but no part gets more than so many times brighter
BACK = 1.0                                                      # the camera cuts the darkest shades off. So much is given back: else ink on a dark board is blacker than black, and noise looks like ink
BLIND = 6.0, 9.0                                                # a part of the floor darker than the first number stays black, from the second on it counts fully: below that only noise is left, and noise looks like dashes
DIM, DARK = 50.0, 15.0                                          # from here to there the smoothing grows
FAR = (0.8, 0.4), (3.2, 0.8)                                    # smoothing far away (pixels sideways, up and down), at DIM and at DARK. Tried out on 60 darkened pictures of ten real drives
NEAR = (1.1, 1.1), (3.3, 2.4)                                   # and right before the car
BESIDE = 2, 9                                                   # how high and how wide "beside" is (of 24 rows and 40 columns). Low, because the light of the own lamps ends within a few rows: with 7 rows everything behind it stayed dark
ROWS = np.clip((np.arange(360) - 215) / 70, 0, 1).astype(np.float32)[:, None]             # 0 = far, 1 = near


def level(img):
    """How bright is the floor in every colour? The brightest tenth: that is the board, not the ink"""
    q = np.sort(img[FLOOR::8, ::8].reshape(-1, 3), 0)
    return q[len(q) * 9 // 10].astype(np.float32)


class Night:
    def __init__(self):
        self.on, self.n, self.mix = False, 0, None

    def lift(self, img):
        """The picture for the driver. By day it is img itself, not even a copy"""
        now = level(img)
        best = float(max(now[1], now[2]))                       # green and red: the blue lamps of the car light the floor in every room, and the eyes of the race program hardly look at blue
        self.n = self.n + 1 if (best > OFF if self.on else best < ON) else 0
        if self.n >= WAIT:
            self.on, self.n = not self.on, 0
        return self.brighter(img, now) if self.on else img

    def brighter(self, img, now):
        now = now + BACK
        mix = now * now.max() / (now @ now)                     # a colour with more light says more: it counts more
        self.mix = mix if self.mix is None else self.mix + 0.1 * (mix - self.mix)                   # slowly: the picture must not flicker
        q = cv2.transform(img.astype(np.float32), np.float32([[*self.mix, BACK * self.mix.sum()]]))
        k = min(max((DIM - float(now.max())) / (DIM - DARK), 0.0), 1.0)
        far, near = (cv2.GaussianBlur(q, (0, 0), a[0] + k * (b[0] - a[0]), sigmaY=a[1] + k * (b[1] - a[1])) for a, b in (FAR, NEAR))
        q = far + (near - far) * ROWS
        small = cv2.resize(q, (40, 24), interpolation=cv2.INTER_AREA)
        board = cv2.GaussianBlur(cv2.dilate(small, np.ones(BESIDE, np.uint8)), (0, 0), 3.0, sigmaY=0.7)      # the brightest thing beside every place: the board without its ink
        gain = GOAL / np.maximum(board, GOAL / MOST) * np.clip((board - BLIND[0]) / (BLIND[1] - BLIND[0]), 0, 1)
        gain = cv2.resize(gain, (640, 360), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(cv2.multiply(q, gain, dtype=cv2.CV_8U), cv2.COLOR_GRAY2BGR)
