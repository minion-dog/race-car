"""Makes a camera picture as dark as if the light in the room had been turned down, only for tests.

    room = DarkRoom(30)                         the board, now about 165 bright, is only 30 bright: the camera cannot turn itself up any further
    room = DarkRoom(4, own=60)                  a nearly black room, but the blue light of the car itself makes the board right before it 60 bright
    dark = room.picture(img)

Measured in the films of the real car (28 Dec 2026), while something covered its lens: how strong the noise is at which brightness, how big its spots are,
that the darkest shades are cut off. And where the car's own blue light falls: more on the left, nothing of it is left from about 26 cm on.
Nobody has driven this car in the dark yet: a real dark room can look different."""
import cv2
import numpy as np

BRIGHT = np.array([0, 2, 6, 11, 18, 28, 47, 255], np.float32)
NOISE = np.array([0.15, 0.41, 0.87, 1.06, 1.52, 1.70, 1.73, 1.73], np.float32)              # noise within one picture at full gain
SPOT, BLACK = 1.3, 2.0                                          # size of the spots of the noise (pixels); so much is cut off at the dark end
SQUEEZE = [cv2.IMWRITE_JPEG_QUALITY, 50]
GAMMA = 2.2                                                     # twice the light makes a picture only 1.37 times brighter


def own_light():
    """Where the car's own light falls on the floor: 1 = brightest place"""
    v, u = np.mgrid[0:360, 0:640].astype(np.float32)
    q = np.clip((v - 230) / 125, 0, 1) ** 1.5 * (np.exp(-((u - 60) / 170) ** 2) + 0.35 * np.exp(-((u - 330) / 130) ** 2) + 0.3 * np.exp(-((u - 600) / 120) ** 2))
    return q / q.max()


def level(img):
    """How bright the board is: the brightest tenth of the floor"""
    return float(np.percentile(img[200::4, ::4].max(2), 90))


class DarkRoom:
    def __init__(self, bright, own=0.0, times=1.0, of=None, seed=1):
        """bright: so bright the board shall be. own: so bright the car's own light alone makes it at its best place, in blue. times: noise so many times stronger than measured.
        of: how bright the board is without this (None = looked up in the first picture)"""
        self.bright, self.own, self.of, self.rng, self.much = bright, own, of, np.random.default_rng(seed), None
        spots = [cv2.GaussianBlur(self.rng.normal(0, 1, (360, 640, 3)).astype(np.float32), (0, 0), SPOT) for _ in range(6)]
        self.spots = [q / q.std() for q in spots]
        self.loud = np.interp(np.arange(256), BRIGHT, NOISE * times).astype(np.float32)

    def picture(self, img):
        if self.much is None:                                   # every place gets so many times less light: that is one number for its brightness too
            of = self.of or level(img)
            light = np.full((360, 640, 3), (self.bright / of) ** GAMMA, np.float32)
            light[..., 0] += own_light() * (self.own / of) ** GAMMA
            self.much = light ** (1 / GAMMA)
        v = cv2.multiply(img, self.much, dtype=cv2.CV_32F)
        spots = self.spots[int(self.rng.integers(6))]
        spots = spots[::int(self.rng.choice((-1, 1))), ::int(self.rng.choice((-1, 1)))]
        v = v - BLACK + spots * cv2.LUT(np.uint8(np.minimum(v, 255)), self.loud)
        return cv2.imdecode(cv2.imencode(".jpg", np.uint8(np.clip(v + 0.5, 0, 255)), SQUEEZE)[1], 1)
