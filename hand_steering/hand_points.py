"""Finds up to two hands in a picture, with 21 points on each: wrist, knuckles, finger tips. Open hand or fist, any background, nothing has to be learned first.

    points = HandPoints(); hands = points.look(picture)          [Hand(at, sure), ...], at = 21 x 2 pixels

Two small trained networks do it (folder models, from OpenCV's collection "opencv_zoo", Apache licence 2.0, made by Google for MediaPipe). OpenCV itself runs them, nothing has to be installed and nothing is
sent anywhere. The first one finds palms in the whole picture, the second one puts the points on one hand. A hand that was there in the last picture needs only the second one: it is looked for around its old points."""
import math
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"
PALM, POINTS = "palm_detection_mediapipe_2023feb.onnx", "handpose_estimation_mediapipe_2023feb.onnx"
Hand = namedtuple("Hand", "at sure")
WRIST, MIDDLE = 0, 9                                     # numbers of points: the wrist and the knuckle of the middle finger
KNUCKLES = 5, 9, 13, 17                                  # where the fingers begin: these hardly move when the hand opens and closes
LONG, WIDE = 1.2, 0.95                                   # a palm from the wrist to the knuckles, and across the knuckles, in widths of a fist (8 cm)
PALM_SURE, HAND_SURE, KEEP_SURE = 0.3, 0.6, 0.4          # so sure must the first network be, the second one for a new hand, and the second one for a hand that was there already
SAME = 0.6                                               # two hands closer than this share of their size are the same hand


def anchors():
    """The middles of the 2016 places the first network speaks about, in shares of its picture"""
    out = [np.stack(np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n), -1).reshape(-1, 2).repeat(k, 0) for n, k in ((24, 2), (12, 6))]
    return np.concatenate(out).astype(np.float32)


def middle(at):
    """The middle of the palm and its size (pixels): x, y, half its width. Taken from the length AND the width of the palm, so it stays the same when the hand is tilted"""
    x, y = (at[WRIST] + at[list(KNUCKLES)].mean(0)) / 2
    long, wide = math.dist(at[WRIST], at[MIDDLE]), math.dist(at[KNUCKLES[0]], at[KNUCKLES[-1]])
    return float(x), float(y), float(max(long / LONG, wide / WIDE) / 2)

class HandPoints:
    def __init__(self, folder=MODELS):
        # Read as bytes: OpenCV cannot open a file in a folder with a Hebrew name
        self.palm, self.points = (cv2.dnn.readNetFromONNX(np.fromfile(str(Path(folder) / name), np.uint8)) for name in (PALM, POINTS))
        self.names = [net.getUnconnectedOutLayersNames() for net in (self.palm, self.points)]
        self.anchors, self.last = anchors(), []

    def forget(self):
        self.last = []

    def look(self, img):
        """img: BGR"""
        hands = []
        for old in self.last:
            self.add(hands, self.fit(img, self.around(old.at), KEEP_SURE))
        if len(hands) < 2:
            for square in self.palms(img):
                x, y, size = square[0], square[1], square[2] / 5.2
                if len(hands) < 2 and not any(math.hypot(q[0] - x, q[1] - y) < 1.6 * size for q in (middle(h.at) for h in hands)):
                    self.add(hands, self.fit(img, square, HAND_SURE))
        self.last = hands
        return hands

    @staticmethod
    def add(hands, new):
        if new is None:
            return
        x, y, r = middle(new.at)
        for h in hands:
            x0, y0, r0 = middle(h.at)
            if math.hypot(x - x0, y - y0) < 2 * SAME * max(r, r0):
                return
        hands.append(new)

    @staticmethod
    def around(at):
        """The square in which a hand is looked for that had these points: x, y, side, angle"""
        turn = math.atan2(at[MIDDLE, 0] - at[WRIST, 0], at[WRIST, 1] - at[MIDDLE, 1])      # 0 = the fingers point up
        c, s = math.cos(turn), math.sin(turn)
        own = at @ np.float32([[c, -s], [s, c]])         # as if the fingers pointed up
        low, high = own.min(0), own.max(0)
        w, h = high - low
        x, y = (low + high) / 2 - (0, 0.1 * h)
        return c * x - s * y, s * x + c * y, 2.0 * max(w, h), turn

    def palms(self, img):
        """The first network: a square around every hand, the surest first"""
        h, w = img.shape[:2]
        big = max(h, w)
        k, px, py = 192 / big, (big - w) / 2, (big - h) / 2
        A = np.float32([[k, 0, px * k], [0, k, py * k]])
        small = cv2.warpAffine(cv2.blur(img, (3, 3)) if k < 0.4 else img, A, (192, 192), flags=cv2.INTER_LINEAR)
        self.palm.setInput((cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)[None])
        boxes, sure = sorted(self.palm.forward(self.names[0]), key=lambda q: -q.shape[-1])
        sure = 1 / (1 + np.exp(-np.clip(sure.reshape(-1), -50, 50)))
        good = np.flatnonzero(sure > PALM_SURE)
        if not len(good):
            return []
        boxes = boxes.reshape(-1, 18)[good]
        at = (boxes[:, :2] / 192 + self.anchors[good]) * big - (px, py)
        side = boxes[:, 2:4] / 192 * big
        spots = (boxes[:, 4:].reshape(-1, 7, 2) / 192 + self.anchors[good][:, None]) * big - (px, py)
        out = []
        for i in cv2.dnn.NMSBoxes(np.hstack([at - side / 2, side]).tolist(), sure[good].tolist(), PALM_SURE, 0.3):
            i = int(i)
            wrist, finger, size = spots[i, 0], spots[i, 2], float(side[i].max())
            turn = math.atan2(finger[0] - wrist[0], wrist[1] - finger[1])
            out.append((float(at[i, 0] + math.sin(turn) * 0.5 * size), float(at[i, 1] - math.cos(turn) * 0.5 * size), 2.6 * size, turn))
        return out

    def fit(self, img, square, needed):
        """The second network: the 21 points of the hand in this square, or None"""
        x, y, side, turn = square
        if not 8 < side < 8 * max(img.shape):
            return None
        k = side / 224
        c, s = k * math.cos(turn), k * math.sin(turn)
        A = np.float32([[c, -s, x - 112 * (c - s)], [s, c, y - 112 * (s + c)]])      # from the small picture to the big one
        part = cv2.warpAffine(img, A, (224, 224), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self.points.setInput((cv2.cvtColor(part, cv2.COLOR_BGR2RGB).astype(np.float32) / 255)[None])
        out = self.points.forward(self.names[1])
        sure = float(np.ravel(out[1])[0])
        if sure < needed:
            return None
        at = np.ravel(out[0]).reshape(21, 3)[:, :2]
        return Hand((at @ A[:, :2].T + A[:, 2]).astype(np.float32), sure)
