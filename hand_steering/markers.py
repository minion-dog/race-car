"""Makes markers.png: a page A4 with the two cards for bad light, one for the hand at the wheel, one for the hand at the gear stick. Run it only when the page should look different.

python markers.py"""
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np

from hand_eyes import MARKERS

DPC = 300 / 2.54                                         # pixels per cm: 300 a inch
SIDE, CARD = 6.0, (9.0, 13.0)                            # the black square and the card around it (cm). The strip below the square is for the fingers


def cm(*q):
    return tuple(int(round(DPC * v)) for v in q)


def text(img, words, x, y, size):
    """Words, with their middle at (x, y) cm. size: height of a big letter (cm)"""
    k = size * DPC / 22.0
    w, h = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, k, max(2, int(3 * k)))[0]
    cv2.putText(img, words, (int(x * DPC - w / 2), int(y * DPC + h / 2)), cv2.FONT_HERSHEY_SIMPLEX, k, 0, max(2, int(3 * k)), cv2.LINE_AA)


def page():
    """The page in grey, 21 x 29.7 cm"""
    img = np.full(cm(29.7, 21.0), 255, np.uint8)
    text(img, "HAND CAR: two cards for bad light", 10.5, 1.8, 0.55)
    text(img, "1. Print this page. 2. Cut out both cards along the lines. 3. One card in each hand,", 10.5, 3.0, 0.28)
    text(img, "the black square to the camera, fingers only on the strip below it. 4. Press C, then do what the window says.", 10.5, 3.7, 0.28)
    for i, x, name, hand in ((MARKERS[0], 1.2, "WHEEL", "left hand"), (MARKERS[1], 10.8, "GEAR STICK", "right hand")):
        y = 5.0
        cv2.rectangle(img, cm(x, y), cm(x + CARD[0], y + CARD[1]), 150, 3)
        a, b = cm(x + (CARD[0] - SIDE) / 2, y + 1.5)
        side = cm(SIDE)[0] // 6 * 6                      # 6 fields of the same size
        img[b:b + side, a:a + side] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, side)
        text(img, name, x + CARD[0] / 2, y + 9.4, 0.7)
        text(img, hand, x + CARD[0] / 2, y + 10.5, 0.4)
        text(img, "hold it here", x + CARD[0] / 2, y + 12.0, 0.3)
    cv2.line(img, cm(5.5, 20.0), cm(15.5, 20.0), 0, 5)
    for x in (5.5, 15.5):
        cv2.line(img, cm(x, 19.7), cm(x, 20.3), 0, 5)
    text(img, "This line is 10 cm long when the page was printed in its real size. A little more or less does no harm.", 10.5, 21.0, 0.28)
    return img


def save(img, file):
    """As PNG, with a note how big it is in cm, so that it is printed in its real size"""
    data = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()
    size = b"pHYs" + struct.pack(">IIB", round(100 * DPC), round(100 * DPC), 1)
    Path(file).write_bytes(data[:33] + struct.pack(">I", 9) + size + struct.pack(">I", zlib.crc32(size)) + data[33:])


if __name__ == "__main__":
    save(page(), Path(__file__).resolve().parent / "markers.png")
