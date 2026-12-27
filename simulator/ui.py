"""The look that all pages share: a light floor, sheets of paper with a real shadow on it, dark ink, one blue. Colours, text, sheets, buttons, keys.
Colour never says something alone: what is chosen is dark and has a tick, what is wrong has a word and a sign."""
import os
from functools import lru_cache

import cv2
import numpy as np

W, H = 1280, 720
NIGHT, CYAN, PINK, YELLOW, GREEN, ORANGE, RED, WHITE, GREY = (44, 40, 38), (240, 220, 60), (200, 60, 230), (40, 215, 255), (90, 230, 90), (30, 150, 255), (60, 50, 255), (255, 255, 255), (150, 140, 145)      # BGR; the bright ones are for the instruments on their dark strips
INK, SOFT, PALE, PAPER, EDGE, BLUE, ALERT = (46, 36, 30), (110, 100, 94), (176, 172, 168), (246, 249, 250), (200, 205, 208), (184, 88, 14), (30, 40, 178)      # and these are for paper: dark ink, soft ink, switched off, the paper, its edge, the blue, what is wrong
LEFT, UP, RIGHT, DOWN, ESC, ENTER, SPACE, BACKSPACE, DELETE = 0x250000, 0x260000, 0x270000, 0x280000, 27, 13, 32, 8, 0x2E0000      # what cv2.waitKeyEx gives on Windows


def letters():
    """Bahnschrift, the letters of road signs, as on the instruments; every Windows 10 and 11 has them. Without them: OpenCV's own letters"""
    try:
        return cv2.FontFace(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "bahnschrift.ttf"))
    except Exception:
        return cv2.FontFace("sans")


SANS, ITALIC = letters(), "slanted"


@lru_cache(500)
def lean(words, size, weight):
    """(mask, width, line it stands on) of slanted letters like on a dashboard"""
    wide, base = cv2.getTextSize((4000, 400), words, (0, 0), SANS, size, weight)[2], int(size * 1.1)
    mask = np.zeros((int(size * 1.45), wide + size), np.uint8)
    cv2.putText(mask, words, (size // 4, base), 255, SANS, size, weight)
    return cv2.warpAffine(mask, np.float32([[1, -0.2, 0.2 * base], [0, 1, 0]]), mask.shape[::-1]), wide, base


def text(img, words, x, y, size=22, color=INK, weight=500, align="left", face=SANS):
    """One line of text; y is the line it stands on, size in pixels, weight 300 thin to 700 fat, face=ITALIC slanted. Gives its width"""
    size, weight = int(size), min(int(weight), 700)
    if face != ITALIC:
        wide = cv2.getTextSize((img.shape[1], img.shape[0]), words, (0, 0), face, size, weight)[2]
        x = x - wide / 2 if align == "center" else x - wide if align == "right" else x
        cv2.putText(img, words, (int(round(x)), int(round(y))), color, face, size, weight)
        return wide
    mask, wide, base = lean(words, size, weight)
    x, y = int(round(x - (wide / 2 if align == "center" else wide if align == "right" else 0))) - size // 4, int(round(y)) - base
    a, b, c, d = max(y, 0), min(y + mask.shape[0], img.shape[0]), max(x, 0), min(x + mask.shape[1], img.shape[1])
    if a < b and c < d:
        m, q = mask[a - y:b - y, c - x:d - x, None].astype(np.float32) / 255, img[a:b, c:d]
        q[:] = (q * (1 - m) + np.float32(color) * m + 0.5).astype(np.uint8)
    return wide


def italic(img, words, x, y, size, color=INK, align="left"):
    """A heading: slanted and fat. Gives its width"""
    return text(img, words, x, y, size, color, 700, align, ITALIC)


@lru_cache(1)
def floor():
    """The ground of every page: the light floor of a quiet room, the light of three windows falls on it. Take a copy to draw on"""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    light, windows = 219 - 14 * x / W - 16 * y / H, np.zeros((H, W), np.uint8)
    for k in range(3):
        cv2.fillConvexPoly(windows, np.int32([(-60 + 330 * k, -30), (210 + 330 * k, -30), (640 + 330 * k, 750), (370 + 330 * k, 750)]), 255)
    light += cv2.GaussianBlur(windows, (0, 0), 24).astype(np.float32) / 255 * 13 + np.random.default_rng(3).normal(0, 1.2, (H, W)).astype(np.float32)
    return np.clip(light[..., None] + np.float32((-2, 0, 1)), 0, 255).astype(np.uint8)


@lru_cache(300)
def shade(w, h, lift):
    """How much light stays round a sheet of this size: its soft shadow falls down and a little to the right. (picture, how much larger it is on every side)"""
    m = 5 * lift + 4
    q = np.zeros((h + 2 * m, w + 2 * m), np.uint8)
    cv2.rectangle(q, (m + lift // 2, m + lift), (m + w + lift // 2, m + h + lift), 92, -1)
    return cv2.cvtColor(255 - cv2.GaussianBlur(q, (0, 0), 1.6 * lift), cv2.COLOR_GRAY2BGR), m


def sheet(img, x, y, w, h, color=PAPER, lift=4, edge=None):
    """A sheet of paper that lies on what is there, with its shadow"""
    x, y, w, h = int(x), int(y), int(w), int(h)
    dark, m = shade(w, h, lift)
    a, b, c, d = max(y - m, 0), min(y + h + m, img.shape[0]), max(x - m, 0), min(x + w + m, img.shape[1])
    if a < b and c < d:
        q = img[a:b, c:d]
        cv2.multiply(q, dark[a - y + m:b - y + m, c - x + m:d - x + m], dst=q, scale=1 / 255)
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), color, -1)
        if edge is not None:
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), edge, 1)


def glass(img, x, y, w, h, color=NIGHT, alpha=0.6, edge=None):
    """A half-transparent panel: what is behind it stays visible"""
    x0, y0, x1, y1 = max(int(x), 0), max(int(y), 0), min(int(x + w), img.shape[1]), min(int(y + h), img.shape[0])
    if x1 > x0 and y1 > y0:
        q = img[y0:y1, x0:x1]
        cv2.addWeighted(q, 1 - alpha, np.full_like(q, color), alpha, 0, dst=q)
        if edge is not None:
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), edge, 1, cv2.LINE_AA)


def chequers(img, x, y, w, size=8):
    """The strip of a finish line, two fields high"""
    for k in range(2 * (w // size)):
        p = x + size * (k // 2), y + size * (k % 2)
        cv2.rectangle(img, p, (p[0] + size - 1, p[1] + size - 1), INK if (k // 2 + k % 2) % 2 else WHITE, -1)


def tag(img, words):
    """REAL CAR or SIMULATION: always at the same place at the top, left of the round map, so nobody mixes them up"""
    q = np.array([(872, 20), (1012, 20), (1003, 50), (863, 50)], np.int32)
    cv2.fillConvexPoly(img, q, WHITE if words == "REAL CAR" else NIGHT, cv2.LINE_AA)
    cv2.polylines(img, [q], True, NIGHT, 2, cv2.LINE_AA)
    text(img, words, 938, 42, 19, NIGHT if words == "REAL CAR" else WHITE, 700, "center", ITALIC)


class Button:
    """A field to click on: draw(img, app.at) every time, hit(event, x, y) is True when it was clicked. YELLOW = the main one of a page"""

    def __init__(self, words, x, y, w, h, color=BLUE, size=22):
        self.words, self.x, self.y, self.w, self.h, self.color, self.size, self.on = words, x, y, w, h, color, size, True

    def inside(self, x, y):
        return self.on and self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def draw(self, img, at=(-1, -1), chosen=False):
        near, main = self.inside(*at), self.color in (YELLOW, RED) and self.on
        ground = self.color if main else NIGHT if chosen and self.on else (255, 255, 255) if near else PAPER
        color = PALE if not self.on else WHITE if chosen and not main or self.color == RED else INK
        sheet(img, self.x, self.y - (1 if near else 0), self.w, self.h, ground, 1 if not self.on else 4 if near else 3 if self.h > 34 else 2, INK if near else EDGE if not main else None)
        tick, s = chosen and not main and self.w > 100, self.size    # on a small button there is no room for it: dark instead of light says it too
        wide, room = cv2.getTextSize((W, H), self.words, (0, 0), SANS, s, 650)[2], self.w - 18 - (1.1 * s if tick else 0)
        s = s if wide <= room else int(s * room / wide)             # words that are too long for the button get smaller
        x, y = self.x + self.w / 2, self.y + self.h / 2 + s * 0.36
        wide = text(img, self.words, x + (s * 0.45 if tick else 0), y, s, color, 650, "center")
        if tick:                                                    # seen without its colour too
            a = x - wide / 2 - s * 0.25
            cv2.polylines(img, [np.round(np.array([(a - 0.45 * s, y - 0.32 * s), (a - 0.25 * s, y - 0.1 * s), (a + 0.12 * s, y - 0.6 * s)]) * 16).astype(np.int32)], False, WHITE, max(round(s / 9), 2), cv2.LINE_AA, 4)

    def hit(self, event, x, y):
        return event == cv2.EVENT_LBUTTONDOWN and self.inside(x, y)
