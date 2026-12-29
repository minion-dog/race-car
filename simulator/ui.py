"""The look that all pages share, like the paint of a race car: bright blue with slanted bands, dark blue plates, yellow for the main thing, a little red. Colours, text, sheets, buttons, keys.
Colour never says something alone: what is chosen has a tick or a thick frame, what is wrong has a word and a sign."""
import os
from functools import lru_cache

import cv2
import numpy as np

W, H = 1280, 720
NIGHT, CYAN, PINK, YELLOW, GREEN, ORANGE, RED, WHITE, GREY = (44, 40, 38), (240, 220, 60), (200, 60, 230), (40, 215, 255), (90, 230, 90), (30, 150, 255), (60, 50, 255), (255, 255, 255), (150, 140, 145)      # BGR; the bright ones are for the instruments on their dark strips
INK, TEXT, SOFT, PALE, PAPER, EDGE, BLUE, ALERT = (46, 28, 18), (255, 255, 255), (246, 222, 196), (214, 168, 134), (62, 30, 14), (150, 84, 34), (250, 212, 70), (140, 150, 255)      # dark ink (on yellow and for asphalt), letters, softer letters, switched off, the dark blue plates, their edge, the light blue, what is wrong
ASPHALT, PINKISH = (62, 52, 48), (190, 130, 250)                    # the roads in the lists; the ground of a pink board
RACE, DEEP, LIGHT = (214, 74, 16), (150, 44, 8), (242, 104, 30)     # the paint: race blue, its dark and its light bands
LIVERY = (250, 196, 24), (40, 215, 255), (72, 78, 245), (110, 214, 60), (240, 130, 40)      # bright grounds under the roads in the lists: light blue, yellow, red, green, blue. Only to look at, they mean nothing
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


def text(img, words, x, y, size=22, color=TEXT, weight=500, align="left", face=SANS):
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


def italic(img, words, x, y, size, color=TEXT, align="left"):
    """A heading: slanted and fat. Gives its width"""
    return text(img, words, x, y, size, color, 700, align, ITALIC)


def slant(x0, x1, y0=0, y1=H, lean=0.36):
    """The corners of a slanted band: x0 to x1 at the top y0, further left at the bottom"""
    d = lean * (y1 - y0)
    return np.round(np.array([(x0, y0), (x1, y0), (x1 - d, y1), (x0 - d, y1)]) * 16).astype(np.int32)


@lru_cache(1)
def floor():
    """The ground of every page: race blue with slanted bands and thin lines of speed. Take a copy to draw on"""
    img = np.full((H, W, 3), RACE, np.uint8)
    for x0, x1, color in ((-40, 120, DEEP), (330, 640, LIGHT), (700, 740, DEEP), (900, 1240, DEEP), (1290, 1350, LIGHT), (1400, 1600, LIGHT)):
        cv2.fillConvexPoly(img, slant(x0, x1), color, cv2.LINE_AA, 4)
    rng, lines = np.random.default_rng(5), img.copy()
    for _ in range(34):
        x, y, long = int(rng.integers(-100, W)), int(rng.integers(0, H)), int(rng.integers(60, 340))
        cv2.fillConvexPoly(lines, slant(x, x + long, y, y + int(rng.integers(2, 5))), (255, 190, 110), cv2.LINE_AA, 4)
    img = cv2.addWeighted(lines, 0.30, img, 0.70, 0)
    dark = 1.0 - 0.16 * np.linspace(0, 1, H, dtype=np.float32)[:, None, None]      # a little darker below
    return np.clip(img * dark, 0, 255).astype(np.uint8)


def ground_of(name, w, h, color=None):
    """A bright ground with one slanted band for the picture of a road; the same name always gets the same colour"""
    color = color or LIVERY[sum(ord(c) * (i + 3) for i, c in enumerate(str(name))) % len(LIVERY)]
    img = np.full((h, w, 3), color, np.uint8)
    cv2.fillConvexPoly(img, slant(0.62 * w, 0.88 * w, 0, h), [min(255, int(c + 0.28 * (255 - c))) for c in color], cv2.LINE_AA, 4)
    return img


def stripe(img, x, y, w):
    """The double stripe under the head of a page: yellow and red"""
    cv2.rectangle(img, (int(x), int(y) - 3), (int(x + w), int(y)), YELLOW, -1)
    cv2.rectangle(img, (int(x), int(y) + 1), (int(x + w), int(y) + 2), RED, -1)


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

    def plate(self, img, y, ground, edge, lift):
        """The slanted plate with its shadow"""
        q = slant(self.x + 0.2 * self.h, self.x + self.w, y, y + self.h, 0.2)
        a, b, c, d = max(y - 4, 0), min(y + self.h + 14, H), max(self.x - 14, 0), min(self.x + self.w + 18, W)
        dark = np.zeros((b - a, d - c), np.uint8)
        cv2.fillConvexPoly(dark, q - (16 * (c - lift // 2), 16 * (a - lift)), 110, cv2.LINE_AA, 4)
        part = img[a:b, c:d]
        cv2.multiply(part, cv2.cvtColor(255 - cv2.GaussianBlur(dark, (0, 0), 1 + 0.9 * lift), cv2.COLOR_GRAY2BGR), dst=part, scale=1 / 255)
        cv2.fillConvexPoly(img, q, ground, cv2.LINE_AA, 4)
        if edge is not None:
            cv2.polylines(img, [q], True, edge, 2, cv2.LINE_AA, 4)

    def draw(self, img, at=(-1, -1), chosen=False):
        near, main = self.inside(*at), self.color in (YELLOW, RED) and self.on
        ground = (170, 240, 255) if self.color == YELLOW and main and near else self.color if main else BLUE if chosen and self.on else EDGE if near else PAPER
        color = PALE if not self.on else INK if chosen or self.color == YELLOW and main else WHITE
        self.plate(img, self.y - (1 if near else 0), ground, WHITE if near else None if main else EDGE, 1 if not self.on else 4 if near else 3 if self.h > 34 else 2)
        tick, s = chosen and not main and self.w > 100, self.size    # on a small button there is no room for it: dark instead of light says it too
        wide, room = cv2.getTextSize((W, H), self.words, (0, 0), SANS, s, 650)[2], self.w - 18 - (1.1 * s if tick else 0)
        s = s if wide <= room else int(s * room / wide)             # words that are too long for the button get smaller
        x, y = self.x + self.w / 2, self.y + self.h / 2 + s * 0.36
        wide = text(img, self.words, x + (s * 0.45 if tick else 0), y, s, color, 650, "center")
        if tick:                                                    # seen without its colour too
            a = x - wide / 2 - s * 0.25
            cv2.polylines(img, [np.round(np.array([(a - 0.45 * s, y - 0.32 * s), (a - 0.25 * s, y - 0.1 * s), (a + 0.12 * s, y - 0.6 * s)]) * 16).astype(np.int32)], False, INK, max(round(s / 9), 2), cv2.LINE_AA, 4)

    def hit(self, event, x, y):
        return event == cv2.EVENT_LBUTTONDOWN and self.inside(x, y)


class Strip:
    """The keys as buttons, in a strip of their own under the picture, so they cover nothing of it: under(img, at) gives the picture with the strip, hit(event, x, y) the key that was clicked, or None"""
    HIGH = 40

    def __init__(self, keys):
        """keys: ((code of cv2.waitKeyEx, what is written on the key, what it does), ...)"""
        self.keys, self.wide, self.made = keys, W / len(keys), {}

    def at(self, x, y):
        """The number of the button there, or None"""
        return min(int(x / self.wide), len(self.keys) - 1) if 0 <= x < W and H <= y < H + self.HIGH else None

    def hit(self, event, x, y):
        k = self.at(x, y)
        return self.keys[k][0] if k is not None and event == cv2.EVENT_LBUTTONDOWN else None

    def under(self, img, at=(-1, -1)):
        near = self.at(*at)
        if near not in self.made:
            out = np.full((self.HIGH, W, 3), NIGHT, np.uint8)
            for i, (_, key, what) in enumerate(self.keys):
                x0, x1 = round(i * self.wide) + 4, round((i + 1) * self.wide) - 5
                cv2.rectangle(out, (x0, 4), (x1, self.HIGH - 5), EDGE if i == near else PAPER, -1)
                cv2.rectangle(out, (x0, 4), (x1, self.HIGH - 5), WHITE if i == near else EDGE, 1)
                a, b = (cv2.getTextSize((W, H), q, (0, 0), SANS, 16, 700)[2] for q in (key, what))
                x = (x0 + x1 - a - b - 26) // 2
                cv2.rectangle(out, (x, 9), (x + a + 14, self.HIGH - 10), WHITE, -1)
                text(out, key, x + 7, 26, 16, INK, 700)
                text(out, what, x + a + 24, 26, 16, TEXT, 600)
            self.made[near] = out
        return np.vstack([img, self.made[near]])
