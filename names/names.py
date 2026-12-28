"""Outlines and names of what the program sees, for the window only: other cars, things on the road, traffic signs and which lamp of a traffic light is on.
Nothing in here steers. When something here fails, the window goes on without it.

    named = Names(lens)
    named.see(img, things, t)          img = the camera picture (640 x 360) without anything painted on it, things = driver.things (or their dicts with box, ahead, speed)
    named.draw(out)                    out = the window (1280 x 720)

A sign says its name (STOP, NO ENTRY, SPEED 30 ...), a traffic light the colour that is on, and the lamp is marked at its place too: nobody has to tell red from green.
Another car is called CAR when it moves or when it is yellow like our toy cars; whatever else stands on the road is an OBJECT: the program does not know what it is, and it does not guess."""
import math

import cv2
import numpy as np

import ui
from cards import FRAME, LAMP_AT, WORDS

SIGNS_S = 0.1                                                        # signs stand still: looking for them ten times a second is enough, and the driver needs the laptop more
KEEP, AGREE = 0.35, 2                                                # a name stays so long (s) when it is not read for a moment; it is written once so many looks agree
TALL = 0.68                                                          # the box of a thing is as high as our car with its aerial; a car without it fills so much of it
WIDEST = 240                                                         # pixels of the camera picture
MOVES = 8.0                                                          # so fast (cm/s) moves only a car
YELLOW, WHITE, INK = (40, 215, 255), (255, 255, 255), (46, 30, 20)
LAMPS = {"light_red": ("RED", (60, 60, 255)), "light_yellow": ("YELLOW", (40, 215, 255)), "light_green": ("GREEN", (90, 230, 60))}


def shape(name, box):
    """The outline of a sign in the window: STOP has eight corners, the traffic light four, all others are round"""
    x, y, w, h = (2.0 * float(v) for v in box)
    cx, cy, rx, ry = x + w / 2, y + h / 2, w / 2 + 5, h / 2 + 5
    if name in LAMPS:
        return np.array([(cx - rx, cy - ry), (cx + rx, cy - ry), (cx + rx, cy + ry), (cx - rx, cy + ry)])
    a = np.radians(np.arange(8) * 45 + 22.5) if name == "stop" else np.radians(np.arange(0, 360, 10))
    k = 1.05 if name == "stop" else 1.0
    return np.stack([cx + k * rx * np.cos(a), cy + k * ry * np.sin(a)], 1)


def yellow(img, box):
    """Our toy cars are yellow or orange with dark windows: is much of the lower part of this box like that?"""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    part = img[max((y0 + y1) // 2, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if part.size < 60:
        return False
    h, s, v = cv2.split(cv2.cvtColor(part, cv2.COLOR_BGR2HSV))
    return float(((h > 8) & (h < 34) & (s > 115) & (v > 70)).mean()) > 0.22


def body(img, box):
    """The outline of a thing on the road, in the window: the part of its box that does not look like the ground left and right of it. Not clear: its box"""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 640), min(y1, 360)
    plain = 2.0 * np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return plain
    a, b, c, d = max(x0 - 14, 0), max(y0 - 6, 0), min(x1 + 14, 640), min(y1 + 4, 360)
    part = cv2.GaussianBlur(img[b:d, a:c], (3, 3), 0).astype(np.int16)
    side = np.concatenate([part[:, :max(x0 - a, 1)], part[:, x1 - a:] if c > x1 else part[:, :1]], 1)
    ground = np.median(side, axis=1)[:, None]                         # for every row its own colour: board, floor, wall
    away = np.abs(part - ground).max(2)
    mask = ((away > 30) * 255).astype(np.uint8)
    mask[:, :max(x0 - a - 3, 0)] = 0
    mask[:, x1 - a + 3:] = 0
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = [q for q in found if cv2.contourArea(q) > 0.04 * (x1 - x0) * (y1 - y0)]
    if not found:
        return plain
    P = cv2.convexHull(np.concatenate(found))
    if not 0.35 < cv2.contourArea(P) / ((x1 - x0) * (y1 - y0)) < 1.6:
        return plain
    return 2.0 * (P[:, 0].astype(float) + (a, b))


class Names:
    def __init__(self, lens):
        from signs import Reader
        self.reader, self.shown, self.next = Reader(lens), [], -math.inf

    def see(self, img, things, t):
        """Looks at one camera picture"""
        now, signs = [], [q for q in self.shown if q["kind"] in WORDS]
        if t >= self.next:
            self.next = t + SIGNS_S
            now = signs = [dict(kind=q.name, words=WORDS.get(q.name, q.name.upper()), P=shape(q.name, q.box), box=[2.0 * float(v) for v in q.box], cm=math.hypot(q.ahead, q.left)) for q in self.reader.read(img)]
            signs = list(signs)
        for z in things or ():
            box = z.get("box")
            if box is None or not all(math.isfinite(float(v)) for v in box):
                continue
            x0, y0, x1, y1 = (float(v) for v in box)
            if any(x0 < (q["box"][0] + q["box"][2] / 2) / 2 < x1 for q in signs):      # a sign that stands on the road is a sign, not a thing
                continue
            if x1 - x0 > WIDEST:                                     # no thing on a road is so wide: that is the floor beside the board
                continue
            car = abs(float(z.get("speed") or 0.0)) > MOVES or yellow(img, box) or any(k["words"] == "CAR" and abs(k["box"][0] + k["box"][2] / 2 - x0 - x1) < 60 + k["box"][2] / 2 for k in self.shown)      # what has moved once stays a car, also when it stands
            P = body(img, (x0, y1 - TALL * (y1 - y0), x1, y1) if car else box)
            now.append(dict(kind="thing", words="CAR" if car else "OBJECT", P=P, box=[P[:, 0].min(), P[:, 1].min(), np.ptp(P[:, 0]), np.ptp(P[:, 1])], cm=float(z.get("ahead") or 0.0) - 3.0))
        old, self.shown = self.shown, []
        for q in now:
            same = min((k for k in old if (k["kind"] == q["kind"]) and abs(k["box"][0] - q["box"][0]) + abs(k["box"][1] - q["box"][1]) < 90 + q["box"][2]), key=lambda k: abs(k["box"][0] - q["box"][0]), default=None)
            if same:
                old = [k for k in old if k is not same]
            self.shown.append(dict(q, t=t, seen=same["seen"] + 1 if same else 1))
        self.shown += [k for k in old if t - k["t"] < KEEP and not any(abs(k["box"][0] - q["box"][0]) < 60 for q in now)]
        return self.shown

    def draw(self, out):
        """The outlines and names over the window"""
        full = []
        for q in sorted(self.shown, key=lambda q: -q["cm"]):         # the nearest last: it lies on top
            if q["seen"] < AGREE:
                continue
            P = np.round(q["P"] * 16).astype(np.int32).reshape(-1, 1, 2)
            word, color = LAMPS.get(q["kind"], (None, YELLOW if q["kind"] == "thing" else WHITE))
            cv2.polylines(out, [P], True, INK, 9, cv2.LINE_AA, 4)
            cv2.polylines(out, [P], True, color, 4, cv2.LINE_AA, 4)
            x, y, w, h = q["box"]
            if word:                                                 # a ring round the lamp that is on
                f = (LAMP_AT[list(LAMPS).index(q["kind"])] - FRAME[1]) / (FRAME[3] - FRAME[1])
                at, r = (int(round((x + w / 2) * 16)), int(round((y + f * h) * 16))), int(max(0.19 * h, 6) * 16)
                cv2.circle(out, at, r, INK, 6, cv2.LINE_AA, 4)
                cv2.circle(out, at, r, WHITE, 2, cv2.LINE_AA, 4)
            words = "TRAFFIC LIGHT: " + word if word else q["words"]
            self.plate(out, words, "%d cm" % round(max(q["cm"], 0)), color, x + w / 2, P[:, 0, 1].min() / 16, P[:, 0, 1].max() / 16, full)
        return out

    def plate(self, out, words, far, color, cx, top, low, full):
        """The name on a dark plate over the thing, below it when there is no room; never on another plate"""
        size = 24
        wide = lambda s, k, thick: cv2.getTextSize((ui.W, ui.H), s, (0, 0), ui.SANS, k, thick)[2]
        a, b = wide(words, size, 700), wide(far, 18, 500)
        w, h = a + b + 38, 38
        x = int(min(max(cx - w / 2, 8), 1272 - w))
        for y in (int(top) - h - 10, int(low) + 10, int(top) - 2 * h - 16, int(low) + h + 16):
            if 130 <= y <= 640 and not any(x < q[2] and q[0] < x + w and y < q[3] and q[1] < y + h for q in full):
                break
        else:
            return
        full.append((x, y, x + w, y + h))
        part = out[y:y + h, x:x + w]
        part[:] = cv2.addWeighted(part, 0.16, np.full_like(part, INK), 0.84, 0)
        cv2.rectangle(out, (x, y), (x + 6, y + h - 1), color, -1)
        ui.text(out, words, x + 16, y + 28, size, WHITE, 700)
        ui.text(out, far, x + 26 + a, y + 27, 18, (225, 225, 225), 500)