"""A drawn person in front of a laptop, for the tests of the hand steering: no real person, no camera. Where the hands are is known, so it can be measured how well they are found.

Lengths in cm, seen from the camera: x to the right in the mirrored picture (as the person sees it), y down, z away from the camera.
What a cheap camera does is drawn too: noise (more in the dark), motion blur, JPEG, brightness and white that drift. A real hand and a real room are still something else."""
import math

import cv2
import numpy as np

W, H, F = 640, 360, 457.0                                # size of the picture and its focal length in pixels: it sees 70 degrees
FIST = 4.0                                               # radius of a fist (cm)
WHEEL, STICK = (-16.0, 5.0, 55.0), (16.0, 5.0, 55.0)     # where the two hands rest
SKIN = dict(light=(165, 188, 232), middle=(112, 150, 205), olive=(88, 122, 172), dark=(48, 66, 104))      # blue, green, red
SHIRT = dict(blue=(120, 70, 40), grey=(125, 122, 118), black=(38, 36, 36), red=(45, 40, 170), beige=(140, 170, 200), white=(222, 222, 220))


class Person:
    """Draws the pictures. light: 1 = a bright room, 0.3 = one small lamp. sleeves: long or bare arms. room: plain, or with a door and a shelf of wood, whose colour is close to skin, or a wall with exactly the colour of the skin"""

    def __init__(self, seed=0, skin="middle", shirt="blue", light=1.0, sleeves=True, room="plain", face=True, side=0.25, other=False):
        self.dice, self.skin, self.shirt = np.random.default_rng(seed), np.array(SKIN[skin], np.float32), np.array(SHIRT[shirt], np.float32)
        self.light, self.sleeves, self.face, self.other = light, sleeves, face, other
        self.gain, self.white = 1.0, np.ones(3, np.float32)                             # brightness and white of the camera, they may be changed while it runs
        self.shade = np.linspace(1 + side, 1 - side, W, dtype=np.float32)[None, :, None]      # the window of the room is on one side
        self.room = self.draw_room(room)
        self.body, self.alpha = self.draw_body()
        self.sway = self.dice.uniform(0, 6, 4)
        self.lean, self.near = (0.0, 0.0), 1.0                                          # head and body so many pixels beside their place, and so many times bigger: the person leans over, or comes closer

    def draw_room(self, room):
        out = np.full((H, W, 3), tuple(self.skin * 0.93) if room == "skin" else (178, 186, 190), np.float32)
        out *= np.linspace(1.08, 0.86, H, dtype=np.float32)[:, None, None]
        if room == "wood":
            cv2.rectangle(out, (20, 0), (190, H), (95, 135, 180), -1)                   # a door of wood
            cv2.rectangle(out, (430, 90), (W, 118), (85, 120, 170), -1)                 # a shelf
            for x, c in ((450, (60, 60, 150)), (475, (130, 90, 50)), (498, (70, 130, 90)), (530, (180, 180, 190)), (560, (50, 80, 130))):
                cv2.rectangle(out, (x, 40), (x + 18, 90), c, -1)
        cv2.rectangle(out, (250, 20), (330, 80), (150, 120, 90), -1)                    # a picture on the wall
        return cv2.GaussianBlur(out, (0, 0), 3.0)

    def draw_body(self):
        """The person without arms: shirt, neck, head. With transparency, so it can move a little"""
        out, a = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
        body = np.array([(205, 400), (222, 262), (280, 232), (360, 232), (418, 262), (435, 400)], np.int32)
        cv2.fillPoly(a, [body], 1.0, cv2.LINE_AA)
        folds = cv2.GaussianBlur(self.dice.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 14.0)
        out[:] = self.shirt * (1 + 0.10 * folds / max(float(folds.std()), 1e-6))[:, :, None]
        if self.face:
            for q in (a, ):
                cv2.rectangle(q, (300, 195), (340, 240), 1.0, -1)
                cv2.ellipse(q, (320, 140), (50, 68), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
                cv2.ellipse(q, (320, 104), (55, 46), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
            skin, hair = tuple(map(float, self.skin)), (32.0, 36.0, 44.0)
            cv2.rectangle(out, (300, 195), (340, 240), tuple(0.8 * q for q in skin), -1)
            cv2.ellipse(out, (320, 140), (50, 68), 0, 0, 360, skin, -1, cv2.LINE_AA)
            cv2.ellipse(out, (320, 104), (55, 46), 0, 180, 360, hair, -1, cv2.LINE_AA)
            for x in (300, 340):
                cv2.ellipse(out, (x, 134), (9, 5), 0, 0, 360, (225.0, 225.0, 228.0), -1, cv2.LINE_AA)
                cv2.circle(out, (x, 134), 4, (40.0, 40.0, 45.0), -1, cv2.LINE_AA)
                cv2.line(out, (x - 11, 120), (x + 11, 119), hair, 3, cv2.LINE_AA)
            cv2.line(out, (320, 138), (317, 160), tuple(0.75 * q for q in skin), 3, cv2.LINE_AA)
            cv2.ellipse(out, (320, 178), (17, 5), 0, 0, 360, (95.0, 95.0, 165.0), -1, cv2.LINE_AA)
            out += 0
        soft = cv2.GaussianBlur(out, (0, 0), 1.6)
        return soft, cv2.GaussianBlur(a, (0, 0), 1.3)

    def hand(self, z, turn, side):
        """A fist, seen from the front: colour and transparency in a small picture, 4 pixels bigger than it is"""
        k = F / z                                        # pixels per cm
        n = int(6.4 * k) + 6
        S = 3                                            # drawn three times as big, then made smaller: smooth edges
        a, line = np.zeros((2 * n * S, 2 * n * S), np.uint8), np.zeros((2 * n * S, 2 * n * S), np.uint8)
        c, s = math.cos(turn), math.sin(turn)
        at = lambda u, v: (int(S * (n + k * (c * u - s * v))), int(S * (n + k * (s * u + c * v))))
        big = lambda q: max(1, int(S * k * q))
        cv2.ellipse(a, at(0, 0.5), (big(3.9), big(3.4)), math.degrees(turn), 0, 360, 255, -1)
        for i in range(4):                               # four fingers, bent
            u = -2.95 + 1.97 * i
            cv2.ellipse(a, at(u, -1.7 + 0.12 * (i - 1) ** 2), (big(1.12), big(2.0)), math.degrees(turn), 0, 360, 255, -1)
        for i in range(3):
            u = -1.97 + 1.97 * i
            cv2.line(line, at(u, -3.2), at(u, 0.2), 255, big(0.16))
        cv2.line(a, at(3.0 * side, 2.4), at(-0.8 * side, 1.2), 255, big(1.9))           # the thumb lies over them
        cv2.line(line, at(3.0 * side, 1.4), at(-1.0 * side, 0.25), 255, big(0.14))
        deep = cv2.distanceTransform(a, cv2.DIST_L2, 3) / (S * k)                       # cm from the edge: round things get darker to the edge
        g = (np.arange(2 * n * S, dtype=np.float32) - n * S) / (S * k)
        bright = 0.70 + 0.36 * np.clip(deep / 2.2, 0, 1) - 0.030 * g[None, :] * side - 0.022 * g[:, None] - 0.34 * cv2.GaussianBlur(line, (0, 0), 1.2 * S).astype(np.float32) / 255
        size = 2 * n, 2 * n
        return cv2.resize(bright.astype(np.float32), size, interpolation=cv2.INTER_AREA), cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255, n

    def arm(self, out, hand, side):
        """From the elbow to the wrist: in the colour of the shirt, or bare"""
        x, y, z = hand
        bow = np.array([side * 24.0 + 0.35 * (x - side * 16), 27.0, 72.0])
        wrist = np.array([x, y, z]) + (bow - np.array([x, y, z])) * 4.6 / np.linalg.norm(bow - np.array([x, y, z]))
        Q = [(W / 2 + F * q[0] / q[2], H / 2 + F * q[1] / q[2], F / q[2]) for q in (wrist + (bow - wrist) * u for u in np.linspace(0, 1, 9))]
        a, col = np.zeros((H, W), np.uint8), self.shirt * 0.93 if self.sleeves else self.skin * 0.86
        for i, ((x0, y0, k0), (x1, y1, k1)) in enumerate(zip(Q, Q[1:])):
            cv2.line(a, (int(x0), int(y0)), (int(x1), int(y1)), 255, max(2, int((k0 + k1) * (3.0 + 0.16 * i + 0.9 * self.sleeves))), cv2.LINE_AA)
        x0, y0, w, h = cv2.boundingRect(a)
        if not w:
            return
        cut = slice(y0, y0 + h), slice(x0, x0 + w)
        q = a[cut].astype(np.float32)[:, :, None] / 255
        out[cut] += q * (col - out[cut])

    def card(self, out, hand, number, turn, move):
        """A printed marker in the hand: 6 cm black on a white card of 8 cm. In the mirrored picture it is mirrored too"""
        q = np.full((160, 160), 255, np.uint8)
        q[20:140, 20:140] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), number, 120)
        q = cv2.cvtColor(cv2.flip(q, 1), cv2.COLOR_GRAY2BGR).astype(np.float32) * 0.9 + 12
        k, c, s = F / hand[2] * 8.0 / 160, math.cos(turn), math.sin(turn)
        x, y = W / 2 + F * hand[0] / hand[2], H / 2 + F * hand[1] / hand[2]
        M = np.float32([[k * c, -k * s, x - 80 * k * (c - s)], [k * s, k * c, y - 80 * k * (s + c)]])
        color, a = cv2.warpAffine(q, M, (W, H), flags=cv2.INTER_AREA), cv2.warpAffine(np.ones((160, 160), np.float32), M, (W, H))
        m = int(math.hypot(*move)) | 1
        if m > 1:
            line = np.zeros((m + 2, m + 2), np.float32)
            cv2.line(line, (round(m / 2 + 0.5 - move[0] / 2), round(m / 2 + 0.5 - move[1] / 2)), (round(m / 2 + 0.5 + move[0] / 2), round(m / 2 + 0.5 + move[1] / 2)), 1.0, 1)
            color, a = cv2.filter2D(color, -1, line / line.sum()), cv2.filter2D(a, -1, line / line.sum())
        out *= 1 - a[:, :, None]
        out += color

    def picture(self, t, hands, moved=((0, 0), (0, 0)), turns=(0.0, 0.0), mirrored=False, cards=None):
        """hands: places (cm) of the wheel hand and the stick hand, or None when it is not in the picture. moved: how many pixels each one moves while the picture is taken.
        cards: the numbers of the printed markers that they hold"""
        out = self.room.copy()
        if self.other:                                   # somebody walks behind, in a red shirt
            x = int((t * 90) % (W + 200)) - 100
            cv2.ellipse(out, (x, 95), (26, 34), 0, 0, 360, tuple(map(float, self.skin * 0.95)), -1, cv2.LINE_AA)
            cv2.rectangle(out, (x - 48, 130), (x + 48, H), (50.0, 45.0, 160.0), -1)
        a, b, c, d = self.sway
        M = np.float32([[1, 0, 4 * math.sin(0.9 * t + a) + 2 * math.sin(2.3 * t + b)], [0, 1, 2.5 * math.sin(1.4 * t + c)]])
        k, (u, v) = self.near, self.lean
        M = np.float32([[k, 0, k * M[0, 2] + u + (1 - k) * W / 2], [0, k, k * M[1, 2] + v + (1 - k) * 140]])
        x0, y0, x1, y1 = max(int(W / 2 + u - 135 * k), 0), max(int(140 + v - 105 * k), 0), min(int(W / 2 + u + 135 * k), W), H      # only here is something of the body
        M[:, 2] -= x0, y0
        body, alpha = cv2.warpAffine(self.body, M, (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(self.alpha, M, (x1 - x0, y1 - y0))[:, :, None]
        out[y0:y1, x0:x1] += alpha * (body - out[y0:y1, x0:x1])
        for side, hand, move, turn, number in sorted(((s, h, m, u, c) for s, h, m, u, c in zip((-1, 1), hands, moved, turns, cards or (0, 0)) if h is not None), key=lambda q: -q[1][2]):
            self.arm(out, hand, side)
            bright, a, n = self.hand(hand[2], turn, side)
            color = self.skin * bright[:, :, None]
            way = math.hypot(*move)
            if way > 1.0:                                # smeared along its way
                m = int(way) | 1
                line = np.zeros((m + 2, m + 2), np.float32)
                u = m // 2 + 1
                cv2.line(line, (round(u - move[0] / 2), round(u - move[1] / 2)), (round(u + move[0] / 2), round(u + move[1] / 2)), 1.0, 1)
                line /= line.sum()
                color, a = cv2.filter2D(color * a[:, :, None], -1, line), cv2.filter2D(a, -1, line)
                color /= np.maximum(a, 1e-3)[:, :, None]
            x, y = int(round(W / 2 + F * hand[0] / hand[2])) - n, int(round(H / 2 + F * hand[1] / hand[2])) - n
            x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + 2 * n, W), min(y + 2 * n, H)
            if x0 < x1 and y0 < y1:
                q = a[y0 - y:y1 - y, x0 - x:x1 - x, None]
                out[y0:y1, x0:x1] += q * (color[y0 - y:y1 - y, x0 - x:x1 - x] - out[y0:y1, x0:x1])
            if number:
                self.card(out, hand, number, turn + 0.12 * side, move)
        return self.camera(out, mirrored)

    def camera(self, out, mirrored=False):
        """What the camera makes of it. In the dark it takes more gain, so there is more noise"""
        out = cv2.multiply(cv2.GaussianBlur(out, (3, 3), 0.8), np.repeat(self.shade * self.white * (self.gain * (0.42 + 0.58 * min(self.light, 1.0))), H, 0).astype(np.float32))
        dark = 1.0 / max(self.light, 0.05) - 1.0
        fine, rough = np.empty((H, W, 3), np.float32), np.empty((H // 4, W // 4, 3), np.float32)
        cv2.setRNGSeed(int(self.dice.integers(1 << 30)))
        cv2.randn(fine, (0, 0, 0), (1, 1, 1))          # one number each would only reach the blue
        cv2.randn(rough, (0, 0, 0), (1, 1, 1))
        size = np.sqrt(np.maximum(cv2.resize(out, (W // 4, H // 4), interpolation=cv2.INTER_AREA), 0) * 0.08 * (1 + dark) + 6 * (1 + dark))
        cv2.add(out, cv2.multiply(fine, cv2.resize(size, (W, H))), out)
        img = cv2.convertScaleAbs(cv2.max(cv2.scaleAdd(cv2.resize(rough, (W, H)), 0.8 + 1.5 * dark, out), (0, 0, 0, 0)))
        if not mirrored:                                 # the camera itself does not mirror, the program does
            img = cv2.flip(img, 1)
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])[1], 1)


def pixel_way(old, new, share):
    """How far a hand moves in the picture during the exposure: this share of the time between two pictures"""
    if old is None or new is None:
        return 0.0, 0.0
    return tuple(share * F * (new[i] / new[2] - old[i] / old[2]) for i in (0, 1))
