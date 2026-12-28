"""A car that is not there, only for tests: it hears commands on this laptop and draws what its camera would see. Nothing here ever talks to a real car.

    car = FakeCar(bit=11, kind="light")         its lamps are switched by bit 11 (byte 13 = 08)
    car.hear(packet, t)                         a command arrives at time t (s)
    img = car.picture(t)                        the camera picture that arrives at time t

The room is made up, the light too: two spots left and right, as the lamps of the real car throw them (seen in one of its films, in blue).
The camera turns itself up in the dark, comes late, has noise and squeezes its pictures, by about as much as was measured in the films of the real car.
Not like the real car: how strong the lamps are and what switches them, nobody knows that."""
import math
import socket
import threading
import time
from collections import deque

import cv2
import numpy as np

HEAD = bytes.fromhex("ca47d5000000000066")
LATE_S = 0.25                                                   # a picture shows what was so long ago
GAIN_MOST = 6.0                                                 # so much brighter than in a normal room the camera can make its picture
NOISE = np.array([(0, 0.2), (6, 0.9), (18, 1.5), (47, 1.8), (255, 1.8)])   # brightness -> noise at full gain, measured with the lens covered (28 Dec 2026)


def is_right(packet):
    """Checks one command, written down from the protocol and not taken from light_test.py: wheels straight, throttle off, trim in the middle, the right check byte, at most one unknown bit"""
    check = 0
    for q in packet[9:14]:
        check ^= q
    return len(packet) == 16 and packet[:9] == HEAD and packet[9:12] == b"\x80\x80\x80" and packet[14] == check and packet[15] == 0x99 and bin(packet[12] | packet[13] << 8).count("1") <= 1


class FakeCar:
    def __init__(self, bit=None, kind="light", strength=1.0, room=0.05, shake=1.0, colour=(1.0, 0.1, 0.05), seed=1, size=(160, 90)):
        """bit: this one does something, None = no bit does anything. kind: light, button, blinks, motor, lost (no pictures while it is on), dark (a light that shines goes off),
        screen (no lamp at all, but the light of the laptop's own window changes with every bit).
        strength: the lamp against a normal room. room: how bright the room is, 1 = normal. shake: 0 = the car lies still, 1 = a calm hand, 3 = a restless one. colour: blue, green, red"""
        self.bit, self.kind, self.strength, self.room, self.shake, self.colour = bit, kind, strength, room, shake, np.float32(colour)
        self.rng, self.size, self.bits, self.wrong, self.heard = np.random.default_rng(seed), size, deque([(-99.0, 0)]), [], 0
        self.lamp, self.was, self.away, self.gain = kind == "dark", False, 0.0, None
        w, h = size
        self.wall = self.paint(w, h)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        self.spots = sum(np.exp(-((x - w * a) ** 2 + (y - h * 0.66) ** 2) / (2 * (w * 0.13) ** 2)) for a in (0.30, 0.68))[..., None]
        self.waves = [(self.rng.uniform(0.2, 2.5), self.rng.uniform(0, 6.3), self.rng.normal(0, 1, 3)) for _ in range(6)]

    def paint(self, w, h):
        """A wall with some things on it, larger than the picture, how much of the light every point throws back"""
        big = np.full((h * 2, w * 2, 3), 0.55, np.float32)
        for _ in range(26):
            a, b = self.rng.uniform(0, w * 2), self.rng.uniform(0, h * 2)
            c, d = a + self.rng.uniform(w * 0.05, w * 0.5), b + self.rng.uniform(h * 0.05, h * 0.6)
            cv2.rectangle(big, (int(a), int(b)), (int(c), int(d)), (self.rng.uniform(0.04, 0.9) * self.rng.uniform(0.75, 1.0, 3)).tolist(), -1)
        return cv2.GaussianBlur(big, (0, 0), w / 320)

    def hear(self, packet, t):
        """A command arrives"""
        self.heard += 1
        if not is_right(packet):
            self.wrong.append(packet)
        self.bits.append((t, packet[12] | packet[13] << 8))

    def picture(self, t):
        """The picture that arrives at time t. None: no picture comes"""
        t -= LATE_S
        while len(self.bits) > 1 and self.bits[1][0] <= t:
            self.bits.popleft()
        on = self.bit is not None and bool(self.bits[0][1] >> self.bit & 1)
        if self.kind == "button":
            self.lamp ^= on and not self.was
        elif self.kind == "dark":
            self.lamp = not on
        else:
            self.lamp = on and (self.kind == "light" or self.kind == "blinks" and t * 2.2 % 1 < 0.5)
        self.was = on
        if on and self.kind == "lost":
            return None
        w, h = self.size
        x, y, turn = (sum(a[k] * math.sin(6.283 * f * t + p) for f, p, a in self.waves) * self.shake * s for k, s in enumerate((w * 0.006, w * 0.006, 0.4)))
        if on and self.kind == "motor":
            self.away += w * 0.03
        m = cv2.getRotationMatrix2D((w, h), turn, 1.0)
        m[:, 2] += x - w / 2 + math.sin(self.away / w * 6.283) * w / 3, y - h / 2
        view = cv2.warpAffine(self.wall, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        light = view * (self.room * (1.4 if self.kind == "screen" and self.bits[0][1] else 1.0) + (self.strength * self.spots * self.colour if self.lamp else 0.0))
        light[:, w // 2:] *= 1.5 if self.kind == "screen" and self.bits[0][1] else 1.0
        want = min(0.24 / max(float(light.mean()), 1e-6), GAIN_MOST)                    # the camera wants a picture that is in the middle bright
        self.gain = want if self.gain is None else self.gain * (want / self.gain) ** 0.12
        v = np.clip(light * self.gain, 0, 1) ** (1 / 2.2) * 255
        dirt = cv2.resize(self.rng.normal(0, 1, (h // 2, w // 2, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) * 1.5
        v = v - 2 + dirt * np.interp(v, NOISE[:, 0], NOISE[:, 1]) * min(self.gain / GAIN_MOST, 1.0) ** 0.5
        return cv2.imdecode(cv2.imencode(".jpg", np.clip(v, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 50])[1], 1)


def run(finder, packet, car, most_s=400.0, every=None):
    """Runs the finder against a made-up car in made-up time, 29 pictures a second. Returns how long it took (s, made-up)"""
    t, n, sent = 1000.0, 0, -99.0
    for k in range(12):
        finder.picture(car.picture(t + k / 29), t + k / 29)
    t += 12 / 29
    finder.start(t)
    begin = t
    while finder.state != "END" and t - begin < most_s:
        n += 1
        t = begin + n / 29
        img = car.picture(t)
        if img is not None:
            finder.picture(img, t)
        bit = finder.now(t)
        car.hear(packet(bit), t)
        if every is not None:
            every(t, finder, bit)
    return t - begin


class Ear:
    """The same car as a real address on this laptop: it hears UDP on 127.0.0.1 and puts its pictures into a piece of shared memory, 29 a second"""

    def __init__(self, car, memory):
        self.car, self.memory, self.log, self.on = car, memory, [], True
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.listen, daemon=True).start()
        threading.Thread(target=self.film, daemon=True).start()

    def listen(self):
        while True:
            try:
                p = self.sock.recvfrom(64)[0]
            except ConnectionResetError:
                continue
            except OSError:
                return
            t = time.perf_counter()
            self.log.append((t, p))
            self.car.hear(p, t)

    def film(self):
        num, buf = np.ndarray((2,), np.int64, self.memory.buf, 0), np.ndarray((360, 640, 3), np.uint8, self.memory.buf, 16)
        t = time.perf_counter()
        while self.on:
            t = max(t + 1 / 29, time.perf_counter())
            img = self.car.picture(t)
            if img is not None:
                buf[:] = cv2.resize(img, (640, 360), interpolation=cv2.INTER_LINEAR)
                num[0] += 1
            time.sleep(max(t + 1 / 29 - time.perf_counter(), 0))

    def close(self):
        self.on = False
        self.sock.close()
