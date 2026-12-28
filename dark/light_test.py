"""Light Test: which command switches the lights of the car? Start it with "Light Test.bat".

A command for the car has 16 bytes. Two of them, number 12 and 13, have always been 00: nobody knows what they do. This program tries their 16 bits, one at a time,
2 seconds each, and watches through the camera of the car: with which bit does the light change?

The wheels stay straight and the throttle stays off: packet() cannot make anything else. But an unknown bit might start the motor all the same.
So the car must not stand on its wheels: lay it on its back (best, nothing moves then), or hold it in your hand.
00 00 is sent between two bits, when no picture comes, when the picture moves, when the program hangs, and always at the end.
Packet and addresses: course starter, github.com/naomital/my-car-control."""
import csv
import ctypes
import os
import socket
import sys
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

TITLE = "Light Test"
HEAD = bytes.fromhex("ca47d5000000000066")                      # bytes 0 to 8 of every command
EVERY_S, HOLD_S = 0.04, 0.3                                     # a command so often; a bit that nobody asks for again goes off by itself after this time (s)
ON_S, OFF_S, SETTLE_S = 2.0, 1.6, 0.8                           # a bit is on, then off for so long; the first part of both does not count: the picture comes late and the camera has to get used to the light
OLD_S = 0.45                                                    # no new picture for this long: no bit
FEW = 8                                                         # fewer pictures than this in a stretch say nothing
CALM_S = 6.0                                                    # so long it waits at most for a picture that does not move
AGAIN, MOST = 3, 5                                              # a bit that seems to do something is tried so many times more, and at most so many bits
FIELDS, TENTH = (16, 9), 43                                     # the picture in so many fields; 43 = a tenth of 16 x 9 x 3 colours
LEAST, CLEAR = 0.02, 3.0                                        # no picture is calmer than this (doublings of the brightness); a light changes it so many times more than nothing does
FAST = 2.5                                                      # the picture moves by more than this from one to the next (of 160 pixels): that is no calm hand
EARLY_S = 0.75                                                  # a motor moves the picture within this time after the bit went on, a hand at any time
COLOURS = ("blue", "green", "red")
WHITE, GREY, LIGHT = (255, 255, 255), (150, 150, 150), (120, 230, 255)

# =====================================================================
# WHAT IS SENT
# =====================================================================


def packet(bit=None):
    """The 16 bytes of a command. bit: None = none, 0 to 7 = in byte 12, 8 to 15 = in byte 13. Wheels straight and throttle off, always: there is no way to ask for anything else."""
    two = 0 if bit is None else 1 << bit
    body = bytes((0x80, 0x80, 0x80, two & 255, two >> 8))       # steering, throttle, trim, and the two unknown ones
    check = 0
    for q in body:
        check ^= q
    return HEAD + body + bytes((check, 0x99))


def name(bit):
    """How this bit is called on the screen and in the text file"""
    return "nothing on" if bit is None else "byte %d = %02X" % (12 + bit // 8, 1 << bit % 8)


class Radio(threading.Thread):
    """Sends a command every 40 ms. A bit has to be asked for again and again: if the program hangs, it goes off."""

    def __init__(self, car):
        super().__init__(daemon=True)
        self.car, self.bit, self.until, self.on, self.errors, self.lock = car, None, 0.0, True, 0, threading.Lock()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.start()

    def hold(self, bit):
        """This bit for the next 0.3 s, None = no bit"""
        new, self.bit, self.until = bit != self.bit, bit, time.perf_counter() + HOLD_S
        if new:
            self.send()

    def send(self):
        with self.lock:
            try:
                self.sock.sendto(packet(self.bit if self.on and time.perf_counter() < self.until else None), self.car)
            except OSError:
                self.errors += 1

    def run(self):
        while self.on:
            self.send()
            time.sleep(EVERY_S)

    def off(self):
        """The last thing the car hears is 00 00, several times, because a packet can get lost"""
        self.on, self.bit = False, None
        for _ in range(10):
            self.send()
            time.sleep(0.02)


# =====================================================================
# WHAT THE CAMERA SEES
# =====================================================================


def look(img):
    """A picture as 16 x 9 fields in three colours, each a brightness in doublings. A camera that turns itself up moves all of them by the same number, a lamp does not."""
    return np.log2(cv2.resize(img, FIELDS, interpolation=cv2.INTER_AREA).astype(np.float32) + 8.0)


def change(a, b):
    """How different are two of them? The tenth of the fields that changed most counts (a lamp lights only a part of the picture), and half of what all have in common"""
    d = a - b
    all_ = float(np.median(d))
    d = np.abs(d - all_).ravel()
    return float(np.partition(d, -TENTH)[-TENTH:].mean()) + 0.5 * abs(all_)


def flicker(pictures):
    """How much the fields go up and down within one stretch of pictures"""
    return float(np.sort(np.std(pictures, 0).ravel())[-TENTH:].mean())


def alike(a, b):
    """+1: two changes look the same, -1: one is the opposite of the other, 0: they have nothing to do with each other"""
    a, b = (a - np.median(a)).ravel(), (b - np.median(b)).ravel()
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


class Finder:
    """Says which bit is on, and finds out from the pictures what it did. It knows no window and no network: a test can run it in made-up time."""

    def __init__(self):
        self.state, self.bit, self.since, self.first = "WAIT", None, 0.0, True      # WAIT = nobody has pressed the key yet, OFF, ON, END
        self.todo, self.tried, self.pressed = [], [], []        # bits still to try (None = none, only watching); what came out; what the user saw (key, bit)
        self.t_img, self.small, self.shifts = -99.0, None, deque(maxlen=8)
        self.seen, self.first_s, self.before, self.on, self.shot, self.shots = [], [], None, [], None, {}
        self.moved, self.early, self.lost = False, False, {}
        self.hand, self.hands = False, []                       # does the picture move with nothing on? Now, and in every stretch without a bit so far

    # ---- the way through the bits

    def start(self, t):
        self.__init__()
        self.todo = [None, *range(8), None, *range(8, 16)]
        self.state, self.since = "OFF", t

    def stop(self):
        """SPACE while it runs: nothing more is switched on"""
        self.state, self.bit = "END", None

    def press(self, key):
        """The user saw something himself. L = a light changed, W = the wheels turned. It belongs to the bit that is on or was on just now."""
        if self.state in ("ON", "OFF"):
            self.pressed.append((key, self.bit))
            self.moved |= key == "W"

    def picture(self, img, t):
        """A new picture came at time t (s)"""
        grey = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.small is not None:
            (x, y), sure = cv2.phaseCorrelate(self.small, grey, WINDOW)
            self.shifts.append((x * x + y * y) ** 0.5 if sure > 0.15 else 0.0)      # not sure: too dark to say
        self.small, self.t_img = grey, t
        if self.state in ("ON", "OFF"):
            fields = look(img)
            if t - self.since > SETTLE_S:
                self.seen.append(fields)
                self.shot = img
            else:
                self.first_s.append(float(fields.mean()))

    def moving(self):
        """Does the picture move faster than in a calm hand?"""
        return len(self.shifts) == self.shifts.maxlen and float(np.median(self.shifts)) > FAST

    def now(self, t):
        """Which bit is on at this moment? None = 00 00"""
        if self.state == "ON":
            if t - self.t_img > OLD_S or t - self.since >= ON_S and len(self.seen) < FEW:     # blind, or nearly: this bit once more, but not for ever
                self.lost[self.bit] = self.lost.get(self.bit, 0) + 1
                if self.lost[self.bit] < 3:
                    self.todo.insert(0, self.bit)
                self.switch("OFF", t)
                self.before = None
            elif self.moving() or self.moved:                   # is that the motor? Off at once
                self.moved, self.early = True, t - self.since < EARLY_S
                self.on = self.seen
                self.switch("OFF", t)
            elif t - self.since >= ON_S:
                self.on = self.seen
                self.shots.setdefault(self.bit, {})["on"] = self.shot
                self.switch("OFF", t)
        elif self.state == "OFF":
            self.hand |= t - self.since > SETTLE_S and self.moving()
            if t - self.t_img > OLD_S:
                self.switch("OFF", t)
                self.before = None                              # what was before the gap must not be compared with what comes after it
            elif t - self.since >= OFF_S and len(self.seen) >= FEW and (t - self.since > CALM_S or not self.moving()):
                self.next(t)
        return self.bit if self.state == "ON" else None

    def switch(self, state, t):
        if state == "OFF":                                      # the first moment after the bit went on, before the camera gets used to the light: brighter or darker?
            self.flash = max(self.first_s, default=0.0) + min(self.first_s, default=0.0)
        self.state, self.since, self.seen, self.first_s, self.hand = state, t, [], [], False

    def next(self, t):
        """A stretch without a bit is complete: it is the "after" of the last bit and the "before" of the next one"""
        off = np.mean(self.seen, 0), flicker(self.seen)
        self.hands.append(self.hand)
        if self.before is not None:
            self.judge(off)
        if not self.todo and self.first:
            self.first, self.todo = False, self.once_more()
        self.before, self.moved = off, False
        if not self.todo:
            return self.stop()
        self.bit = self.todo.pop(0)
        self.shots.setdefault(self.bit, {}).setdefault("off", self.shot)
        self.switch("ON", t)

    def once_more(self):
        """The bits that seemed to do something, strongest first, three times each, with "nothing on" in between. A hand that shook just then does not do it again."""
        some = sorted((q for q in self.tried if q["bit"] is not None and not self.bad(q["bit"]) and (q["moved"] or self.kind(q))), key=lambda q: -q["up"])[:MOST]
        return [w for _ in range(AGAIN) for w in ([q["bit"] for q in some] + [None] if some else [])]

    # ---- what did it do?

    def judge(self, off):
        """Compares before, on and after"""
        before, calm = self.before
        few = len(self.on) < FEW                                # the picture moved, so it was off again at once
        on = np.mean(self.on, 0) if not few else before
        self.tried.append(dict(bit=self.bit, moved=self.moved, early=self.early, up=change(on, before), back=change(on, off[0]), stays=change(off[0], before), blinks=0.0 if few else flicker(self.on),
                               calm=max(calm, off[1]), map=on - (before + off[0]) / 2, step=on - before, flash=self.flash - 2 * float(before.mean())))
        if self.bad(self.bit):
            self.todo = [b for b in self.todo if b != self.bit]                         # never again

    def bad(self, bit):
        """The picture moved twice while this bit was on, or the user saw the wheels turn"""
        return bit is not None and (("W", bit) in self.pressed or sum(q["moved"] for q in self.tried if q["bit"] == bit) >= 2)

    def restless(self):
        """The picture also moves with nothing on, or with three bits or more: that is the hand"""
        return bool(self.hands) and np.mean(self.hands) > 0.05 or len({q["bit"] for q in self.tried if q["moved"]}) >= 3

    def motor(self, bit):
        """The picture moved twice with this bit. Was it the motor? That one begins at once, every time, and only with its own bit"""
        return ("W", bit) in self.pressed or not self.restless() and all(q["early"] for q in self.tried if q["bit"] == bit and q["moved"])

    def noise(self):
        """So much changes without any lamp: hand, camera, clouds. And what changes with most of the bits is no lamp either: in a dark room this window itself lights the wall, and it looks different whenever a bit is on"""
        q = [q for q in self.tried[:18] if not q["moved"]]      # the first look: most bits do nothing
        return max(float(np.median([k["stays"] for k in q])), float(np.median([min(k["up"], k["back"]) for k in q])), LEAST) if q else LEAST

    def kind(self, q, clear=CLEAR):
        """What one try looks like. LIGHT: only while the bit is on. BUTTON: it stays when the bit is off again. BLINKS. Or nothing."""
        much = clear * self.noise()
        if q["moved"]:
            return ""
        if q["blinks"] > max(much, clear * q["calm"]):
            return "BLINKS"
        if min(q["up"], q["back"]) > max(much, 2 * q["stays"]):
            return "LIGHT"
        if min(q["up"], q["stays"]) > max(much, 2 * q["back"]):
            return "BUTTON"
        return ""

    def verdict(self, bit):
        """What this bit does: LIGHT, BUTTON, BLINKS, MOVES, NOT SURE, NO PICTURE, nothing, or - (not tried)"""
        T = [q for q in self.tried if q["bit"] == bit]
        if self.bad(bit):
            return "MOVES" if self.motor(bit) else "NOT SURE"
        if self.lost.get(bit, 0) >= 3:
            return "NO PICTURE"
        if not T:
            return "-"
        T = [q for q in T if not q["moved"]]
        K = [self.kind(q, 2.0) for q in T]                      # the first look was strict; now the same thing has to come back again and again
        for word in ("BLINKS", "LIGHT", "BUTTON"):
            same = [q for q, k in zip(T, K) if k == word]
            if len(same) >= AGAIN and len(same) >= 0.7 * len(T):
                M = [q["step" if word == "BUTTON" else "map"] for q in same]
                near = [alike(M[0], m) for m in M[1:]]
                if word == "BLINKS" or np.median(np.abs(near) if word == "BUTTON" else near) > 0.5:
                    return word
        return "NOT SURE" if any(map(self.kind, T)) or len(T) < 1 else "nothing"

    def where(self, bit):
        """In words: does it get brighter or darker, in which colour, in which part of the picture?"""
        T = [q for q in self.tried if q["bit"] == bit and not q["moved"]]
        if not T:
            return ""
        m = T[0]["step"] if self.verdict(bit) == "BUTTON" else np.mean([q["map"] for q in T], 0)
        more = sum(q["flash"] for q in (T[:1] if self.verdict(bit) == "BUTTON" else T)) > 0
        came = np.abs(m - np.sort(m.ravel())[m.size // 50 if more else -m.size // 50])           # so much light came or went, field by field, against the fields that got none
        c = [float(np.sort(came[..., k].ravel())[-14:].mean()) for k in range(3)]
        side = [float(np.sort(came[:, q].ravel())[-14:].mean()) for q in (slice(0, 5), slice(5, 11), slice(11, 16))]
        return "%s, %s, most %s" % ("BRIGHTER" if more else "DARKER", "in all colours" if min(c) > 0.5 * max(c) else "mostly " + COLOURS[int(np.argmax(c))],
                                    ("on the left side of the picture", "in the middle of the picture", "on the right side of the picture")[int(np.argmax(side))])

    def found(self):
        """The bits that change the light"""
        return [b for b in range(16) if self.verdict(b) in ("LIGHT", "BUTTON", "BLINKS")]

    def report(self):
        """The result as lines of text"""
        does = {"LIGHT": "the light changes as long as this bit is on", "BUTTON": "works like a push button: it changes the light, and that stays when the bit is off again", "BLINKS": "the light blinks as long as this bit is on"}
        good, out = self.found(), []
        for b in good:
            out += ["FOUND: %s" % name(b), "    %s (%s)" % (does[self.verdict(b)], self.where(b)), "    the whole command: %s" % packet(b).hex(" ")]
        if good:
            out += ["Look at before_and_on.png: left = before, right = while it was on. Is it really the lamp?"]
        if not good:
            out += ["NO BIT CHANGED THE LIGHT in the camera picture."]
        for b in range(16):
            if self.verdict(b) == "MOVES":
                out += ["NEVER USE %s: %s." % (name(b), "you saw the wheels turn" if ("W", b) in self.pressed else "the picture moved whenever it was on, that can be the motor")]
        out += ["", "Every bit:"] + ["    %-14s %-11s %s" % (name(b), self.verdict(b), self.strength(b)) for b in range(16)]
        out += ["", "You pressed: " + (", ".join("%s at %s" % ({"L": "L (light)", "W": "W (wheels)"}[k], name(b)) for k, b in self.pressed) or "nothing")]
        blank = [self.kind(q) for q in self.tried if q["bit"] is None]
        out += ["So much changes by itself, with nothing on: %.2f (small is good; 1.00 = twice as bright)" % self.noise()]
        if any(blank) or self.restless():
            out += ["THE PICTURE WAS RESTLESS: it also changed or moved with nothing on. Lay the car down and do it again."]
        if any(self.verdict(b) in ("NOT SURE", "NO PICTURE", "-") for b in range(16)):
            out += ["Not every bit is clear. Lay the car down so that nothing moves, and do it again."]
        if not good:
            out += ["That can mean: the car was not still enough (lay it on its back and do it again), the lamps shine where the camera cannot see it", "(did you see them yourself?), the room was too bright, or the lights are not switched with these two bytes at all."]
        return out

    def strength(self, bit):
        """How strong its changes were, in times of what happens by itself"""
        q = [min(q["up"], max(q["back"], q["stays"])) / self.noise() for q in self.tried if q["bit"] == bit and not q["moved"]]
        return "" if not q else "%s times what changes by itself" % " ".join("%.1f" % k for k in q)


WINDOW = cv2.createHanningWindow((160, 90), cv2.CV_32F)


class Camera(threading.Thread):
    """Always keeps only the newest picture, as in race_car.py"""

    def __init__(self, source):
        super().__init__(daemon=True)
        self.source, self.img, self.t, self.n, self.on = source, None, -99.0, 0, True
        self.start()

    def put(self, img):
        self.img, self.t = img, time.perf_counter()
        self.n += 1

    def run(self):
        if self.source.startswith("shm:"):                      # only for testing: pictures of a made-up car
            return self.made_up()
        while self.on:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
            good = time.perf_counter()
            while self.on and cap.isOpened() and time.perf_counter() - good < 2.5:
                ok, img = cap.read()
                if ok:
                    good = time.perf_counter()
                    self.put(img if img.shape[:2] == (360, 640) else cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
                else:
                    time.sleep(0.01)
            cap.release()
            time.sleep(0.5)

    def made_up(self):
        s = shared_memory.SharedMemory(name=self.source[4:])
        num, buf, last = np.ndarray((2,), np.int64, s.buf, 0), np.ndarray((360, 640, 3), np.uint8, s.buf, 16), 0
        while self.on:
            if int(num[0]) != last:
                last = int(num[0])
                self.put(buf.copy())
            time.sleep(0.001)


# =====================================================================
# THE WINDOW
# =====================================================================


def text(img, words, x, y, size, colour=WHITE, thick=None, right=None):
    """Writes words, smaller if they would reach beyond "right" (or the edge of the picture)"""
    thick = thick or max(1, round(size * 2))
    wide = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, thick)[0][0]
    size *= min(1.0, ((right or img.shape[1]) - x - 10) / max(wide, 1))
    cv2.putText(img, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, thick, cv2.LINE_AA)


STEPS = ("After the race, not before it!", "1  Wheels in the air:", "    on its back (best) or in hand", "2  Its front 10 to 20 cm before", "    a white wall or white paper,", "    away from this screen", "3  Room as dark as you can", "4  Press SPACE, hold it still 90 s", "",
         "Look at the lamps yourself too:", "press L when a light changes,", "press W when a wheel turns")
SIGN = {"LIGHT": "LIGHT !!", "BUTTON": "LIGHT !! (button)", "BLINKS": "LIGHT !! (blinks)", "MOVES": "MOVES, never use", "NOT SURE": "not sure ?", "NO PICTURE": "no picture", "nothing": "nothing"}


def draw(finder, camera, why, t):
    """The whole window, 1280 x 720. Everything is a word, nothing is only a colour."""
    out, late = np.zeros((720, 1280, 3), np.uint8), t - camera.t > OLD_S
    s, b = finder.state, finder.bit
    if s == "WAIT" and late:                                    # at the end the result stays, also when the car is switched off
        big, small = "NO PICTURE", why
    elif s == "WAIT":
        big, small = "WHEELS IN THE AIR !", "Hold the car in your hand or lay it on its back. An unknown bit might start the motor."
    elif s == "END":
        good = finder.found()
        big = "LIGHT: " + " and ".join(name(q) for q in good) if good else "NO LIGHT FOUND"
        small = "Written into the folder Results. Now switch the car off and on again. SPACE = once more, Q = quit"
    else:
        big = "TRYING  " + name(b) if s == "ON" else "PICTURE MOVES, HOLD STILL" if finder.moving() else "NO PICTURE, waiting" if late else "00 00  (nothing on)"
        small = "%s, %d more to try.   SPACE = stop   L = I saw a light change   W = the wheels turned" % ("Second look" if not finder.first else "First look", len(finder.todo))
    text(out, big, 20, 78, 2.4, WHITE, 5)
    text(out, small, 20, 122, 0.85, WHITE, 2)
    if camera.img is not None:
        out[140:140 + 495, 0:880] = cv2.resize(camera.img, (880, 495), interpolation=cv2.INTER_AREA)
    if s == "WAIT":
        for k, words in enumerate(STEPS):
            text(out, words, 900, 175 + 42 * k, 0.8, WHITE, 2)
        text(out, "Q = quit" if late else "SPACE = START        Q = quit", 20, 690, 1.3, WHITE, 3)
        return out
    if s == "END":
        text(out, "%s: %s" % (name(good[0]), finder.where(good[0])) if good else "Once more, with the car lying still, not in your hand. L = I saw a light change", 20, 680, 0.8, WHITE, 2, 885)
    else:
        text(out, "Wheels straight, throttle off, all the time. If a wheel turns: SPACE", 20, 680, 0.8, WHITE, 2, 885)
    done = {q["bit"] for q in finder.tried} | set(finder.lost)
    for k in range(16):
        y = 172 + k * 34 + (k // 8) * 14
        on = s == "ON" and b == k
        if on:
            cv2.rectangle(out, (890, y - 25), (1275, y + 9), WHITE, 2)
        word = "ON NOW" if on else SIGN.get(finder.verdict(k), "") if k in done and (s == "END" or finder.verdict(k) != "nothing") else "nothing" if k in done else ""
        cv2.putText(out, "%s  %s" % (name(k), word), (898, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, LIGHT if "!!" in word else WHITE if word else GREY, 2, cv2.LINE_AA)
    return out


def save(folder, finder, where):
    """The result as text, and what the camera saw before and while a bit was on, side by side"""
    lines = ["LIGHT TEST of %s, car at %s" % (time.strftime("%d %b %Y, %H:%M"), where), ""] + finder.report()
    (folder / "result.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best = sorted((q for q in finder.tried if q["bit"] is not None), key=lambda q: -min(q["up"], max(q["back"], q["stays"])))
    rows = []
    for b in dict.fromkeys(finder.found() + [q["bit"] for q in best]):
        two = finder.shots.get(b, {})
        if two.get("on") is not None and two.get("off") is not None and len(rows) < 4:
            pair = np.hstack([two["off"], two["on"]])
            cv2.rectangle(pair, (0, 0), (pair.shape[1], 30), (0, 0, 0), -1)
            text(pair, "%s: %s" % (name(b), finder.verdict(b)), 8, 22, 0.7)
            rows.append(pair)
    if rows:
        cv2.imwrite(str(folder / "before_and_on.png"), np.vstack(rows))
    return lines


# =====================================================================
# THE PROGRAM
# =====================================================================


def only_one(door):
    """Two open car windows fight over the car. This one closes the other one, by the same door as Race Car, and lets itself be closed the same way."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(40):
        try:
            s.bind(("127.0.0.1", door))
            s.setblocking(False)
            return s
        except OSError:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as knock:
                knock.sendto(b"close", ("127.0.0.1", door))
            time.sleep(0.1)
    print("Another car window is open and does not close. Close it by hand.", flush=True)
    sys.exit(1)


def told_to_close(s):
    try:
        return s.recv(16) == b"close"
    except OSError:
        return False


def when_black_window_closes(what):
    """Its X (or Ctrl+C) ends the program at once. So what() runs first."""
    try:
        call = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_ulong)(lambda kind: (what(), 1)[1])
        ctypes.windll.kernel32.SetConsoleCtrlHandler(call, 1)
        return call                                             # must be kept as long as the program runs
    except Exception:
        return None


def why_no_picture(car):
    """The likely reason, looked up on this laptop. Nothing is sent for it."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(car)
            mine = s.getsockname()[0]
    except OSError:
        mine = "none"
    if car[0].split(".")[:2] != mine.split(".")[:2]:
        return "The laptop is not on the WiFi of the car. Pick it in Windows and wait here."
    return "Right WiFi. Close phone apps, switch the car off, wait 5 seconds, switch it on."


def main(source="rtsp://172.16.11.1/live/ch00_1", address="172.16.11.1", port=23458):
    """The arguments are only for testing with a made-up car on this laptop"""
    car = address, int(port)
    door = only_one(int(os.environ.get("CAR_DOOR", "47123")))
    radio, camera, finder = Radio(car), Camera(source), Finder()
    keep = when_black_window_closes(radio.off)  # noqa: F841
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(TITLE, 1280, 720)
    last, folder, film, rows, why, t_why, t_draw = 0, None, None, [], "", -99.0, -99.0
    try:
        while True:
            t = time.perf_counter()
            if camera.n != last:
                last, img, t_img = camera.n, camera.img, camera.t
                finder.picture(img, t_img)
                if film is not None:
                    film.write(img)
                    rows.append(("%.3f" % t_img, last, finder.state, name(finder.bit if finder.state == "ON" else None), "%.2f" % (finder.shifts[-1] if finder.shifts else 0.0), *("%.1f" % q for q in cv2.mean(img)[:3])))
            radio.hold(finder.now(t))
            if film is not None and finder.state == "END":      # finished or stopped: write everything down
                film.release()
                film = None
                with open(folder / "every_picture.csv", "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerows([("time", "picture", "state", "on", "moved", *COLOURS), *rows])
                print("\n" + "\n".join(save(folder, finder, address)) + "\n\nWritten into %s" % folder, flush=True)
            if t - t_why > 2.0 and t - camera.t > OLD_S:
                why, t_why = why_no_picture(car), t
            if t - t_draw > 0.05:
                cv2.imshow(TITLE, draw(finder, camera, why, t))
                t_draw = t
            key = cv2.waitKey(4) & 255
            if key == 32 and finder.state in ("ON", "OFF"):
                finder.stop()
            elif key == 32 and t - camera.t < OLD_S:
                folder = Path(__file__).resolve().parent / "Results" / time.strftime("Light_Test_%Y%m%d_%H%M%S")
                folder.mkdir(parents=True, exist_ok=True)
                film, rows = cv2.VideoWriter(str(folder / "film.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 360)), []
                finder.start(t)
            elif key in b"lL\xea\xda":                          # the same keys with a Hebrew keyboard
                finder.press("L")
            elif key in b"wW'":
                finder.press("W")
            elif key in b"qQ/" or told_to_close(door) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        radio.off()
        camera.on = False
        if film is not None:
            film.release()
    print("The end: 00 00 was sent.", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
