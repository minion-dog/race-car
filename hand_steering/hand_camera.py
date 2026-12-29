"""The camera of the laptop and what it sees of the two hands: opened only when the person says so, looked at in a thread of its own. Hand Car (hand_car.py) and the simulator use it.
No picture is saved or sent anywhere."""
import math
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")      # else some cameras need half a minute to start
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import hand_eyes as he  # noqa: E402
import hand_stick as hs  # noqa: E402

HERE = Path(__file__).resolve().parent
GONE_S, N_S = 0.3, 0.2                                   # hands not seen for so long: stop. So long the stick must be in N before the hands may drive
WAIT_S = 6.0                                             # so long a camera may need for its first picture
NEW_S, CALM = 1.5, (0.02, 0.10)                          # the hands may not drive yet and both are held still for so long: this place is the new middle. Still = moved less than this share of the picture, changed its size by less than this share


class HandCamera(threading.Thread):
    """The camera of the laptop, and what it sees. It is opened only after switch(), and closed again by the next switch()"""

    def __init__(self, source=0):
        super().__init__(daemon=True)
        self.source, self.on, self.alive, self.word, self.lock = source, False, True, "", threading.Lock()
        self.eyes, self.again, self.locked, self.calm = he.HandEyes(), False, True, []      # locked: the hands may not drive yet; calm: the last places of both hands
        self.news, self.t_note, self.both, self.all = "", 0.0, 0, 0
        self.forget()
        self.start()

    def forget(self):
        self.wheel, self.stick, self.t_seen, self.n_since, self.view = hs.Wheel(), hs.Stick(), -9.0, None, None

    def switch(self):
        self.on, self.word = not self.on, "THE CAMERA STARTS ..."

    def learn_again(self):
        self.again = True

    def order(self, now):
        """(steering, gear, has the stick been in N for a moment?), or None when the hands were not seen for 0.3 s"""
        with self.lock:
            if not self.on or now - self.t_seen > GONE_S:
                return None
            return self.wheel.turn, self.stick.gear, self.n_since is not None and self.t_seen - self.n_since >= N_S

    def run(self):
        while self.alive:
            if self.on:
                try:
                    self.look()
                except Exception as e:                   # a mistake in here: no hands are seen any more, so the car stops. The keys go on
                    self.word, self.on = "MISTAKE IN THE PROGRAM: %s: %s" % (type(e).__name__, e), False
            time.sleep(0.03)

    def open(self):
        """The camera, or None. Windows has two ways to it, not every camera likes both"""
        for way in (cv2.CAP_DSHOW, cv2.CAP_MSMF) if isinstance(self.source, int) else (cv2.CAP_ANY,):
            cap, begin = cv2.VideoCapture(self.source, way), time.perf_counter()
            if isinstance(self.source, int):
                for what, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
                    cap.set(what, value)
            while cap.isOpened() and self.on and time.perf_counter() - begin < WAIT_S:
                if cap.read()[0]:
                    return cap
                time.sleep(0.02)
            cap.release()
        return None

    def look(self):
        """From opening the camera to closing it"""
        cap = self.open()
        if cap is None:
            self.word, self.on = "NO PICTURE FROM THE LAPTOP'S CAMERA. Does another program use it? Is it switched off?", False
            return
        with self.lock:
            self.forget()
            self.eyes.learn_again()
        self.word, good, begin, n = "", time.perf_counter(), time.perf_counter(), 0
        try:
            while self.on and self.alive:
                ok, img = cap.read()
                t = time.perf_counter()
                if not ok:
                    if t - good > 2.0:
                        self.word, self.on = "THE LAPTOP'S CAMERA GIVES NO PICTURES ANY MORE. Press C", False
                    time.sleep(0.01)
                    continue
                good, n = t, n + 1
                self.take(img, t)
                if not isinstance(self.source, int):     # only for testing: a film at its own speed
                    time.sleep(max(0.0, begin + n / 30 - time.perf_counter()))
        finally:
            cap.release()
            with self.lock:
                self.forget()

    def take(self, img, t):
        """One picture"""
        if img.shape[1] > 640:
            img = cv2.resize(img, (640, round(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        if self.again:
            self.again = False
            self.eyes.learn_again()
            with self.lock:
                self.forget()
        if not self.eyes.see(img, t):
            return
        self.word = "THE PICTURE IS BLACK. Is the cover of the camera open?" if img[::8, ::8].mean() < 6 else ""
        with self.lock:
            self.view = self.eyes.view
            if self.eyes.state == "FOLLOW" and self.eyes.found[0] and self.eyes.found[1]:
                if t - self.t_seen > GONE_S:             # they were gone: begin anew, nothing of before counts
                    self.wheel, self.stick, self.n_since = hs.Wheel(), hs.Stick(), None
                self.middle(t)
                self.wheel.see(self.eyes.found[0], self.eyes.rest[0], t)
                self.stick.see(self.eyes.found[1], t)
                self.n_since = None if self.stick.row else t if self.n_since is None else self.n_since
                self.t_seen = t
        if isinstance(self.source, int):                 # not for the films of the tests
            self.note(img, t)

    def middle(self, t):
        """While the hands may not drive: both held still = here the wheel stands straight now, also when the person has moved. The boxes of the gears never move"""
        now = [q[:3] for q in self.eyes.found]
        if not self.locked:
            self.calm = []
            return
        still = lambda old: all(math.hypot(a[0] - b[0], a[1] - b[1]) < CALM[0] and abs(math.log(a[2] / b[2])) < CALM[1] for a, b in zip(now, old))
        self.calm = [q for q in self.calm if q[0] > t - NEW_S - 0.3]
        if self.calm and (t - self.calm[-1][0] > GONE_S or not still(self.calm[0][1])):
            self.calm = []
        self.calm.append((t, now))
        if t - self.calm[0][0] < NEW_S:
            return
        x, y, r = (float(np.median([q[1][0][k] for q in self.calm])) for k in range(3))
        self.eyes.rest[0] = self.eyes.rest[0]._replace(x=x, y=y, r=r)
        self.wheel, self.calm = hs.Wheel(), []

    def note(self, img, t):
        """Numbers into hands.txt, never a picture: so it can be understood afterwards why hands were not found in a real room. A line for every step, and every 2 s while it follows the hands"""
        eyes = self.eyes
        self.both, self.all = self.both + (self.t_seen == t), self.all + 1
        news = "%s %s" % (eyes.state, eyes.hint if t < eyes.wait else "")
        if news == self.news and (eyes.state != "FOLLOW" or t - self.t_note < 2.0):
            return
        text = "%s %s | brightness %.0f noise %.1f sure %.2f | learned as %s, sizes %s | both hands in %d of %d pictures, places %s | wheel %.1f cm, stick at %.2f up %.2f gear %d\n" % (
            time.strftime("%d.%m. %H:%M:%S"), news, img[::8, ::8].mean(), eyes.noise, eyes.sure, "/".join(eyes.ways), [round(float(q.r), 3) for q in eyes.rest if q], self.both, self.all,
            [tuple(round(float(v), 3) for v in q[:3]) for q in eyes.found if q], self.wheel.cm, self.stick.x, self.stick.up, self.stick.gear)
        self.news, self.t_note, self.both, self.all = news, t, 0, 0
        try:
            with open(HERE / "hands.txt", "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:                                  # nothing may be written in this folder: then without it
            pass
