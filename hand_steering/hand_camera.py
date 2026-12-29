"""The camera of the laptop and what it sees of the two hands: opened only when the person says so, looked at in a thread of its own. Hand Car (hand_car.py) and the simulator use it.
No picture is saved or sent anywhere."""
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")      # else some cameras need half a minute to start
import cv2  # noqa: E402

import hand_eyes as he  # noqa: E402
import hand_stick as hs  # noqa: E402

HERE = Path(__file__).resolve().parent
GONE_S, N_S = 0.4, 0.2                                   # the wheel hand not seen for so long: the car stops. So long the stick must be in N before the hands may drive
WAIT_S = 6.0                                             # so long a camera may need for its first picture


class HandCamera(threading.Thread):
    """The camera of the laptop, and what it sees. It is opened only after switch(), and closed again by the next switch()"""

    def __init__(self, source=0):
        super().__init__(daemon=True)
        self.source, self.on, self.alive, self.word, self.lock = source, False, True, "", threading.Lock()
        self.eyes, self.again = he.HandEyes(), False
        self.news, self.t_note, self.both, self.all = "", 0.0, 0, 0
        self.forget()
        self.start()

    def forget(self):
        self.wheel, self.stick, self.t_seen, self.n_since, self.view = hs.Wheel(), hs.Stick(), -9.0, None, None

    def switch(self):
        self.on, self.word = not self.on, "THE CAMERA STARTS ..."

    def learn_again(self):
        """Both hands take hold anew, where they are now, and the stick is in N"""
        self.again = True

    def order(self, now):
        """(steering, gear, has the stick been in N for a moment?), or None: the wheel hand has let go or is not seen. The gear stays in when only the stick hand is gone"""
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
            self.eyes.forget()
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
            self.eyes.forget()
            with self.lock:
                self.forget()
        if not self.eyes.see(img, t):
            return
        self.word = "THE PICTURE IS BLACK. Is the cover of the camera open?" if img[::8, ::8].mean() < 6 else ""
        with self.lock:
            self.view, (left, right) = self.eyes.view, self.eyes.found
            if right:
                self.stick.see(right, t)
            if left and self.wheel.see(left, t) and self.stick.grip.rest:
                self.eyes.state = "FOLLOW"               # both have taken hold once: from here on the left one is enough
                self.t_seen = t
                self.n_since = None if self.stick.gear or self.stick.row else t if self.n_since is None else self.n_since
        if isinstance(self.source, int):                 # not for the films of the tests
            self.note(img, t)

    def note(self, img, t):
        """Numbers into hands.txt, never a picture: so it can be understood afterwards why hands were not found in a real room. A line for every step, and every 2 s"""
        eyes = self.eyes
        self.both, self.all = self.both + (None not in eyes.found), self.all + 1
        if eyes.state == self.news and t - self.t_note < 2.0:
            return
        text = "%s %s | brightness %.0f | both hands in %d of %d pictures, places %s | wheel %.1f cm, stick at %.2f up %.1f cm gear %d\n" % (
            time.strftime("%d.%m. %H:%M:%S"), eyes.state, img[::8, ::8].mean(), self.both, self.all, [tuple(round(float(v), 3) for v in q[:3]) for q in eyes.found if q], self.wheel.cm, self.stick.x, self.stick.up, self.stick.gear)
        self.news, self.t_note, self.both, self.all = eyes.state, t, 0, 0
        try:
            with open(HERE / "hands.txt", "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:                                  # nothing may be written in this folder: then without it
            pass
