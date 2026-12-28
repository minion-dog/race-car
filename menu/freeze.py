"""Says it when the camera picture stands still: the car then drives without seeing. Only the window; nothing here steers the car.

The race window draws only when a new picture comes. So this looks at the clock in between (the window asks for a key all the time) and draws the message over the last picture."""
import time

import cv2

import look
import race_car
import ui

STILL_S, AFTER_S = 0.4, 3.0                                          # so long without a new picture; so long it is said afterwards


def plate(img, words):
    """Under the word at the top, above the big WARNING"""
    wide = cv2.getTextSize((1280, 720), words, (0, 0), ui.SANS, 24, 700)[2] + 90
    x = 640 - wide // 2
    ui.glass(img, x, 108, wide, 44, ui.NIGHT, 0.92, ui.YELLOW)
    cv2.rectangle(img, (x + 18, 120), (x + 24, 140), ui.YELLOW, -1)      # the sign for pause: two bars
    cv2.rectangle(img, (x + 30, 120), (x + 36, 140), ui.YELLOW, -1)
    ui.text(img, words, x + 52, 139, 24, ui.WHITE, 700, "left")
    return img


class Freeze:
    def __init__(self):
        self.t, self.img, self.long, self.until, self.told = None, None, 0.0, 0.0, 0.0

    def new(self, out, kind, now):
        """Something is drawn: out is what the window shows. kind: drive, wait, or None = the race window itself says that there is no picture"""
        if kind is None:
            self.img = None
            return
        driving = kind == "drive"
        if driving and self.t is not None and now - self.t > STILL_S:
            self.long, self.until = now - self.t, now + AFTER_S
        self.t, self.img = (now, out.copy()) if driving else (None, None)
        if driving and now < self.until:
            plate(out, "THE CAMERA PICTURE STOOD STILL FOR %.1f s" % self.long)

    def between(self, now):
        """No new picture. What to show now, or None"""
        if self.t is None or self.img is None or now - self.t < STILL_S or now - self.told < 0.1:
            return None
        self.told = now
        return plate(self.img.copy(), "THE CAMERA PICTURE STANDS STILL   %.1f s" % (now - self.t))


state = Freeze()


def watch(Look):
    """The same window that also looks at the clock"""
    class Watching(Look):
        def draw(self, img, head, color, second, third="", marks=(), road=None, live=None, **more):
            out = super().draw(img, head, color, second, third, marks, road, live, **more)
            if live is None or live["now" if live["kind"] == "drive" else "kind"] != 1.0:      # the first drawings, before a car drives, have an invented clock
                state.new(out, live and live["kind"], time.perf_counter())
            return out
    return Watching


class Eyes:
    """cv2 for the race window: the same in everything, but while it waits for a key it looks whether the picture stands still"""

    def __getattr__(self, name):
        return getattr(cv2, name)

    def waitKey(self, ms=0):
        try:
            img = state.between(time.perf_counter())
            if img is not None:
                cv2.imshow(race_car.TITLE, img)
        except Exception:
            state.t = None                                           # a mistake here must not disturb the race
        return cv2.waitKey(ms)


def start():
    look.Look, race_car.cv2 = watch(look.Look), Eyes()