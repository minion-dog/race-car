"""The new overlay of the simulator in the window of the real race: the planned path in the colours of its speed, the red and white walls, the glass wheels.

    import race_overlay; race_overlay.put_in(look, night=False)      before anybody makes a look.Look

First lap: also a frame round every dash it finds. As soon as it knows the board (the road is closed): only the road, nothing else, so that the picture stays clean.
With night=True the window shows the bright picture that the driver sees, and says whether the night eyes are on.
Only the window: nothing in here steers. When something fails, the window goes on with its usual picture."""
import time

import cv2
import numpy as np

import ui

MOST_MS, AFTER = 24.0, 40                                   # the camera gives a picture every 37 ms, and the driving needs the laptop too: when the overlay alone takes longer than this on the average of so many pictures, it does less


def seen(marks, road, info):
    """What the race program tells its window -> what detection.Look wants to know"""
    mid, line, car, closed, edges, _ = road or (None, None, None, False, [], [])
    closed, edges = bool(closed), list(edges or [])
    out = dict(closed=closed, edges=edges if closed else edges[-2:], pose=car, plan=line)      # open road: the last two are the edges of the piece it is on
    if not closed:
        out["marks"] = (marks or ((), ()))[0]
    if info and "tilt" in info:
        from lane import LENS
        out["lens"] = (*LENS[:4], info["tilt"], info["roll"], LENS[6], info["yaw"])
    return out


def put_in(look, night=False):
    """From now on look.Look draws the new overlay"""
    usual = look.Look

    class Overlay(usual):
        def __init__(self):
            self.paint = self.eyes = self.wheels = None
            self.known, self.now, self.took, self.less, self.n = False, (None, None), 0.0, 0, 0
            try:
                import detection
                import wheels
                self.paint, self.wheels = detection.Look(), wheels
                if night:
                    from night import Night
                    self.eyes = Night()
            except Exception as e:
                self.without(e)
            super().__init__()                               # it draws everything once

        def without(self, e):
            self.paint = None
            print("The usual picture instead of the new overlay (%s: %s). The race goes on." % (type(e).__name__, e), flush=True)

        def enough(self, ms):
            """A slow laptop: first without the walls, then the usual picture"""
            self.took, self.n = self.took + (ms - self.took) / AFTER, self.n + 1
            if self.n > 2 * AFTER and self.took > MOST_MS:
                self.less, self.n, self.took = self.less + 1, 0, 0.0
                print("This laptop is busy: the overlay goes on %s." % ("without the walls" if self.less == 1 else "as the usual picture"), flush=True)

        def picture(self, img, marks):
            road, live = self.now
            if self.paint is None or live is None or self.less > 1:
                return super().picture(img, marks)
            try:
                begin, info = time.perf_counter(), live.get("info") or {}
                if self.eyes is not None and info.get("night"):
                    img = self.eyes.brighter(img, self.eyes_level(img))
                out = cv2.resize(img, (look.W, look.H), interpolation=cv2.INTER_LINEAR)
                q = seen(marks, road, info)
                self.known = q["closed"]
                if self.less:
                    self.paint.wall = lambda *_: []
                self.paint.draw(out, q)
                steer = (live["steer"] - 128) / 64 if live["kind"] == "drive" else 0.0
                self.wheels.draw(out, steer=min(max(steer, -1.0), 1.0))
                self.enough((time.perf_counter() - begin) * 1e3)
                return out
            except Exception as e:
                self.without(e)
                return super().picture(img, marks)

        @staticmethod
        def eyes_level(img):
            from night import level
            return level(img)

        def draw(self, img, head, color, second, third="", marks=(), road=None, live=None, **more):
            self.now = road, live
            out = super().draw(img, head, color, second, third, marks, road, live, **more)
            if self.eyes is not None and live is not None and img is not None:
                on, light = bool((live.get("info") or {}).get("night")), int(np.max(self.eyes_level(img)[1:]))
                words = "NIGHT EYES ON" if on else "NIGHT EYES WAIT FOR THE DARK   light %d, they start below 75" % light
                wide = 210 if on else 500
                ui.glass(out, 640 - wide // 2, 118, wide, 28, ui.NIGHT, 0.85)
                ui.text(out, words, 640, 138, 16, ui.WHITE, 650, "center")
            return out

    look.Look = Overlay
    return Overlay