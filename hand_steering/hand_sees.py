"""What the car's camera sees while a person drives: signs, the lamp of a traffic light, people, cones, other things. Only for the window: nothing here steers or stops the car.

    sees = Sees(lens); sees.put(img, t, v)          the newest picture of the car (640 x 360), its time (s) and the speed (cm/s)
    sees.things(t)                                  [("STOP", 24.0), ("PERSON", 19.0), ...]: name and distance (cm)

It takes the eyes that are there already: signs/signs.py reads the signs, race_car/other.py and small.py find what stands on the road. By hand nobody follows the lines, so only the strip straight
before the car is looked at, which opens like the light of a lamp. When something here fails, the window goes on without names."""
import math
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EVERY_S = 0.05                                           # so often it looks, once for things and once for signs. Things need a look every 0.12 s: other.py must see two legs 4 times in 0.45 s before it says that it is a person
KEEP_S = 0.6                                             # a name stays so long after it was seen last
AGREE = 2                                                # so many looks must say the same name before it is shown
HALF, OPENS, LONG, STEP = 4.0, 0.3, 40.0, 2.0            # the strip: half as wide at the car, so much wider with every cm, so long, a point every so many cm
SAME_CM = 8.0                                            # an OBJECT so near to a thing with a name is the same thing
LENS_AT = 3.0                                            # the lens is so far before the back axle (cm): distances are told from the lens
PAINT = 0.12                                             # so much of a car is painted
NAMES = dict(human="PERSON", car="CAR")
LAMPS = dict(light_red="RED: STAND", light_yellow="YELLOW: WAIT", light_green="GREEN: GO")


def strip(way):
    """The road that is looked at: straight on. way: cm driven so far"""
    s = np.arange(4.0, LONG + 0.1, STEP)
    mid, left, right = (np.stack([s, d * (HALF + OPENS * s)], 1).astype(np.float32) for d in (0.0, 1.0, -1.0))
    return dict(mid=mid, left=left, right=right, known=LONG, start=4.0, step=STEP, at=way, ring=None, sight=1.0)


def cone(img, box):
    """Is a small thing a traffic cone? Red or orange, and at its top narrower than at its foot"""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    part = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if part.shape[0] < 6 or part.shape[1] < 4:
        return False
    h, s, v = cv2.split(cv2.cvtColor(part, cv2.COLOR_BGR2HSV))
    rows = (((h < 14) | (h > 168)) & (s > 110) & (v > 60)).sum(1)
    rows = rows[rows > 0]
    if len(rows) < 5 or rows.sum() < 0.12 * part.shape[0] * part.shape[1]:
        return False
    n = max(len(rows) // 3, 1)
    return rows[:n].mean() < 0.75 * rows[-n:].mean()


def painted(img, box):
    """Has the lower half of the box a strong colour, as the paint of a car? The shoe of somebody beside the board and the edge of the paper have none (drives of 28 Dec 2026)"""
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    part = img[max((y0 + y1) // 2, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if not part.size:
        return False
    _, s, v = cv2.split(cv2.cvtColor(part, cv2.COLOR_BGR2HSV))
    return ((s > 120) & (v > 80)).mean() > PAINT


class Sees:
    def __init__(self, lens, start=True):
        """start: look in the background, and get the eyes ready there too: that takes 3 s"""
        self.lens, self.new, self.shown, self.votes, self.way, self.t, self.on = lens, None, {}, {}, 0.0, None, True
        self.bell, self.reader, self.others, self.turn = threading.Event(), None, None, 0
        self.signs = []                                  # where in the picture signs were seen, and when: a sign is not a thing on the road
        if start:
            threading.Thread(target=self.run, daemon=True).start()
        else:
            self.wake()

    def wake(self):
        """Gets the eyes ready"""
        try:
            sys.path += [str(q) for q in (HERE.parent / "signs", HERE.parent / "race_car") if q.exists() and str(q) not in sys.path]
            from cards import WORDS
            from signs import Reader
            self.words, self.reader = WORDS, Reader(self.lens)
        except Exception as e:
            self.without("signs", e)
        try:
            from other import Others
            from small import Small
            others = Others()
            others.small = Small()
            self.others = others
        except Exception as e:
            self.without("things on the road", e)

    @staticmethod
    def without(what, e):
        print("No names of %s in the window (%s: %s). Driving goes on." % (what, type(e).__name__, e), flush=True)

    def put(self, img, t, v=0.0):
        """v: + = forwards. The picture is not changed"""
        if self.t is not None:
            self.way += float(v) * min(max(t - self.t, 0.0), 0.5)
        self.t = t
        self.new = img, t, self.way
        self.bell.set()

    def run(self):
        # Not with a lower priority: on a busy laptop that made a look 10 times slower (13 -> 115 ms), and python has one lock for all threads, so the driving would have to wait for it
        self.wake()
        while self.on and (self.reader or self.others):
            self.bell.wait()
            self.bell.clear()
            began = time.perf_counter()
            self.next_look()
            time.sleep(max(EVERY_S - (time.perf_counter() - began), 0.01))

    def next_look(self):
        """Signs and things by turns: so no look takes long and the hands stay quick"""
        self.turn += 1
        self.look(*self.new, signs=self.turn % 2 == 0, things=self.turn % 2 == 1)

    def look(self, img, t, way, signs=True, things=True):
        now = []
        if signs and self.reader is not None:
            try:
                for q in self.reader.read(img):
                    if self.agreed(q.name, t):
                        self.signs = [k for k in self.signs if t - k[1] < KEEP_S] + [(q.box[0] + q.box[2] / 2, t)]
                        now.append((LAMPS.get(q.name) or self.words.get(q.name, q.name.upper()), math.hypot(q.ahead, q.left)))
            except Exception as e:
                self.reader = self.without("signs", e)
        if things and self.others is not None:
            try:
                for z in self.others.look(img, t, self.lens, strip(way)):
                    x0, _, x1, _ = z["box"]
                    if any(x0 < u < x1 and t - seen < KEEP_S for u, seen in self.signs):      # a sign on the road is a sign, not a thing
                        continue
                    kind = z.get("kind", "car")
                    word = NAMES["human"] if kind == "human" else "CONE" if cone(img, z["box"]) else NAMES["car"] if kind == "car" and painted(img, z["box"]) else "OBJECT"
                    if self.agreed(word, t):
                        now.append((word, float(z["ahead"]) - LENS_AT))
            except Exception as e:
                self.others = self.without("things on the road", e)
        shown = {k: q for k, q in self.shown.items() if t - q[1] < KEEP_S}
        for word, cm in sorted(now, key=lambda q: -q[1]):      # of two with the same name the nearer one is told
            shown[word] = cm, t
        if any(word in shown and abs(shown[word][0] - shown["OBJECT"][0]) < SAME_CM for word in ("CONE", *NAMES.values()) if "OBJECT" in shown):
            shown.pop("OBJECT")                          # it has got its name now
        self.shown = shown

    def agreed(self, name, t):
        """Has this name been said often enough in the last moments?"""
        self.votes[name] = [k for k in self.votes.get(name, ()) if t - k < KEEP_S] + [t]
        return len(self.votes[name]) >= AGREE

    def things(self, t):
        return [(word, cm) for word, (cm, seen) in list(self.shown.items()) if t - seen < KEEP_S]