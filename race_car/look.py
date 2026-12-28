"""The racing-game look of the race window: the instruments of the simulator (hud.py) over the live picture of the car's camera.
Only the window: the driving part runs in another process and knows nothing of it. When something here fails, race_car.py goes on with its plain window."""
import math
import time

import cv2
import numpy as np

import ui
from hud import Hud

W, H, RACE_S, NOSE = 1280, 720, 60.0, 7.0                  # the window; the race; the start line lies at the nose of the car, so far before its rear axle (cm)
SAYS = {"LEARN": "WARM-UP", "FIND": "FINDS ITS PLACE", "STOPPING": "READY", "MAP READY": "READY", "HOLD": "FROM MEMORY", "BLIND": "FROM MEMORY", "NO LINE": "LOST", "BACK": "PULLS BACK", "STOP": "READY"}
WARN = {"WRONG WAY": ("TURN THE CAR", 0.0), "BACK": ("PULLS BACK", 0.0), "NO LINE": ("I DO NOT SEE THE ROAD", 0.5), "HOLD": ("LINE GONE", 0.5)}      # word of the program: the big red warning, and after so many seconds of it
PLATE_S = 3.0                                              # the big warning stays so long at most, then the picture can be seen again
KEYS = ("W", "warm-up lap"), ("G", "race"), ("SPACE", "stop"), ("N", "another board"), ("A", "automatic speed"), ("1 - 6", "fixed speed"), ("T", "turning test"), ("Q", "quit")
SIDE, SOFT = (24, 92, 330), (225, 215, 205)               # the panel with the keys before the start: left, top, width


def fitted(img, words, x, y, size, color, most, weight=500, align="center"):
    """One line of text that never gets wider than most: the letters get smaller"""
    wide = cv2.getTextSize((W, H), words, (0, 0), ui.SANS, size, weight)[2] if words else 0
    return ui.text(img, words, x, y, max(int(size * min(most / max(wide, 1), 1)), 9), color, weight, align) if words else 0


class Look:
    size = 640, 360                                        # of overlay.mp4

    def __init__(self):
        self.hud, self.trail, self.line, self.drive, self.roads, self.trouble = Hud(), [], None, None, 0, (None, 0.0)
        blank, road = np.zeros((360, 640, 3), np.uint8), (np.float32([(0, 0), (30, 0), (30, 30)]), None, (5.0, 0.0, 0.0), False, [], [])
        for word in ("LEARN", "BACK", "STOP"):             # every part of the look is drawn once before a car drives
            self.draw(blank, "", ui.WHITE, (), "", (), road, dict(kind="drive", word=word, steer=128, gas=128, laps=0.5, race=0.0, start=0.0, now=1.0, lap_t=[0.0, 0.5], info={"gear": 1, "v": 10.0, "plan_s": 7.0}, gears=6))
        self.drive = None

    # ---- the camera picture with what the program has found in it
    def picture(self, img, marks):
        out = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        dashes, edges = marks or ((), ())
        if len(edges):
            cv2.polylines(out, [np.round(np.asarray(q, float) * 32).astype(np.int32) for q in edges], True, (255, 190, 40), 2, cv2.LINE_AA, 4)
        for q in dashes:
            cv2.circle(out, (int(q[0] * 2), int(q[1] * 2)), 8, (0, 255, 255), 2, cv2.LINE_AA)
        return out

    def road(self, road):
        """What it knows of the road, for the round map"""
        mid, line, car, closed, edges, _ = road or (None, None, None, False, [], [])
        i = dict(closed=bool(closed), edges=list(edges or []))
        if mid is not None:
            i["mid"] = mid
        if line is not None and len(line) > 2:
            i["plan"] = np.vstack([line[:, :2], line[:1, :2]]) if closed else line[:, :2]
        if car is not None and all(map(math.isfinite, car[:3])):
            i["car"] = tuple(map(float, car[:3]))
        return i

    # ---- the car drives
    def driving(self, out, road, q):
        info, now, i = q["info"] or {}, q["now"], self.road(road)
        if self.drive != q["start"]:                       # a new drive
            self.drive, self.trail, self.line, self.roads, self.trouble = q["start"], [], None, info.get("roads", 0), (None, 0.0)
        if info.get("roads", self.roads) != self.roads:    # it has laid out the road anew: other places from now on
            self.roads, self.trail, self.line = info["roads"], [], None
        if "car" in i:
            x, y, th = i["car"]
            self.trail = (self.trail + [(x, y)])[-900:]
            if q["race"] and self.line is None:
                self.line = x + NOSE * math.cos(th), y + NOSE * math.sin(th), th
            i["trail"] = self.trail
            if self.line:
                i["start"] = self.line
        word, gas = q["word"], (q["gas"] - 128) / 127
        if word != self.trouble[0]:
            self.trouble = word, now
        text, after = WARN.get(word, ("", 0.0))
        if text and after <= now - self.trouble[1] < after + PLATE_S:
            i["warning"] = text
        laps = q["lap_t"]
        i.update(word="TURNING TEST" if word.startswith("TEST") else SAYS.get(word, word), source=q.get("source", "REAL CAR"), v=info.get("v") or 0.0, steer=min(max((q["steer"] - 128) / 64, -1), 1), throttle=min(max(gas, -1), 1), laps=q["laps"])
        if q.get("gear") or info.get("gear"):
            i["gear"] = "%d of %d" % (q.get("gear") or info["gear"], q["gears"])
        if q["race"]:
            gone = now - q["race"]
            i.update(left=max(RACE_S - gone, 0.0), share=gone / RACE_S)
            if info.get("plan_s"):                         # the laps so far, and those that still fit into the time with the lap time it has worked out
                i["goal"] = q["laps"] + max(RACE_S - gone, 0.0) / info["plan_s"]
            if len(laps) > 1:
                i.update(last=laps[-1] - laps[-2], best=min(b - a for a, b in zip(laps, laps[1:])))
        else:
            i["time"] = now - q["start"]
        i["note"] = "SPACE = stop"
        return self.hud.draw(out, i)

    # ---- the car stands
    def waiting(self, out, road, q, laptop):
        info, i = q["info"] or {}, self.road(road)
        i.update(source=q.get("source", "REAL CAR"), v=0.0, steer=0.0, throttle=0.0, flag=False)
        if q.get("gear"):
            i["gear"] = "%d of %d" % (q["gear"], q["gears"])
        i["word"] = "READY" if q["ok"] else "NOT ON THE ROAD"
        i["note"] = ""
        out = self.hud.draw(out, i)
        done = q["result"].replace("RESULT:", "").strip() if q["result"] else ""
        if done:                                           # "12.2 LAPS in 60 s  best lap 4.6 s"
            big, _, rest = done.partition(" in ")
            ui.sheet(out, 390, 150, 500, 170, lift=8)
            ui.chequers(out, 390, 150, 500)
            ui.italic(out, big, 640, 252, 72, align="center")
            fitted(out, "in " + rest.replace("  ", "   "), 640, 296, 24, ui.INK, 470)
        x, y, w = SIDE                                     # at the left side, over the wall: the road before the car stays free
        head = ("G   RACE" if q["known"] else "W   WARM-UP LAP") if q["ok"] else "PUT THE CAR ON THE ROAD"
        tell = (["It knows this road" + (" and starts from here." if info.get("parked") else "."), "The 60 seconds run from the key on."] if q["known"] else ["The car may stand anywhere on the road.", "G at once = warm-up lap and race in one go."]) if q["ok"] else ["At least 3 dashes must be in front of it."]
        more = [("ERROR " + q["problem"], ui.RED)] if q["problem"] else [(q["old"], ui.YELLOW)] if q["old"] else [(q["note"], ui.WHITE)]
        last = [(q["speed"], ui.WHITE), more[0], laptop]
        last = [(words, color) for words, color in last if words]
        ui.glass(out, x, y, w, 104 + 19 * len(tell) + 21 * len(KEYS) + 19 * len(last), ui.NIGHT, 0.72)
        y += 38
        fitted(out, head, x + 18, y, 23, ui.WHITE, w - 36, 600, "left")
        for words in tell:
            y += 19
            fitted(out, words, x + 18, y + 6, 14, SOFT, w - 36, 500, "left")
        y += 18
        cv2.line(out, (x + 18, y), (x + w - 18, y), (120, 110, 100), 1)
        y += 3
        for key, words in KEYS:
            y += 21
            ui.text(out, key, x + 18, y, 15, ui.WHITE, 650, "left")
            fitted(out, words, x + 92, y, 15, SOFT, w - 110, 500, "left")
        y += 11
        cv2.line(out, (x + 18, y), (x + w - 18, y), (120, 110, 100), 1)
        for words, color in last:
            y += 19
            fitted(out, words, x + 18, y, 13, color, w - 36, 500, "left")
        return out

    # ---- no picture from the car
    def text(self, img, head, second, third, laptop):
        out = cv2.convertScaleAbs(cv2.resize(img, (W, H)), alpha=0.4) if img is not None and img.any() else ui.floor().copy()      # the last picture, dark, or none so far
        ui.sheet(out, 140, 200, 1000, 300, lift=9)
        ui.chequers(out, 140, 200, 1000)
        wide = cv2.getTextSize((W, H), head or " ", (0, 0), ui.SANS, 56, 700)[2]
        ui.italic(out, head, 640, 316, max(int(56 * min(920 / max(wide, 1), 1)), 12), ui.ALERT, "center")
        fitted(out, "   ".join(w for w, _ in second), 640, 372, 26, ui.INK, 940)
        fitted(out, third, 640, 420, 20, ui.SOFT, 940)
        fitted(out, laptop[0], 640, 464, 18, ui.INK, 940, 600)
        return out

    def draw(self, img, head, color, second, third="", marks=(), road=None, live=None, laptop=("", ui.WHITE)):
        if live is None:
            return self.text(img, head, second, third, laptop)
        out = self.picture(img, marks)
        if live["kind"] == "wait":
            return self.waiting(out, road, live, laptop)
        out = self.driving(out, road, live)
        if live.get("problem"):
            ui.glass(out, 292, 676, 676, 34, ui.NIGHT, 0.9)
            fitted(out, "ERROR " + live["problem"], 630, 700, 18, ui.RED, 660, 700)
        elif laptop[0] and "NOT" in laptop[0]:             # without wall power the program is slower: it stays in sight
            ui.glass(out, 440, 686, 400, 28, ui.NIGHT, 0.85)
            fitted(out, laptop[0], 640, 706, 16, laptop[1], 390, 600)
        return out