"""Manual Car: YOU drive, with the keyboard. Its own program: it uses the files in race_car/ and changes nothing in them.
Arrow keys (or W A S D) = drive as long as they are held, let go = the car stops. 1-6 = gear. SPACE = stop and save the drive. Q or the X of the window = quit.
The program helps a little: it holds the speed of the gear (read from the floor by the camera), turns the wheels smoothly, and learns where "straight" is on this car.
Every drive is saved in Drives like those of the Race Car (films, drive.csv, commands.csv, zip), with time, laps and the way it drove."""
import ctypes
import importlib.util
import math
import os
import socket
import sys
import threading
import time
from multiprocessing import shared_memory
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "race_car"))
import race_car as rc  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import lane as ln  # noqa: E402
from moved import Moved  # noqa: E402
from turned import Turned  # noqa: E402

TITLE = "Manual Car"
rc.TITLE, rc.HERE = TITLE, HERE                          # its window and its Drives folder
skin = None                                              # the design of the simulator, see dress()
UP, DOWN, LEFT, RIGHT, SPACE = (0x26, 0x57), (0x28, 0x53), (0x25, 0x41), (0x27, 0x44), (0x20,)      # Windows key codes: arrow, and the letter in the same place on every keyboard (also a Hebrew one)
GEARS = 20.0, 30.0, 40.0, 55.0, 70.0, 999.0              # cm/s; the last one is all the throttle there is
BACK = 0x66, 0x62, 0x5C, 0x5C, 0x5C, 0x5C                # throttle backwards in every gear: 0x64 rolls back with 20 to 25 cm/s
FULL = 0.066, 0.085                                      # wheels all the way to the left, to the right (1/cm)
OUT_S, IN_S = 0.30, 0.12                                 # from the middle to full steering, and back (s): a short tap turns the wheels a little
GRIP = 300.0                                             # sideways force the tyres hold (cm/s2): faster = it may turn less sharply
POWER, POWER_MOST, STEADY_S = 0.02, (0.6, 1.25), 0.8      # how strong the car is today (battery, floor), compared with the table of throttle and speed: learned on straights, once a gear is held so long
KICK, KICK_S = 60.0, 0.45                                # at most so many steps more throttle when it still stands after so many seconds
MIDDLE, MIDDLE_MOST = 0.06, 0.035                        # this share of every bend it drives with no key held goes into "straight" of this car (1/cm)
RACE_S, REST_S = 60.0, 20.0                              # laps are counted at this second as well; it saves by itself when it stood so long


class Keys:
    """Which keys are held right now. Only while this window is in front: as soon as it is not, no key counts and the car stops"""

    def __init__(self, test=None):
        self.user = ctypes.WinDLL("user32")
        self.user.GetForegroundWindow.restype = ctypes.c_void_p
        self.user.GetWindowThreadProcessId.argtypes = ctypes.c_void_p, ctypes.c_void_p
        self.test = shared_memory.SharedMemory(name=test) if test else None      # only for testing: 256 bytes, 1 = held; the first one = the window is not in front

    def front(self):
        if self.test:
            return not self.test.buf[0]
        whose = ctypes.c_ulong()                         # the black window has the same title, but it belongs to another program
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), ctypes.byref(whose))
        return whose.value == os.getpid()

    def held(self, codes):
        return any(self.test.buf[k] if self.test else self.user.GetAsyncKeyState(k) & 0x8000 for k in codes)


class Hands(threading.Thread):
    """Reads the keys 100 times a second and tells the car 40 times a second. It waits neither for the window nor for the camera"""

    def __init__(self, keys):
        super().__init__(daemon=True)
        self.keys, self.sock, self.car = keys, socket.socket(socket.AF_INET, socket.SOCK_DGRAM), ln.Car()
        self.gear, self.wheel, self.kick, self.middle = 2, 0.0, 0.0, 0.0      # wheel: +1 = all the way left; kick: steps of throttle on top of the table, until it rolls; middle: the bend it drives with straight wheels
        self.v, self.t_way, self.since, self.free = 0.0, -9.0, None, -9.0      # speed now and when it was read; driving in this direction since; no steering since
        self.go = self.turn = 0
        self.steer, self.gas = 0x80, 0x80
        self.front, self.wait, self.stops, self.errors, self.error, self.on = False, False, 0, 0, None, True
        self.picture, self.log = (0, 0.0), []
        self.start()

    def send(self, steer, gas):
        p = bytearray(rc.BASE)
        p[9], p[10] = steer, gas
        p[14] = p[9] ^ p[10] ^ p[11]
        try:
            self.sock.sendto(bytes(p), rc.CAR)
        except OSError:
            self.errors += 1
        self.log.append((time.perf_counter(), steer, gas, "MANUAL", *self.picture, dict(v=self.v, gear=self.gear, state="MANUAL")))

    def stop(self):
        for _ in range(5):
            self.send(0x80, 0x80)
            time.sleep(0.02)

    def run(self):
        last, sent = time.perf_counter(), 0.0
        try:
            while self.on:
                now = time.perf_counter()
                old = self.steer, self.gas
                self.think(now, min(now - last, 0.1))
                last = now
                if now - sent > 0.025 or (self.gas == 0x80) != (old[1] == 0x80):      # stopping and starting at once
                    self.send(self.steer, self.gas)
                    sent = now
                time.sleep(0.008)
        except Exception as e:                             # a mistake in the program must stop the car
            self.error = "%s: %s" % (type(e).__name__, e)
        self.steer = self.gas = 0x80
        self.stop()

    def think(self, now, dt):
        """From the keys to steering and throttle"""
        self.front = self.keys.front()
        up, down, left, right, space = (self.front and self.keys.held(k) for k in (UP, DOWN, LEFT, RIGHT, SPACE))
        for i in range(len(GEARS)):
            if self.front and self.keys.held((0x31 + i, 0x61 + i)) and self.gear != i + 1:      # the row above the letters, and the number block
                self.gear, self.since = i + 1, now
        if space and not self.wait:
            self.stops += 1
        self.wait = space or self.wait and (up or down)    # after SPACE every driving key has to be let go first
        go, turn = (0, 0) if self.wait else (up - down, left - right)
        if go != self.go:
            self.go, self.since = go, now
        if turn or self.turn:
            self.free = now
        self.turn = turn
        most = min(1.0, GRIP / max(self.v, 1.0) ** 2 / FULL[turn < 0])
        aim = turn * most
        rate = dt / (OUT_S if abs(aim) > abs(self.wheel) and aim * self.wheel >= 0 else IN_S)
        self.wheel += max(-rate, min(rate, aim - self.wheel))
        bend = self.wheel * FULL[self.wheel < 0]
        self.steer = int(round(64 + 1.28 * float(np.interp(bend - self.middle, ln.BEND[::-1], ln.WHEEL[::-1])))) if abs(self.wheel) < 0.98 else 0x00 if self.wheel > 0 else 0xFF
        self.steer = max(0, min(255, self.steer))
        if go > 0:
            self.gas = 0xFF if GEARS[self.gear - 1] > 900 else int(max(0x8A, min(0xFF, round(self.car.gas(GEARS[self.gear - 1], bend) + self.kick))))
        else:
            self.gas = BACK[self.gear - 1] if go < 0 else 0x80

    def saw(self, t, way, turn, dt):
        """After every picture: way = cm since the last one, or None when the floor does not say it; turn = rad to the left"""
        if way is not None:
            self.v, self.t_way = 0.5 * self.v + 0.5 * float(way) / dt, t
        elif t - self.t_way > 0.4:
            self.v = 0.0
        if self.go <= 0 or way is None:
            return
        held, want = t - (self.since or t), GEARS[self.gear - 1]
        self.kick = min(self.kick + 1.5, KICK) if self.v < 4.0 and held > KICK_S else max(self.kick - 4.0, 0.0)
        if held > STEADY_S and abs(self.wheel) < 0.2 and self.v > 8.0 and want < 900:
            self.car.power = max(POWER_MOST[0], min(POWER_MOST[1], self.car.power * (1 + POWER * max(-0.3, min(0.3, self.v / want - 1)))))
        if self.wheel == 0.0 and t - max(self.free, self.since or t) > 0.5 and way > 0.3:
            self.middle = max(-MIDDLE_MOST, min(MIDDLE_MOST, self.middle + MIDDLE * max(-0.03, min(0.03, turn / way))))


def arrows(out, hands):
    """The four keys, lit as long as they are held, and the gear: into the lower corner of the map"""
    x, y, s = 30, out.shape[0] - 90, 40
    for (i, j), on, way in (((1, 0), hands.go > 0, (0, -1)), ((1, 1), hands.go < 0, (0, 1)), ((0, 1), hands.turn > 0, (-1, 0)), ((2, 1), hands.turn < 0, (1, 0))):
        a, b, color = x + i * (s + 6), y + j * (s + 6) - 6, rc.GREEN if on else (110, 110, 110)
        cv2.rectangle(out, (a, b), (a + s, b + s), color, -1 if on else 2)
        c = np.array([a + s / 2, b + s / 2])
        cv2.arrowedLine(out, tuple((c - np.array(way) * 11).astype(int).tolist()), tuple((c + np.array(way) * 11).astype(int).tolist()), (0, 0, 0) if on else color, 3, cv2.LINE_AA, tipLength=0.5)
    cv2.putText(out, "GEAR %d" % hands.gear, (x + 160, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, rc.YELLOW, 2, cv2.LINE_AA)


def dress():
    """The design of the simulator for this window (menu/skin.py), when its files are there. Not for Hand Car: that has its own"""
    global arrows, skin
    try:
        spec = importlib.util.spec_from_file_location("race_skin", HERE.parent / "menu" / "skin.py")
        files = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(files)
        skin, arrows = files.Skin(rc), lambda *_: None
    except Exception as e:                                 # driving matters more than how it looks
        print("The new look does not work on this computer (%s: %s). The plain window goes on." % (type(e).__name__, e), flush=True)


def main():
    door = rc.only_one()
    rc.first_in_line()
    cam = rc.Camera(rc.SOURCE, rc.IS_FILE)
    doctor, hands = rc.Doctor(cam), Hands(Keys(sys.argv[4] if len(sys.argv) > 4 else None))
    if skin:
        skin.driver = hands
    keep = rc.when_black_window_closes(lambda: (setattr(hands, "on", False), hands.join(1.0), hands.stop()))  # noqa: F841
    moved, turned, black = Moved(), Turned(), np.zeros((360, 640, 3), np.uint8)
    last, t_pic, rec, stops, note, result, name = 0, 0.0, None, 0, "", "", lambda g: "%.0f cm/s" % GEARS[g - 1] if GEARS[g - 1] < 900 else "FULL THROTTLE"
    x = y = th = whole = t_go = laps60 = 0.0               # place and direction since the drive began (cm, rad), turned so far
    path, lap_t = [], []
    cv2.imshow(TITLE, rc.draw(black, doctor.text[0], rc.RED, ((doctor.text[1], rc.WHITE),)))
    rc.on_screen()

    def save(now):
        nonlocal rec, note, result
        rec.commands = [q for q in hands.log if q[0] >= rec.t0]
        n, s = abs(whole) / (2 * math.pi), t_go - rec.t0   # until the last moment it was driven
        best = ", best lap %.1f s" % min(b - a for a, b in zip(lap_t, lap_t[1:])) if len(lap_t) > 1 else ""
        result = "%s%.1f LAPS in %.0f s%s" % ("%.1f laps in 60 s,   " % laps60 if laps60 else "", n, s, best)
        note = "Saved: Drives\\" + rec.close(rec.t0)
        print("MANUAL: %s. %s" % (result, note), flush=True)
        rec = None

    try:
        while True:
            key, now = cv2.waitKey(1) & 0xFF, time.perf_counter()
            if hands.go:
                t_go = now
            if (key in (ord("q"), ord("Q"), ord("/")) and not hands.go) or rc.told_to_close(door) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1 or hands.error:
                break                                      # Q lies beside W and A: while the car drives it does nothing
            if rec is None and hands.go:
                rec = rc.Recording("%s, driven by hand, %s" % (TITLE, rc.laptop()[0]))
                rec.t0, x, y, th, whole, laps60, path, lap_t, note, result = now, 0.0, 0.0, 0.0, 0.0, 0.0, [], [now], "", ""
            elif rec is not None and (hands.stops != stops or now - t_go > REST_S):
                save(now)
            stops = hands.stops
            if rec is None and len(hands.log) > 400:
                del hands.log[:-100]
            if cam.n == last:
                if now - cam.t > 1.0:
                    cv2.imshow(TITLE, rc.draw(black if cam.img is None else cam.img, doctor.text[0], rc.RED, ((doctor.text[1], rc.WHITE),), "The keys still drive the car, but you do not see where. Let go = stop.   Q = quit"))
                    time.sleep(0.03)
                time.sleep(0.002)
                continue
            last, img, t = cam.n, cam.img, cam.t
            dt, t_pic = min(max(t - t_pic, 0.01), 0.2), t
            hands.picture = last, t
            turn = turned.see(img) or 0.0
            way = moved.see(img, turn, dt, hands.v, hands.gas < 0x78 or hands.v < 0)
            hands.saw(t, way, turn, dt)
            took = time.perf_counter() - now
            if rec is not None:
                cm = float(way) if way is not None else hands.v * dt
                x, y, th, whole = x + cm * math.cos(th + turn / 2), y + cm * math.sin(th + turn / 2), th + turn, whole + turn * (abs(cm) > 0.05)
                if not path or math.hypot(x - path[-1][0], y - path[-1][1]) > 1.0:
                    path.append((x, y))
                laps = abs(whole) / (2 * math.pi)
                if laps >= len(lap_t):
                    lap_t.append(t)
                if t - rec.t0 < RACE_S:
                    laps60 = 0.0
                elif not laps60:
                    laps60 = laps
            road = (rc.thin(path), None, (x, y, th), False, [], []) if path else None
            if not hands.front:
                head = "CLICK THIS WINDOW, THEN DRIVE", rc.RED
            elif rec is not None:
                head = "YOU DRIVE   %.1f s   %.1f laps" % (now - rec.t0, abs(whole) / (2 * math.pi)), rc.GREEN
            else:
                head = (result, rc.GREEN) if result else ("READY: hold the ARROW KEYS (or W A S D) to drive", rc.GREEN)
            laps_said = "last lap %.1f s   best %.1f s" % (lap_t[-1] - lap_t[-2], min(b - a for a, b in zip(lap_t, lap_t[1:]))) if len(lap_t) > 1 else ""
            shown = rc.draw(img, *head, (("GEAR %d of %d: %s" % (hands.gear, len(GEARS), name(hands.gear)), rc.YELLOW), ("%2.0f cm/s now   steering %d   throttle %d %%   %s" % (hands.v, hands.steer, round((hands.gas - 128) / 1.27), laps_said), rc.WHITE)),
                            note or "Hold = drive, let go = stop.   1-6 = gear   SPACE = stop and save the drive   Q = quit", (), road)
            arrows(shown[rc.BAR:, int(640 * rc.ZOOM):], hands)
            cv2.imshow(TITLE, shown)
            if rec is not None and t >= rec.t0:
                info = dict(v=hands.v, laps=abs(whole) / (2 * math.pi), gear=hands.gear, state="MANUAL", power=hands.car.power)
                rec.add(img, shown, ["%.4f" % (t - rec.t0), last, round((hands.steer - 64) / 1.28), round((hands.gas - 128) / 1.27), "MANUAL", hands.steer, hands.gas, 0, hands.errors, "%.2f" % x, "%.2f" % y, "%.3f" % th,
                                     *[rc.neat(info.get(k)) for k in rc.INFO], "%.1f" % (took * 1e3), "middle=%.4f kick=%.1f read=%d" % (hands.middle, hands.kick, way is not None), 0, 0, 0])
            if cam.ended and rec is None:
                break
    finally:
        hands.on = False
        hands.join(1.0)
        hands.stop()
        if hands.error:
            print("ERROR " + hands.error, flush=True)
        if rec is not None:
            save(time.perf_counter())
        doctor.on = cam.on = False
        cv2.destroyAllWindows()


if __name__ == "__main__":
    dress()
    main()