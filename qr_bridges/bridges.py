"""QR Bridges: the car drives without a road, from card to card. Every card has a QR code with its number and where the next card is. Its own program: it uses files of race_car/ and changes nothing there.
G = go, SPACE = stop and save the drive, Q or the X of the window = quit. It sees with the camera of the car only.
It stops by itself at a card that says LAST, when it finds no card for 25 seconds, when it does not move, and when no picture comes.
Tested in simulation only, not on the car: a hand on the space bar, and free floor all around. It sees cards, but no walls, legs or stairs."""
import copy
import importlib.util
import math
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
RACE = HERE / "program" if (HERE / "program" / "race_car.py").exists() else HERE.parent / "race_car"
sys.path[:0] = [str(HERE), str(RACE)]
import race_car as rc  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import card  # noqa: E402
import pilot as pl  # noqa: E402

TITLE = "QR Bridges"
rc.TITLE, rc.HERE = TITLE, HERE                          # its window and its Drives folder
skin = None                                              # the design of the simulator, see dress()
SEND_S = 0.04                                            # a command goes to the car after every picture, and one more when the last is this old
MISTAKES = 8                                             # so many pictures in a row may go wrong, then it stops
HANGS = 2.0                                              # the window does not answer for so long (somebody drags it with the mouse, or it hangs): SPACE would not work, so the car stops by itself (s)
KEYS = "G = go   SPACE = stop and save the drive   Q = quit"
GO, QUIT = (ord("g"), ord("G"), 13, 0xF2, 0xE2), (ord("q"), ord("Q"), 27, ord("/"))      # also with a Hebrew keyboard


class Driver:
    """Two threads drive the car: one looks at every picture, the other one sends the commands. Neither waits for the window"""

    def __init__(self, camera: rc.Camera) -> None:
        """Begins at once, but the throttle stays off until go()"""
        self.camera, self.pilot, self.eyes, self.lock = camera, pl.Pilot(), pl.Eyes(), threading.RLock()
        self.sock, self.on, self.error, self.errors, self.bad = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), True, None, 0, 0
        self.sent, self.command, self.log, self.shown, self.trail, self.number = 0.0, (pl.STRAIGHT, pl.OFF), [], None, [], 0
        self.alive = time.perf_counter()                 # the window says here again and again that it is there
        self.threads = [threading.Thread(target=q, daemon=True) for q in (self.looks, self.sends)]
        for q in self.threads:
            q.start()

    def go(self) -> bool:
        """G was pressed. False: there is no fresh picture"""
        with self.lock:
            now = time.perf_counter()
            if self.camera.img is None or now - self.camera.t > pl.FRESH:
                return False
            self.error, self.bad, self.log, self.trail, self.alive = None, 0, [], [], now
            self.pilot.go(now)
            return True

    def stop(self, why: str = "YOU STOPPED IT") -> None:
        """Throttle off at once"""
        with self.lock:
            self.pilot.stop(why)
            self.send()

    def send(self) -> None:
        """One command to the car"""
        with self.lock:
            now = time.perf_counter()
            if self.pilot.going and now - self.alive > HANGS:
                self.pilot.stop("THE WINDOW DID NOT ANSWER, SPACE WOULD NOT HAVE WORKED")
            self.command = self.pilot.drive(now)
            p = bytearray(rc.BASE)
            p[9], p[10] = self.command
            p[14] = p[9] ^ p[10] ^ p[11]
            try:
                self.sock.sendto(bytes(p), rc.CAR)
            except OSError:
                self.errors += 1
            self.sent = now
            if self.pilot.going or self.log:
                self.log.append((now, *self.command, self.pilot.word, self.number, self.pilot.t, dict(v=float(self.pilot.car.X[3]), state=self.pilot.state)))

    def fail(self, e: Exception) -> None:
        """A mistake in the program must stop the car"""
        self.error = ("%s: %s" % (type(e).__name__, e))[:110]
        self.stop("MISTAKE IN THE PROGRAM")

    def looks(self) -> None:
        """The first thread"""
        last = 0
        while self.on:
            if self.camera.n == last:
                self.camera.fresh.wait(0.004)
                self.camera.fresh.clear()
                continue
            last, img, t = self.camera.n, self.camera.img, self.camera.t
            begun = time.perf_counter()
            try:
                with self.lock:
                    near = self.pilot.near()
                seen = self.eyes.look(img, near)
                with self.lock:
                    self.number = last
                    self.pilot.see(t, *seen)
                    x, y, th = (float(q) for q in self.pilot.car.X[:3])
                    if self.pilot.going and (not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 1.0):
                        self.trail.append((x, y))
                    self.bad = 0
                self.send()
                self.shown = last, img, t, seen, 1e3 * (time.perf_counter() - begun)
            except Exception as e:                       # one picture that goes wrong is like a lost one
                self.bad += 1
                if self.bad > MISTAKES:
                    self.fail(e)

    def sends(self) -> None:
        """The second thread"""
        while self.on:
            try:
                if time.perf_counter() - self.sent > SEND_S:
                    self.send()
            except Exception as e:
                self.fail(e)
            time.sleep(0.004)

    def now(self) -> tuple[SimpleNamespace, int, int]:
        """What the window has to show: a copy, so that nobody who drives has to wait until it is drawn. And the last command"""
        with self.lock:
            p = copy.copy(self.pilot)
            p.car, p.spots, p.path = copy.copy(p.car), list(p.spots), list(p.path)
            p.car.X = p.car.X.copy()
            return SimpleNamespace(pilot=p, error=self.error, trail=self.trail[-1500:]), *self.command

    def close(self) -> None:
        """The last thing the car hears is: throttle off"""
        self.on = False
        for q in self.threads:
            q.join(0.5)
        for _ in range(5):
            self.stop("CLOSED")
            time.sleep(0.02)
        self.sock.close()


def count(path: list) -> str:
    """How many cards it has read"""
    return "1 card" if len(path) == 1 else "%d cards" % len(path)


def marks(img: np.ndarray, seen: list, p: pl.Pilot) -> np.ndarray:
    """The camera picture with a frame around every card that it sees, and beside it what it knows about it"""
    big = cv2.resize(img, (int(640 * rc.ZOOM), int(360 * rc.ZOOM)))
    for s, bridge in seen:
        q = np.round(s.corners * rc.ZOOM).astype(np.int32)
        cv2.polylines(big, [q], True, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.polylines(big, [q], True, rc.YELLOW, 2, cv2.LINE_AA)
        words = "CARD %d" % bridge.number if bridge else "CARD"
        x, y = int(min(max(q[:, 0].min(), 5), big.shape[1] - 210)), int(max(q[:, 1].min() - 12, 24))
        for color, thick in (((0, 0, 0), 6), (rc.WHITE, 2)):
            cv2.putText(big, "%s  %d cm" % (words, round(s.far)), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, thick, cv2.LINE_AA)
    way = {"LEFT": "LEFT", "RIGHT": "RIGHT", "AHEAD": "AHEAD"}.get(p.sign)
    if way:                                              # what the last card said, as a big arrow
        corners = np.round((big.shape[1] / 2, 90) + 60 * card.arrow(way)).astype(np.int32)
        cv2.fillPoly(big, [corners], rc.WHITE, cv2.LINE_AA)
        cv2.polylines(big, [corners], True, (0, 0, 0), 4, cv2.LINE_AA)
    return big


def chart(out: np.ndarray, p: pl.Pilot, trail: list) -> None:
    """The map: the way of the car, the car as an arrow, every card as a bar with its number; the side with the short line is its front"""
    spots, (x, y, th) = [(q, q.number) for q in p.spots if q.n > 3], (float(q) for q in p.car.X[:3])
    points = np.array(trail + [(x, y)] + [(q.x, q.y) for q, _ in spots], float)
    low, high, (h, w) = points.min(0), points.max(0), out.shape[:2]
    k = min((w - 90) / max(high[0] - low[0], 120.0), (h - 90) / max(high[1] - low[1], 120.0))
    x0, y0 = w / 2 - k * (low[0] + high[0]) / 2, h / 2 + k * (low[1] + high[1]) / 2

    def dots(q) -> np.ndarray:
        q = np.asarray(q, float).reshape(-1, 2)
        return np.round(np.stack([x0 + k * q[:, 0], y0 - k * q[:, 1]], 1)).astype(np.int32)

    if len(trail) > 1:
        cv2.polylines(out, [dots(trail)], False, (150, 150, 150), 2, cv2.LINE_AA)
    for q, number in spots:
        a, b, c, d = q.place(0, card.WIDE / 2), q.place(0, -card.WIDE / 2), q.place(0, 0), q.place(7, 0)
        cv2.line(out, *(tuple(int(z) for z in r) for r in dots([a, b])), rc.WHITE, 6, cv2.LINE_AA)
        cv2.line(out, *(tuple(int(z) for z in r) for r in dots([c, d])), rc.WHITE, 2, cv2.LINE_AA)
        u, v = dots(q.place(-13, 0))[0]
        words = "?" if number is None else str(number)
        (wide, high_), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.putText(out, words, (int(u) - wide // 2, int(v) + high_ // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, rc.YELLOW, 2, cv2.LINE_AA)
    c, s = math.cos(th), math.sin(th)
    (u, v), = dots([(x, y)])
    body = np.array([(u + c * a - s * b, v - s * a - c * b) for a, b in ((20, 0), (-10, 10), (-4, 0), (-10, -10))]).round().astype(np.int32)
    cv2.fillPoly(out, [body], rc.GREEN, cv2.LINE_AA)
    cv2.polylines(out, [body], True, (0, 0, 0), 2, cv2.LINE_AA)


def window(img: np.ndarray, seen: list, driver: SimpleNamespace, now: float, begun: float | None, note: str) -> np.ndarray:
    """The whole window. driver: as Driver.now() gives it"""
    p = driver.pilot
    if skin:
        return race_window(img, seen, driver, now, begun, note)
    out = rc.draw(img, "%s:  %s" % (p.word, p.text), rc.RED if p.word in ("STOPPED", "CARD NOT READ") else rc.GREEN,
                  (("CARDS SO FAR: %s" % (" > ".join(str(q) for q in p.path[-14:]) or "none"), rc.YELLOW), ("%s%s   %2.0f cm/s" % (count(p.path), "   %.0f s" % (now - begun) if begun else "", p.car.X[3]), rc.WHITE)),
                  "ERROR " + driver.error if driver.error else note or KEYS)
    big = marks(img, seen, p)
    out[rc.BAR:, :big.shape[1]] = big
    chart(out[rc.BAR:, big.shape[1]:], p, driver.trail)
    return out


def race_window(img: np.ndarray, seen: list, driver: SimpleNamespace, now: float, begun: float | None, note: str) -> np.ndarray:
    """The same in the design of the simulator: the picture is big, the map of the cards takes the place of the round map"""
    p, ui = driver.pilot, skin.ui
    out = skin.look.show(marks(img, seen, p), dict(source=skin.look.source(), flag=False, lift=20, v=float(p.car.X[3])))
    ui.glass(out, 1026, 20, 230, 250, ui.NIGHT, 0.72)
    chart(out[20:270, 1026:1256], p, driver.trail)
    cv2.rectangle(out, (1026, 20), (1256, 270), ui.BLUE, 2, cv2.LINE_AA)
    ui.sheet(out, 24, 20, 330, 84, lift=4)
    ui.text(out, "%s%s" % (count(p.path).upper(), "   %.0f s" % (now - begun) if begun else ""), 40, 56, 30, ui.TEXT, 700, face=ui.ITALIC)
    ui.text(out, " > ".join(str(q) for q in p.path[-7:]) or "none read so far", 40, 90, 20, ui.YELLOW, 650)
    skin.plate(out, "%s:  %s" % (p.word, p.text), "", 634)
    skin.foot(out, "ERROR " + driver.error if driver.error else "%s     %s" % (note or KEYS, rc.laptop()[0]))
    return out


def dress() -> None:
    """The design of the simulator for this window (menu/skin.py), when its files are there"""
    global skin
    try:
        spec = importlib.util.spec_from_file_location("race_skin", HERE.parent / "menu" / "skin.py")
        files = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(files)
        files.look, skin = files.Skin(rc), files
    except Exception as e:                               # driving matters more than how it looks
        print("The new look does not work on this computer (%s: %s). The plain window goes on." % (type(e).__name__, e), flush=True)


def main() -> None:
    """The window, the keys and the recording"""
    door = rc.only_one() if rc.CAR[0] == "172.16.11.1" else None          # with the real car: another car window is closed first. Tests have another address and leave it alone
    sys.setswitchinterval(0.001)
    rc.first_in_line()
    cam = rc.Camera(rc.SOURCE, rc.IS_FILE)
    doctor, driver = rc.Doctor(cam), Driver(cam)
    keep = rc.when_black_window_closes(driver.close)  # noqa: F841
    black, rec, begun, note, last = np.zeros((360, 640, 3), np.uint8), None, None, "", 0
    cv2.imshow(TITLE, rc.draw(black, doctor.text[0], rc.RED, ((doctor.text[1], rc.WHITE),)))
    rc.on_screen()

    def save(now: float) -> None:
        nonlocal rec, begun, note
        p, rec.commands = driver.pilot, driver.log
        driver.log = []
        note = "%s: %s. %s in %.0f s. Saved: Drives\\%s" % (p.word, p.text, count(p.path), now - begun, rec.close(rec.t0))
        print("BRIDGES: %s   (%s)" % (note, " > ".join(str(q) for q in p.path)), flush=True)
        rec = begun = None

    try:
        while True:
            key, now = cv2.waitKey(1) & 0xFF, time.perf_counter()
            driver.alive = now
            if key in QUIT or door and rc.told_to_close(door) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):                          # always works
                driver.stop()
            elif key in GO and rec is None:
                if driver.go():
                    rec, begun, note = rc.Recording("%s, %s" % (TITLE, rc.laptop()[0])), now, ""
                    rec.t0 = now
                else:
                    note = "NO PICTURE FROM THE CAR YET: G does nothing"
            if rec is not None and not driver.pilot.going:
                save(now)
            new = driver.shown
            if new is None or new[0] == last:
                if now - cam.t > 1.0:
                    cv2.imshow(TITLE, rc.draw(black if cam.img is None else cam.img, doctor.text[0], rc.RED, ((doctor.text[1], rc.WHITE),), note or "The throttle is off until the picture is back.   SPACE = stop   Q = quit"))
                    time.sleep(0.03)
                time.sleep(0.003)
                if cam.ended and rec is None:
                    break
                continue
            last, img, t, (seen, turns, change), took = new
            state, steer, gas = driver.now()
            p, shown = state.pilot, window(img, seen, state, now, begun, note)
            cv2.imshow(TITLE, shown)
            if rec is not None and t >= rec.t0:
                x, y, th, v = (float(q) for q in p.car.X[:4])
                row = ["%.4f" % (t - (begun or t)), last, round((steer - 64) / 1.28), round((gas - 128) / 1.27), p.word, steer, gas, len(seen), driver.errors, "%.2f" % x, "%.2f" % y, "%.3f" % th]
                info = dict(v=v, state=p.state, power=p.car.power, gain_left=float(p.car.X[5]), gain_right=float(p.car.X[6]))
                more = "path=%s change=%.3f turns=%s extra=%.1f pull=%.4f cards=%s" % (">".join(str(q) for q in p.path), change, ",".join("%.3f" % q for q in turns), p.extra, p.car.X[7], ";".join("%.0f,%.2f,%.2f,%s" % (s.far, s.side, s.facing, b.number if b else "?") for s, b in seen))
                rec.add(img, shown, row + [rc.neat(info.get(k)) for k in rc.INFO] + ["%.1f" % took, more, 0, 0, 0])
    finally:
        driver.close()
        if driver.error:
            print("ERROR " + driver.error, flush=True)
        if rec is not None:
            save(time.perf_counter())
        doctor.on = cam.on = False
        cv2.destroyAllWindows()


if __name__ == "__main__":
    dress()
    main()
