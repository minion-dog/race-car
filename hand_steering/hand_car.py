"""Hand Car: you drive with your hands in the air, in front of the laptop's camera. One hand holds a steering wheel that is not there, the other one a gear stick with 6 gears.
It is Manual Car with another keyboard: the hands press the keys. Real keys work all the time and always win: arrow keys or W A S D = drive, 1-6 = gear, SPACE = stop and save the drive, Q = quit.
C = switch the laptop's camera on and off (before that it is never opened). L = learn the hands again.
The hands drive only while all of this is true, else throttle off and wheels straight: both hands were seen in the last 0.3 s, the car's picture is younger than 0.45 s, this window is in front, and after every
stop, pause or real key the gear stick was in the middle (N) once. No picture of the laptop's camera is saved or sent anywhere."""
import math
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")      # else some cameras need half a minute to start
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(q) for q in (HERE.parent / "manual_car",) if not (HERE / "manual_car.py").exists())]      # an installed copy has manual_car.py beside it, the project has it next door
import manual_car as mc  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import hand_eyes as he  # noqa: E402
import hand_stick as hs  # noqa: E402

rc = mc.rc
TITLE = "Hand Car"
GONE_S, ROAD_S, N_S = 0.3, 0.45, 0.2                     # hands not seen for so long: stop. The car's picture is older: stop. So long the stick must be in N before the hands may drive
STEER_S = 0.10                                           # so quickly the wheels follow the hand, from the middle all the way (s)
KEY_C, KEY_L = (0x43,), (0x4C,)                          # Windows key codes: the same place on every keyboard, also a Hebrew one
WAIT_S = 6.0                                             # so long a camera may need for its first picture
mc.GEARS = 16.0, 22.0, 28.0, 35.0, 45.0, 60.0            # cm/s, slower than with the keys: hands in the air are less exact (wish of 28 Dec), and no gear is full throttle
NEW_S, CALM = 1.5, (0.02, 0.10)                          # the hands may not drive yet and both are held still for so long: this place is the new middle. Still = moved less than this share of the picture, changed its size by less than this share
LEFT, HAND, CAR = 800, (800, 450), (640, 360)            # the window: on the left the hands, on the right the car's picture and the map
BUTTON = 90, 90, 710, 210                                # the button in the left picture: x, y, x, y
DARK, BLACK, ORANGE = (40, 40, 40), (0, 0, 0), (0, 165, 255)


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
                self.stick.see(self.eyes.found[1], self.eyes.rest[1], t)
                self.n_since = None if self.stick.row else t if self.n_since is None else self.n_since
                self.t_seen = t
        if isinstance(self.source, int):                 # not for the films of the tests
            self.note(img, t)

    def middle(self, t):
        """Who sits closer to the camera than while the hands were learned was always "in gear 1", never got to N, and the car stood for ever (28 Dec, a real drive).
        So while the hands may not drive: both held still = here is the middle now. The car stands meanwhile.
        If the stick really was pushed forward then, its way back to the old N looks like a gear behind the new middle. So the gears on that side stay shut until the stick was in one on the other side"""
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
        for i in (0, 1):
            x, y, r = (float(np.median([q[1][i][k] for q in self.calm])) for k in range(3))
            self.eyes.rest[i] = self.eyes.rest[i]._replace(x=x, y=y, r=r)
        shut = -self.stick.row or self.stick.shut
        self.wheel, self.stick, self.n_since, self.calm = hs.Wheel(), hs.Stick(), None, []
        self.stick.shut = shut

    def note(self, img, t):
        """Numbers into hands.txt, never a picture: so it can be understood afterwards why hands were not found in a real room. A line for every step, and every 2 s while it follows the hands"""
        eyes = self.eyes
        self.both, self.all = self.both + (self.t_seen == t), self.all + 1
        news = "%s %s" % (eyes.state, eyes.hint if t < eyes.wait else "")
        if news == self.news and (eyes.state != "FOLLOW" or t - self.t_note < 2.0):
            return
        text = "%s %s | brightness %.0f noise %.1f sure %.2f | learned as %s, sizes %s | both hands in %d of %d pictures, places %s | wheel %.1f cm, stick %.1f cm deep %.2f gear %d\n" % (
            time.strftime("%d.%m. %H:%M:%S"), news, img[::8, ::8].mean(), eyes.noise, eyes.sure, "/".join(eyes.ways), [round(float(q.r), 3) for q in eyes.rest if q], self.both, self.all,
            [tuple(round(float(v), 3) for v in q[:3]) for q in eyes.found if q], self.wheel.cm, self.stick.side, self.stick.deep, self.stick.gear)
        self.news, self.t_note, self.both, self.all = news, t, 0, 0
        try:
            with open(HERE / "hands.txt", "a", encoding="utf-8") as f:
                f.write(text)
        except OSError:                                  # nothing may be written in this folder: then without it
            pass


class HandKeys(mc.Keys):
    """The keyboard of Manual Car, made of hands: while the stick is in a gear, "arrow up" is held, and the wheel holds "left" or "right" a little or all the way (0 to 1).
    A real key takes the car away from the hands. They get it back when the stick was in N"""
    camera, road, free, turn, gear, tapped = None, True, False, 0.0, 0, ()

    def front(self):
        """Asked first, 100 times a second: here it is decided who drives"""
        here, real = super().front(), super().held
        for code, what in ((KEY_C, self.camera.switch), (KEY_L, self.camera.learn_again)):
            down = here and bool(real(code))
            if down and code not in self.tapped:
                what()
            self.tapped = (*(q for q in self.tapped if q != code), *((code,) if down else ()))
        order = self.camera.order(time.perf_counter()) if here and self.road and not any(real(k) for k in (mc.UP, mc.DOWN, mc.LEFT, mc.RIGHT, mc.SPACE)) else None
        self.free = order is not None and (self.free or order[2])
        self.camera.locked = not self.free
        self.turn, self.gear = order[:2] if self.free else (0.0, 0)
        return here

    def held(self, codes):
        if super().held(codes):
            return 1
        if codes == mc.LEFT:
            return max(self.turn, 0.0)
        if codes == mc.RIGHT:
            return max(-self.turn, 0.0)
        return int(self.gear > 0 and (codes == mc.UP or codes[0] == 0x30 + self.gear))


class Driver(mc.Hands):
    """The thread of Manual Car that sends the commands. It also tells the hands how old the car's picture is"""
    ramp = mc.OUT_S

    def think(self, now, dt):
        self.keys.road = now - self.picture[1] < ROAD_S
        mc.OUT_S = STEER_S if self.keys.free else self.ramp      # a key is on or off, so the wheels go there slowly. A hand moves slowly by itself: the wheels follow at once
        super().think(now, dt)


# ---------------------------------------------------------------- the window


def words(out, x, y, wide, size, *lines, box=False):
    """Lines of text from (x, y) on, each as big as fits. box: on black, so that they can be read on every picture"""
    for text, color in lines:
        w, h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 2)[0]
        fit = min(wide / max(w, 1), 1.0)
        if box:
            cv2.rectangle(out, (x - 6, int(y - fit * h - 7)), (int(x + fit * w + 6), y + 8), BLACK, -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size * fit, color, 2, cv2.LINE_AA)
        y += int(38 * size)


def line(out, a, b, color=rc.WHITE, thick=3):
    for c, w in ((BLACK, thick + 4), (color, thick)):
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), c, w, cv2.LINE_AA)


def ring(out, at, r, color=rc.WHITE, thick=3, share=1.0):
    for c, w in ((BLACK, thick + 4), (color, thick)):
        cv2.ellipse(out, tuple(map(int, at)), (int(r), int(r)), -90, 0, 360 * share, c, w, cv2.LINE_AA)


def draw_wheel(out, rest, wheel, k, seen):
    """The wheel that is not there: the hand holds it at the top. k: pixels of the drawing for the width of the camera's picture"""
    cm = rest.r * k / hs.FIST
    R = 9.5 * cm
    x, y, a = rest.x * k, rest.y * k + R, math.asin(max(-0.95, min(0.95, wheel.cm / 9.5)))
    ring(out, (x, y), R, thick=7)
    for u in (a, a + 2.1, a - 2.1):                      # three spokes, one points to the hand
        line(out, (x, y), (x + R * math.sin(u), y - R * math.cos(u)), thick=5)
    if seen:
        cv2.circle(out, (int(x + R * math.sin(a)), int(y - R * math.cos(a))), 9, rc.YELLOW, -1, cv2.LINE_AA)
    says = "NOT SEEN" if not seen else "STRAIGHT" if not wheel.turn else "%s %d %%" % ("LEFT" if wheel.turn > 0 else "RIGHT", round(100 * abs(wheel.turn)))
    words(out, max(int(x - R), 6), max(int((rest.y - 1.9 * rest.r) * k), 30), 260, 0.9, (says, rc.WHITE), box=True)


def draw_stick(out, rest, stick, k, seen, free):
    """The gate of the gear stick. Up in the drawing = the hand is pushed forward. The gear that is in has a white box. free: may the hands drive, or must the stick go to N first?"""
    cm = rest.r * k / hs.FIST
    x, y, high = rest.x * k, rest.y * k, 6.5 * cm
    side = max(-1.3 * hs.COLUMN, min(1.3 * hs.COLUMN, stick.side))
    deep = max(-0.62, min(0.62, 0.40 * stick.deep / hs.INTO))
    line(out, (x - hs.COLUMN * cm, y), (x + hs.COLUMN * cm, y))
    if seen:
        line(out, (x, y + high + 60), (x + side * cm, y - deep * high), rc.YELLOW, 5)
    for i in (-1, 0, 1):
        u = x + i * hs.COLUMN * cm
        line(out, (u, y - high), (u, y + high))
        for j in (1, -1):
            gear, v = hs.ROWS[i, j], y - j * (high + 4)
            on = gear == stick.gear
            cv2.rectangle(out, (int(u - 17), int(v - 19)), (int(u + 17), int(v + 19)), rc.WHITE if on else BLACK, -1)
            cv2.putText(out, str(gear), (int(u - 11), int(v + 11)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, BLACK if on else rc.WHITE, 3 if on else 2, cv2.LINE_AA)
    for r, color in ((15, BLACK), (12, rc.YELLOW)) if seen else ():
        cv2.circle(out, (int(x + side * cm), int(y - deep * high)), r, color, -1, cv2.LINE_AA)
    says = "NOT SEEN" if not seen else "TO N FIRST" if not free else "GEAR %d" % stick.gear if stick.gear else "N = NO GEAR"
    words(out, min(int(x - 7 * cm), out.shape[1] - 210), max(int(y - high - 34), 30), 200, 0.9, (says, rc.WHITE), box=True)


def draw_hands(camera, keys, photo=True):
    """The left side of the window. photo=False: the same without the picture of the person, for the film that is saved"""
    out = np.full((HAND[1], HAND[0], 3), DARK, np.uint8)
    with camera.lock:
        view, eyes, wheel, stick, seen = camera.view, camera.eyes, camera.wheel, camera.stick, time.perf_counter() - camera.t_seen < GONE_S
    state, rests = eyes.state, eyes.rest                 # the camera part goes on meanwhile and may begin to learn anew
    if not camera.on or view is None:
        x0, y0, x1, y1 = BUTTON
        if not camera.on:
            cv2.rectangle(out, (x0, y0), (x1, y1), rc.WHITE, -1)
            cv2.rectangle(out, (x0 + 6, y0 + 6), (x1 - 6, y1 - 6), BLACK, 3)
            cv2.putText(out, "C = CAMERA ON", (x0 + 60, y0 + 78), cv2.FONT_HERSHEY_SIMPLEX, 2.0, BLACK, 5, cv2.LINE_AA)
            words(out, x0, y0 - 30, x1 - x0, 0.8, ("DRIVE WITH YOUR HANDS: press C or click here", rc.WHITE))
        words(out, x0, y1 + 50, x1 - x0, 0.8, (camera.word if camera.word else "It switches on the camera of this laptop.", rc.YELLOW if camera.word else rc.WHITE),
              ("No picture of it is saved, none is sent.", rc.WHITE), ("Until then you drive with the keys, as in Manual Car.", rc.WHITE))
        return out
    k = min(HAND[0], HAND[1] * view.shape[1] / view.shape[0])                    # so wide is the picture in the window
    left = (HAND[0] - int(k)) // 2
    area = out[:int(k * view.shape[0] / view.shape[1]), left:left + int(k)]
    if photo:
        area[:] = cv2.resize(view, (area.shape[1], area.shape[0]))
    if state != "FOLLOW" or None in rests:
        for (x, y), name in zip(he.CIRCLES, ("WHEEL", "GEAR STICK")):
            ring(area, (x * k, y * k), 0.066 * k, rc.WHITE, 3)
            if state == "HOLD" and eyes.done:
                ring(area, (x * k, y * k), 0.080 * k, rc.YELLOW, 8, eyes.done)
            words(area, int((x - 0.066) * k), int((y + 0.066) * k + 34), 230, 0.8, (name, rc.WHITE), box=True)
        return out
    if not seen:                                         # nobody steers: straight on, no gear
        wheel, stick = hs.Wheel(), hs.Stick()
    draw_wheel(area, rests[0], wheel, k, seen)
    draw_stick(area, rests[1], stick, k, seen, keys.free or not keys.road)      # who practises without the car wants to see the gear too
    for q, rest in zip(eyes.hands, rests):
        if seen and q:
            ring(area, (q.x * k, q.y * k), q.r * k, rc.GREEN, 2)
        else:                                            # where the hand is expected
            ring(area, (rest.x * k, rest.y * k), rest.r * k, ORANGE, 4)
            cv2.putText(area, "?", (int(rest.x * k) - 12, int(rest.y * k) + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.4, ORANGE, 4, cv2.LINE_AA)
    return out


def advice(camera, keys):
    """What the person should do now: (big words, colour), smaller words"""
    eyes = camera.eyes
    if not camera.on or camera.view is None:
        return ("KEYS DRIVE", rc.WHITE), "Bad light? Print markers.png and hold one card in each hand."
    if camera.word:
        return (camera.word, ORANGE), ""
    if eyes.state != "FOLLOW" and ": " in eyes.hint:     # what went wrong, and what helps
        wrong, helps = eyes.hint.split(": ", 1)
        return (wrong, ORANGE), "What helps: %s." % helps
    if eyes.state == "EMPTY":
        return ("STEP 1 of 2:  " + eyes.hint, rc.YELLOW), "The camera must see your place once without hands."
    if eyes.state == "HOLD":
        return ("STEP 2 of 2:  " + eyes.hint, rc.YELLOW), "Two fists, knuckles to the screen, for 2 seconds. It does not see them? Hands down, then L."
    if camera.order(time.perf_counter()) is None:
        return ("HANDS NOT SEEN, THE CAR STOPS", ORANGE), "Put both fists back into the circles with the ?. If that does not help: L = learn them again."
    if not keys.road:
        return ("NO PICTURE FROM THE CAR, THE HANDS DO NOT DRIVE", ORANGE), "Without the car you can practise: wheel and gear stick follow your hands."
    if not keys.free:
        return ("GEAR STICK TO N (the middle), then your hands drive", rc.YELLOW), "Or hold both hands still for 2 seconds: that is the new middle."
    return ("HANDS DRIVE: GEAR %d" % keys.gear if keys.gear else "HANDS READY: move the stick into a gear", rc.GREEN), "Forward to the screen: 1 3 5.   Back to you: 2 4 6.   Middle = N = stop."


class Window:
    """Takes the place of race_car.draw and race_car.on_screen"""

    def __init__(self, camera, keys):
        self.camera, self.keys, self.old = camera, keys, rc.on_screen

    def on_screen(self):
        self.old()
        cv2.setMouseCallback(rc.TITLE, self.click)

    def click(self, what, x, y, *_):
        x0, y0, x1, y1 = BUTTON
        if what == cv2.EVENT_LBUTTONDOWN and not self.camera.on and x0 <= x <= x1 and y0 <= y - rc.BAR <= y1:
            self.camera.switch()

    def draw(self, img, head, color, second, third="", marks=(), road=None):
        """The black bar with the text of Manual Car; on the left the hands and what to do; on the right the car's picture, the map, the keys"""
        out = np.zeros((rc.HIGH, rc.WIDE, 3), np.uint8)
        out[rc.BAR:rc.BAR + HAND[1], :LEFT] = draw_hands(self.camera, self.keys)
        out[rc.BAR:rc.BAR + CAR[1], LEFT:] = cv2.resize(img, CAR) if img.shape[1] != CAR[0] else img
        words(out, LEFT + 10, rc.BAR + CAR[1] - 12, 400, 0.6, ("THE CAR'S CAMERA", rc.WHITE), box=True)
        rc.draw_road(out[rc.BAR + CAR[1]:, LEFT:LEFT + 300], road)
        out[rc.BAR + CAR[1]:, LEFT + 300:] = 35
        big, small = advice(self.camera, self.keys)
        words(out, 16, rc.BAR + HAND[1] + 50, LEFT - 48, 1.2, big)
        words(out, 16, rc.BAR + HAND[1] + 96, LEFT - 48, 0.75, (small, rc.WHITE), ("C = camera off   L = learn the hands again   SPACE = stop   the arrow keys always win" if self.camera.on else "", rc.WHITE))
        if head.startswith("READY"):
            head = "READY: drive with your hands or with the ARROW KEYS" if self.camera.on else "READY: press C for your hands, or hold the ARROW KEYS"
        elif head.startswith("YOU DRIVE") and self.keys.free:
            head = "HANDS DRIVE" + head[9:]
        rc.write(out, 42, 1.3, 3, (head, color))
        rc.write(out, 74, 0.7, 2, *second)
        rc.write(out, 99, 0.6, 1, (third, rc.WHITE), rc.laptop())
        return out


class Film(rc.Recording):
    """The recording of a drive. The picture of the person in front of the laptop is not in it, only the drawn wheel and stick, and where the hands were in numbers"""
    camera = keys = None

    def add(self, img, shown, row):
        clean = shown.copy()
        clean[rc.BAR:rc.BAR + HAND[1], :LEFT] = draw_hands(self.camera, self.keys, photo=False)
        with self.camera.lock:
            wheel, stick = self.camera.wheel, self.camera.stick
            row[-4] = "%s who=%s wheel_cm=%.1f side_cm=%.1f deep=%.3f stick=%d" % (row[-4], "hands" if self.keys.free else "keys", wheel.cm, stick.side, stick.deep, stick.gear)
        super().add(img, clean, row)


def main():
    source = sys.argv[5] if len(sys.argv) > 5 else 0     # only for testing: a film instead of the camera
    camera = HandCamera(source)

    def keyboard(test=None):
        keys = HandKeys(test)
        window.keys = Film.keys = keys
        return keys
    HandKeys.camera = Film.camera = camera
    window = Window(camera, None)
    mc.TITLE = rc.TITLE = TITLE
    rc.HERE = HERE
    mc.Keys, mc.Hands, rc.draw, rc.on_screen, rc.Recording = keyboard, Driver, window.draw, window.on_screen, Film
    try:
        mc.main()
    finally:
        camera.alive = camera.on = False
        camera.join(3.0)


if __name__ == "__main__":
    main()
