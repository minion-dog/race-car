"""Hand Car: you drive with your hands in the air, in front of the laptop's camera. One hand holds a steering wheel that is not there, the other one a gear stick with 6 gears.
It is Manual Car with another keyboard: the hands press the keys. Real keys work all the time and always win: arrow keys or W A S D = drive, 1-6 = gear, SPACE = stop and save the drive, Q = quit.
C = switch the laptop's camera on and off (before that it is never opened). L = both hands take hold anew.
The hands drive only while all of this is true, else throttle off and wheels straight: the wheel hand was seen in the last 0.4 s, the car's picture is younger than 0.45 s, this window is in front, and after every
stop, real key or pause of more than 3 s the gear stick was in the middle (N) once. The gear stays in while the stick hand is away. No picture of the laptop's camera is saved or sent anywhere."""
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), *(str(q) for q in (HERE.parent / "manual_car",) if not (HERE / "manual_car.py").exists())]      # an installed copy has manual_car.py beside it, the project has it next door
import manual_car as mc  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import hand_sees  # noqa: E402
import hand_stick as hs  # noqa: E402
import hand_view as view  # noqa: E402
from hand_camera import HandCamera  # noqa: E402

rc = mc.rc
TITLE = "Hand Car"
BACK_S = 3.0                                             # the wheel hand was gone for less than this: the car goes on in the same gear. After a longer pause it waits for N
ROAD_S = 0.45                                            # the car's picture is older: the hands do not drive
STEER_S = 0.10                                           # so quickly the wheels follow the hand, from the middle all the way (s)
KEY_C, KEY_L = (0x43,), (0x4C,)                          # Windows key codes: the same place on every keyboard, also a Hebrew one
mc.GEARS = 16.0, 22.0, 28.0, 35.0, 45.0, 60.0            # cm/s, slower than with the keys: hands in the air are less exact (wish of 28 Dec), and no gear is full throttle


class HandKeys(mc.Keys):
    """The keyboard of Manual Car, made of hands: while the stick is in a gear, "arrow up" is held, and the wheel holds "left" or "right" a little or all the way (0 to 1).
    A real key takes the car away from the hands. They get it back when the stick was in N"""
    camera, driver, road, free, turn, gear, tapped, t_free = None, None, True, False, 0.0, 0, (), -9.0

    def front(self):
        """Asked first, 100 times a second: here it is decided who drives"""
        here, real = super().front(), super().held
        for code, what in ((KEY_C, self.camera.switch), (KEY_L, self.camera.learn_again)):
            down = here and bool(real(code))
            if down and code not in self.tapped:
                what()
            self.tapped = (*(q for q in self.tapped if q != code), *((code,) if down else ()))
        now, mine = time.perf_counter(), here and self.road and not any(real(k) for k in (mc.UP, mc.DOWN, mc.LEFT, mc.RIGHT, mc.SPACE))
        order = self.camera.order(now) if mine else None
        self.free = order is not None and (self.free or order[2] or now - self.t_free < BACK_S)
        self.t_free = now if self.free else self.t_free if mine else -9.0      # a key, another window or no picture of the car: N first
        self.turn, self.gear = order[:2] if self.free else (0.0, 0)
        return here

    def held(self, codes):
        if super().held(codes):
            return 1
        if codes == mc.LEFT:
            return max(self.turn, 0.0)
        if codes == mc.RIGHT:
            return max(-self.turn, 0.0)
        if codes == mc.DOWN:
            return int(self.gear == hs.R)
        return int(self.gear > 0 and codes == mc.UP or self.gear != 0 and codes[0] == 0x30 + max(self.gear, 1))      # R goes back with the slowest gear


class Driver(mc.Hands):
    """The thread of Manual Car that sends the commands. It also tells the hands how old the car's picture is"""
    ramp = mc.OUT_S

    def think(self, now, dt):
        self.keys.driver = self
        self.keys.road = now - self.picture[1] < ROAD_S
        mc.OUT_S = STEER_S if self.keys.free else self.ramp      # a key is on or off, so the wheels go there slowly. A hand moves slowly by itself: the wheels follow at once
        super().think(now, dt)


# ---------------------------------------------------------------- the window


class Window:
    """Takes the place of race_car.draw and race_car.on_screen: the car's picture with the instruments of the simulator, over it the wheel, the gears and the hands"""

    def __init__(self, camera, keys, sees=None):
        self.camera, self.keys, self.old, self.mouse, self.last, self.hud = camera, keys, rc.on_screen, (-1, -1), None, view.WayHud and view.WayHud()
        self.sees, self.word = sees, ""                   # hand_sees.Sees: the names of what the car sees

    def on_screen(self):
        self.old()
        cv2.setMouseCallback(rc.TITLE, self.click)

    def click(self, what, x, y, *_):
        self.mouse = x, y
        x0, y0, x1, y1 = view.BUTTON
        if what == cv2.EVENT_LBUTTONDOWN and not self.camera.on and x0 <= x <= x1 and y0 <= y <= y1:
            self.camera.switch()

    def values(self, head, road):
        """What the instruments show, from the words and the numbers of Manual Car"""
        d, on = self.keys.driver, re.match(r"YOU DRIVE +([\d.]+) s +([\d.]+) laps", head)
        i = dict(word="HANDS DRIVE" if on and self.keys.free else "YOU DRIVE" if on else "", source="SIMULATION" if str(rc.CAR[0]).startswith("127.") else "REAL CAR", flag=False)
        if on:
            i.update(time=float(on[1]), laps=float(on[2]))
        if road and road[0] is not None and len(road[0]) > 1:
            i.update(car=road[2], trail=np.array(road[0], float)[:, :2])
        self.word = i["word"]
        if view.mirrored(self.camera):                   # the mirror lies where the word is: the word is written below it
            i["word"] = ""
        if d is not None and not (self.camera.on and self.camera.view is not None):      # with the keys: the whole set of instruments. With the hands the big wheel shows it
            i.update(v=d.v, steer=-d.wheel, throttle=(d.gas - 128) / 127, gear="%d of 6" % d.gear)
        return i

    def draw(self, img, head, color, second, third="", marks=(), road=None):
        big, d = cv2.resize(img, (view.W, view.H)), self.keys.driver
        if self.sees is not None and self.keys.road:
            self.sees.put(img, time.perf_counter(), d.v if d else 0.0)
        self.last = img, self.hud.draw(big, self.values(head, road)) if self.hud else big, head, third      # the instruments are drawn once, for the window and for the film
        return self.paint(True)

    def paint(self, photo):
        """photo: False = without the person"""
        (img, out, head, third), d = self.last, self.keys.driver
        out, ui = out.copy(), view.ui
        said, mirror = "" if head.startswith("YOU DRIVE") else "READY" if head.startswith("READY") else head, view.mirrored(self.camera)
        view.draw(out, self.camera, self.keys.free, self.keys.road, d.v if d else None, photo, self.mouse, img, self.sees.things(time.perf_counter()) if self.sees is not None and self.keys.road else (), self.word or (said if not self.keys.road else ""))
        if said and not mirror and not (self.camera.on and self.camera.view is not None and self.keys.road):
            ui.text(out, said, 640, 40, 26 if len(head) < 45 else 19, ui.WHITE, 700, "center")
        ui.glass(out, 0, 698, view.W, 22, ui.NIGHT, 0.7)
        ui.text(out, third if third.startswith("Saved") else "C = camera   L = take hold anew   SPACE = stop and save   Q = quit   arrow keys always win   " + rc.laptop()[0], 640, 714, 14, ui.WHITE, 500, "center")
        return out


class Film(rc.Recording):
    """The recording of a drive. The picture of the person in front of the laptop is not in it, only the drawn wheel and stick, and where the hands were in numbers"""
    camera = keys = window = None

    def __init__(self, text):
        super().__init__(text, (view.W // 2, view.H // 2))

    def add(self, img, shown, row):
        clean = self.window.paint(False)
        with self.camera.lock:
            wheel, stick = self.camera.wheel, self.camera.stick
            row[-4] = "%s who=%s wheel_cm=%.1f stick_x=%.3f stick_up=%.3f stick=%d" % (row[-4], "hands" if self.keys.free else "keys", wheel.cm, stick.x, stick.up, stick.gear)
        super().add(img, clean, row)


def main():
    source = sys.argv[5] if len(sys.argv) > 5 else 0     # only for testing: a film instead of the camera
    camera = HandCamera(source)

    def keyboard(test=None):
        keys = HandKeys(test)
        window.keys = Film.keys = keys
        return keys
    HandKeys.camera = Film.camera = camera
    window = Film.window = Window(camera, HandKeys, hand_sees.Sees(mc.ln.LENS))
    mc.TITLE = rc.TITLE = TITLE
    rc.WIDE, rc.HIGH, mc.arrows = view.W, view.H, lambda *_: None
    rc.HERE = HERE
    mc.Keys, mc.Hands, rc.draw, rc.on_screen, rc.Recording = keyboard, Driver, window.draw, window.on_screen, Film
    try:
        mc.main()
    finally:
        camera.alive = camera.on = False
        camera.join(3.0)


if __name__ == "__main__":
    main()
