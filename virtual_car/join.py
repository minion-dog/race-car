"""Starts one of our programs so that it drives a virtual car and not the real one. No line of the program is changed.

    python join.py <address of the car> <number of the car> <the program's .py file>        for example  join.py 127.0.0.2 1 ..\\race_car\\race_car.py

It works with every program that uses race_car.py for camera and commands: Race Car 9 and later, Manual Car, signs, QR bridges.
- the program finds the camera and the car at the address of the virtual car
- several programs may run at the same time: each gets its own door, so none closes the other
- its drives are saved in virtual_car/drives, never beside those of the real car, and its window says SIMULATION
- the window of the game can press its keys (W, G, SPACE, Q), so all cars start at the same moment
- a mistake in its driver is written into logs/car_<number>.txt with the line where it happened"""
import ctypes
import functools
import importlib
import multiprocessing as mp
import os
import select
import socket
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
APART = int(os.environ.get("VIRTUAL_APART", "0"))      # only for tests, see virtual_car.py
DOOR, KEYS = 47300 + APART, 47400 + APART                              # + number of the car. The door of the real programs is 47123: a window that is open for the real car stays open
if len(sys.argv) > 3:                                  # Windows starts the processes of the program anew and reads this file again there: what it needs to know must be where they find it
    os.environ["VIRTUAL_CAR"] = "|".join((sys.argv[1], sys.argv[2], str(Path(sys.argv[3]).resolve())))
if "VIRTUAL_CAR" not in os.environ:
    sys.exit(__doc__)
ADDRESS, NUMBER, FILE = os.environ["VIRTUAL_CAR"].split("|")
NUMBER, FILE = int(NUMBER), Path(FILE)
SIZE = float(os.environ.get("VIRTUAL_SIZE", "1"))      # its window is so big
HIDDEN, GAME = bool(os.environ.get("VIRTUAL_HIDDEN")), int(os.environ.get("VIRTUAL_GAME", "0"))      # no window of its own: the window of the game shows everything. And the process of the game: when it is gone, this one ends too
PLACE = [int(q) for q in os.environ.get("VIRTUAL_PLACE", "0,0").split(",")]
sys.argv = [str(FILE)]                                 # the program must not take our arguments for its own
RACE = next((q for q in (FILE.parent, FILE.parent.parent / "race_car", FILE.parent / "program", FILE.parent.parent / "prog") if (q / "race_car.py").exists()), None)
if RACE is None:
    sys.exit("There is no race_car.py beside %s" % FILE)
sys.path[:0] = [str(FILE.parent), str(RACE)]
import cv2  # noqa: E402
import race_car as rc  # noqa: E402


class Live(rc.Camera):
    """The program is told that this is a simulation, but the camera is a live one, exactly as at the car"""

    def __init__(self, source, is_file):
        self.night = None
        if os.environ.get("VIRTUAL_NIGHT"):            # it is dark in the game: every picture goes through the night eyes first
            sys.path.append(str(HERE.parent / "dark"))
            from night import Night
            self.night = Night()
        super().__init__(source, False)

    def put(self, img):
        super().put(self.night.lift(img) if self.night else img)


rc.SOURCE, rc.CAR, rc.IS_FILE, rc.Camera = "rtsp://%s/live/ch00_1" % ADDRESS, (ADDRESS, 23458), True, Live
program = rc if FILE.stem == "race_car" else importlib.import_module(FILE.stem)
rc.TITLE = "%s (car %d, SIMULATION)" % (rc.TITLE, NUMBER)
if getattr(program, "TITLE", None) and program is not rc:
    program.TITLE = rc.TITLE
rc.HERE = program.HERE = Path(os.environ.get("VIRTUAL_DRIVES") or HERE / "drives") / ("%s_car_%d" % (rc.TITLE.split(" (")[0].replace(" ", "_"), NUMBER))


def loud(driver):
    """The driver of the program, and every mistake in it says where it happened. (The program only keeps the name of the mistake and drives on: right for the car, but not enough to find it)"""
    said = set()

    def tell(do):
        @functools.wraps(do)
        def call(*given, **more):
            try:
                return do(*given, **more)
            except Exception as e:
                if repr(e) not in said:                # it may come again in every picture
                    said.add(repr(e))
                    print("A MISTAKE IN THE DRIVER\n" + traceback.format_exc(), file=sys.stderr, flush=True)
                raise
        return call
    return type(driver.__name__, (driver,), {n: tell(getattr(driver, n)) for n in ("start", "see", "wait", "act", "seen_map") if hasattr(driver, n)})


if hasattr(rc, "RaceDriver"):
    rc.RaceDriver = loud(rc.RaceDriver)


def door():
    """Instead of race_car.only_one: only one program for every virtual car"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(40):
        try:
            s.bind(("127.0.0.1", DOOR + NUMBER))
            s.setblocking(False)
            return s
        except OSError:
            s.sendto(b"close", ("127.0.0.1", DOOR + NUMBER))
            time.sleep(0.1)
    sys.exit("Another program drives virtual car %d and does not close." % NUMBER)


class Window:
    """The program's own window, smaller when several run, and with keys that come from the window of the game"""

    def __init__(self):
        self.ears = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.ears.bind(("127.0.0.1", KEYS + NUMBER))
        self.ears.setblocking(False)
        self.game, self.looked = ctypes.windll.kernel32.OpenProcess(0x00100000, False, GAME) if HIDDEN and GAME else None, 0.0
        if HIDDEN:
            nothing = lambda *_, **__: None
            cv2.namedWindow = cv2.imshow = cv2.moveWindow = cv2.resizeWindow = cv2.setWindowTitle = cv2.setMouseCallback = cv2.destroyWindow = cv2.destroyAllWindows = nothing
            cv2.getWindowProperty, cv2.getWindowImageRect, cv2.waitKey, cv2.waitKeyEx = lambda *_: 1.0, lambda *_: (0, 0, 1440, 720), self.listen, self.listen
            return
        self.show, self.key, self.click, self.placed = cv2.imshow, cv2.waitKey, cv2.setMouseCallback, False
        cv2.imshow, cv2.waitKey, cv2.setMouseCallback = self.imshow, self.wait, self.mouse

    def listen(self, ms=0):
        """Instead of cv2.waitKey: only the keys of the game. When the game is gone nobody could close this program any more, so it ends"""
        if self.game and time.perf_counter() - self.looked > 1.0:
            self.looked = time.perf_counter()
            if ctypes.windll.kernel32.WaitForSingleObject(self.game, 0) == 0:
                return ord("q")
        try:
            return self.ears.recv(8)[0] if select.select([self.ears], [], [], max(ms, 1) / 1000)[0] else -1
        except (OSError, IndexError):
            return -1

    def mouse(self, title, do, *more):
        """The window is smaller than the program thinks: a click counts where it is in the program's own picture"""
        self.click(title, lambda event, x, y, *rest: do(event, int(x / SIZE), int(y / SIZE), *rest), *more)

    def imshow(self, title, img):
        self.show(title, img if SIZE == 1 else cv2.resize(img, None, fx=SIZE, fy=SIZE, interpolation=cv2.INTER_AREA))
        if not self.placed:
            cv2.moveWindow(title, *PLACE)
            self.placed = True

    def wait(self, ms=0):
        key = self.key(ms)
        if key & 0xFF == 0xFF:
            try:
                return self.ears.recv(8)[0]
            except (OSError, IndexError):
                pass
        return key


def keys_of_the_game():
    """You with the arrow keys: they count while the window of the game is in front, because this program shows none"""
    def front(self):
        whose = ctypes.c_ulong()
        self.user.GetWindowThreadProcessId(self.user.GetForegroundWindow(), ctypes.byref(whose))
        return whose.value == GAME
    if HIDDEN and GAME and FILE.stem == "manual_car":
        program.Keys.front = front


def main():
    rc.only_one = door
    keys_of_the_game()
    rc.on_screen = lambda: None                        # it has its place already
    rc.HERE.mkdir(parents=True, exist_ok=True)
    window = Window()                                  # noqa: F841  must live as long as the program
    try:
        (program.main if hasattr(program, "main") else rc.main)()
    except Exception:
        for p in mp.active_children():
            p.terminate()
        rc.stop_car()
        raise


if __name__ == "__main__":
    mp.freeze_support()
    main()
