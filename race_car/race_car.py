"""Race Car 26: a warm-up lap, in which it learns the road by itself, with its own camera only; then the race of 60 seconds on the path with the lowest lap time.
W = warm-up lap only: it stops by itself as soon as it knows the road. Then G = race: the 60 seconds and the laps count from the moment of the key. G without W: warm-up lap and race in one go, the race counts from its first fast meter.
SPACE = stop, A = automatic speed (one gear faster after every clean lap), 1-6 = fixed speed, N = another board, T = turning test (four circles, needs 1 x 1 m of free space), Q or the X of the window = quit.
While the program is open it remembers the road it saw itself: at the next G the car may stand anywhere, it finds its place by camera. Nothing is stored on disk, no board is known in advance.
Packet and addresses: course starter, github.com/naomital/my-car-control."""
import csv
import ctypes
import gc
import math
import multiprocessing as mp
import os
import queue
import shutil
import socket
import sys
import threading
import time
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # before numpy, also in the driving process: small matrices are faster with one thread
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
TWO = os.environ.get("RACE_OTHERS") == "1"              # the second start file: it looks for another car on the road
SMALL = TWO and os.environ.get("RACE_SMALL") == "1"     # and another one: also for small things and people
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core import serve  # noqa: E402
from race_driver import GEARS, RaceDriver  # noqa: E402
from wifi import Wifi  # noqa: E402

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "rtsp://172.16.11.1/live/ch00_1"     # arguments: only for testing
CAR = (sys.argv[2] if len(sys.argv) > 2 else "172.16.11.1", int(sys.argv[3]) if len(sys.argv) > 3 else 23458)
IS_FILE = len(sys.argv) > 1
BASE = bytes.fromhex("ca47d500000000006680808000008099")
RACE_S, WARM_S, TITLE, RING = 60.0, 120.0, "Race Car 26", 64      # the race, the longest warm-up; RING = how many pictures the window may be behind
SAME = 0.5                                            # it has raced (word RACE) for so many laps on the road it knew: then this is not another board
GAP_S = 0.04                                          # a command after every picture (29 a second, Race Car 1 did the same), and one more when the last is this old
MISTAKES = 8                                          # the driver makes a mistake (exception) in more pictures than this, one after the other: stop. So many lost pictures (0.27 s) it drives over from memory
HERE = Path(__file__).resolve().parent
GREEN, RED, WHITE, YELLOW, BLUE = (80, 230, 80), (60, 60, 255), (255, 255, 255), (0, 230, 255), (255, 190, 40)
WIDE, HIGH, BAR, ZOOM = 1440, 720, 108, 1.7           # the window: black bar with all the text, under it the whole camera picture, beside that the map
LAST = ("roll", "pull", "yaw")                         # the same, the newest columns are the last ones: rad, 1/cm
WORDS = {"LEARN": ("learning the road", GREEN), "FIND": ("knows the road, looks where it is", GREEN), "RACE": ("fastest path", GREEN), "READY": ("knows the road, stops on the next straight", GREEN), "STOPPING": ("knows the road, stops", GREEN), "MAP READY": ("KNOWS THE ROAD", GREEN),
         "WRONG WAY": ("WRONG WAY, TURN ME", RED), "HOLD": ("line gone, driving from memory", YELLOW), "BACK": ("off the road, pulled back", YELLOW), "NO LINE": ("I do not see the line", RED)}
KEYS = "W = warm-up lap   G = race   SPACE = stop   A = automatic speed   1-6 = fixed speed   N = another board   T = turning test   Q = quit"
INFO = ("v", "along", "beside", "angle", "quality", "goal", "lost", "laps", "gear", "map_dashes", "state", "gain_left", "gain_right", "power", "sure", "plan_s", "tilt")      # from the driver, one column each


def only_one():
    """Two open windows fight: the idle one keeps sending STOP. A new window therefore closes the old one (Line Car 2, 3 and Race Car 1 use the same door)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(40):
        try:
            s.bind(("127.0.0.1", 47123))
            s.setblocking(False)
            return s
        except OSError:
            knock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            knock.sendto(b"close", ("127.0.0.1", 47123))
            knock.close()
            time.sleep(0.1)
    print("Another car window is open and does not close. Close it by hand.", flush=True)
    sys.exit(1)


def told_to_close(s):
    try:
        return s.recv(16) == b"close"
    except OSError:
        return False


def why_no_picture():
    """(what is wrong, what to do), checked on this laptop right now."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(CAR)
        mine = s.getsockname()[0]
        s.close()
    except OSError:
        mine = "none"
    if CAR[0].split(".")[:2] != mine.split(".")[:2]:
        return "NOT ON THE CAR'S WIFI", "Laptop address: %s. Pick the car's WiFi in Windows and wait here." % mine
    try:
        socket.create_connection((CAR[0], 554), 3).close()
    except OSError:
        return "THE CAR'S CAMERA DOES NOT ANSWER", "Right WiFi. Switch the car off, wait 5 seconds, switch it on."
    return "CAMERA ANSWERS, BUT SENDS NO PICTURE", "Close the Race App and phone apps. Then switch the car off, wait 5 s, and on."


class Doctor(threading.Thread):
    """Finds out why there is no picture, without holding up the window."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        self.camera, self.text, self.on = camera, ("CONNECTING...", "Looking for the car"), True
        self.start()

    def run(self):
        time.sleep(3)
        while self.on:
            if time.perf_counter() - self.camera.t > 2.0 or self.camera.img is None:
                new = why_no_picture()
                if new != self.text:
                    print("%s  %s" % new, flush=True)
                self.text = new
            else:
                self.text = "NO PICTURE FROM THE CAR", "It connects again by itself. Looking for the reason..."
            time.sleep(2)


class Seen:
    """What the window knows about the pictures."""
    img, t, ended = None, 0.0, False


def stop_car():
    """From the window, when the driving part is gone."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    p = bytearray(BASE)
    p[9] = p[10] = 0x80
    p[14] = p[9] ^ p[10] ^ p[11]
    for _ in range(5):
        try:
            s.sendto(bytes(p), CAR)
        except OSError:
            pass
        time.sleep(0.02)
    s.close()


class Camera(threading.Thread):
    """Always keeps only the newest picture. Runs in the driving process."""

    def __init__(self, source, is_file):
        super().__init__(daemon=True)
        self.source, self.is_file = source, is_file
        self.img, self.t, self.n, self.on, self.ended, self.fresh = None, 0.0, 0, True, False, threading.Event()
        self.start()

    def put(self, img):
        self.img, self.t = img, time.perf_counter()
        self.n += 1
        self.fresh.set()

    def run(self):
        if self.source.startswith("shm:"):                 # only for testing: pictures of a simulated car
            return self.simulated()
        while self.on:
            if self.is_file:
                cap = cv2.VideoCapture(self.source)
            else:                                          # one decoder thread = the shortest delay
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
            good = time.perf_counter()
            while self.on and cap.isOpened():
                ok, img = cap.read()
                if not ok:
                    if self.is_file or time.perf_counter() - good > 2.5:
                        break
                    time.sleep(0.01)                       # one bad picture is not a lost connection
                    continue
                good = time.perf_counter()
                if img.shape[:2] != (360, 640):
                    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                self.put(img)
                if self.is_file:
                    time.sleep(1 / 26)
            cap.release()
            self.ended = self.is_file
            if self.is_file:
                return
            time.sleep(0.5)

    def simulated(self):
        s = shared_memory.SharedMemory(name=self.source[4:])
        num, buf, last = np.ndarray((2,), np.int64, s.buf, 0), np.ndarray((360, 640, 3), np.uint8, s.buf, 16), 0
        while self.on:
            if int(num[0]) == last:
                time.sleep(0.001)
                continue
            last = int(num[0])
            self.put(buf.copy())


def first_in_line(most=True):
    """The driving must not wait for other programs, and Windows must not slow it down to save power (a program without a window gets slowed down)."""
    try:
        class Power(ctypes.Structure):
            _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        me, full = ctypes.c_void_p(k.GetCurrentProcess()), Power(1, 1, 0)
        k.SetProcessInformation(me, 4, ctypes.byref(full), ctypes.sizeof(full))
        k.SetPriorityClass(me, 0x80 if most else 0x8000)
    except Exception:
        pass


def when_black_window_closes(what):
    """Its X (or Ctrl+C) ends every program in it at once, the car would keep its last throttle. So what() runs first, 5 s at most."""
    try:
        call = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_ulong)(lambda kind: (what(), 1)[1])
        ctypes.windll.kernel32.SetConsoleCtrlHandler(call, 1)
        return call                                            # must be kept as long as the program runs
    except Exception:
        return None


def laptop():
    """The battery of this laptop. Without wall power Windows makes the program slower."""
    try:
        b = (ctypes.c_ubyte * 12)()
        if ctypes.windll.kernel32.GetSystemPowerStatus(b) and b[2] <= 100:
            return "laptop battery %d %%%s" % (b[2], "" if b[0] else ", NOT ON WALL POWER"), WHITE if b[0] else YELLOW if b[2] > 20 else RED
    except Exception:
        pass
    return "", WHITE


def outlines(walls):
    """The solid lines in the picture as shapes, for the window"""
    if walls is None:
        return []
    return [cv2.approxPolyDP(q, 1.5, True)[:, 0].astype(np.int16) for q in cv2.findContours(walls, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if len(q) > 8]


def thin(P):
    """200 points are enough for the small map."""
    return None if P is None or len(P) < 2 else np.asarray(P, np.float32)[::len(P) // 200 + 1, :2]


def think(pipe):
    """A third process: it works out the road while the car drives on."""
    first_in_line(False)
    cv2.setNumThreads(1)
    serve(pipe)


def drive(orders, out, ring_name, source, is_file, car, core):
    """The driving process. The window lives in another process and can never hold it up. Two threads: this one looks at the pictures,
    "hands" listens to the window and keeps the commands going when a picture takes long."""
    first_in_line()
    cv2.setNumThreads(2)
    sys.setswitchinterval(0.001)                               # the two threads take turns quickly
    ring = shared_memory.SharedMemory(name=ring_name)
    shots = np.ndarray((RING, 360, 640, 3), np.uint8, ring.buf)
    camera, sock = Camera(source, is_file), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    brain, lock, todo, log = RaceDriver(auto=True, core=core), threading.Lock(), queue.SimpleQueue(), deque()
    go, driving, last, t_look, n_look, t_send, errors, cmd, error, bad, slip = False, False, 0, 0.0, 0, 0.0, 0, (0x80, 0x80, "STOP"), None, 0, {}

    def send(steer, gas):
        nonlocal errors
        p = bytearray(BASE)
        p[9], p[10] = steer, gas
        p[14] = p[9] ^ p[10] ^ p[11]
        try:
            sock.sendto(bytes(p), car)
        except OSError:
            errors += 1

    def facts():                                               # only for the screen and the log: a mistake here must not stop the car
        try:
            return dict(brain.info or {}, **slip)
        except Exception:
            return {}

    def new_commands():                                        # those the window does not have yet
        return [log.popleft() for _ in range(len(log))]

    def steer_now():
        nonlocal cmd, t_send
        with lock:
            t = time.perf_counter()
            cmd = brain.act(t) if go else (0x80, 0x80, "STOP")
            if t - t_look > 0.5:                               # no picture looked at for half a second: let it roll out
                cmd = (cmd[0], 0x80, cmd[2])
            send(cmd[0], cmd[1])
            t_send = t
            if go:
                log.append((t, *cmd, n_look, t_look, facts()))

    def halt():
        nonlocal go
        with lock:
            go = False
            send(0x80, 0x80)

    def halts():
        for _ in range(5):
            halt()
            time.sleep(0.03)

    def fail(e):                                               # a mistake in the program must stop the car, not let it run on
        nonlocal error
        halt()
        if error is None:
            error = ("%s: %s" % (type(e).__name__, e))[:110]
            out.put(("error", error))

    def hands():
        gone = None
        while gone is None or time.perf_counter() - gone < 3.0:
            try:
                while gone is None and orders.poll():
                    o = orders.recv()
                    if o[0] in ("stop", "quit"):               # stand still at once, the rest can wait until the picture is done
                        halt()
                    if o[0] == "quit":
                        gone = time.perf_counter()
                    todo.put(o)
            except (EOFError, OSError):                        # the window is gone
                halt()
                gone = time.perf_counter()
                todo.put(("quit",))
            try:
                if time.perf_counter() - t_send > GAP_S:
                    steer_now()
            except Exception as e:
                fail(e)
            time.sleep(0.003)
        os._exit(1)                                            # the other thread hangs

    def obey(o):
        nonlocal go, driving, error
        if o[0] == "gear":
            brain.automatic(not o[1])                          # 0 = it finds the fastest one by itself
            if o[1]:
                brain.set_gear(o[1])
        elif o[0] == "new":
            brain.forget()
        elif o[0] == "go":
            gc.collect()
            gc.disable()
            log.clear()
            slip.clear()
            error = None
            brain.start(o[1] == "test", o[1] == "learn")
            go = driving = True
        elif o[0] == "stop":
            halt()
            out.put(("log", new_commands()))
            gc.enable()
            if driving:
                driving = False
                brain.stop()

    def look(img, t):
        nonlocal t_look, n_look
        (brain.see if driving else brain.wait)(img, t, last)
        t_look, n_look, took = t, last, time.perf_counter() - t
        steer_now()
        m = brain.seen_map() or {}
        road = thin(m.get("mid")), m.get("line"), m.get("car"), bool(m.get("closed")), *([q for q in map(thin, m.get(k) or ()) if q is not None] for k in ("edges", "old"))
        return driving, ([q[:2] for q in brain.marks], outlines(brain.walls)), float(brain.laps), facts(), road, took * 1e3

    keep = when_black_window_closes(halts)  # noqa: F841
    threading.Thread(target=hands, daemon=True).start()
    try:
        while True:
            note = None
            try:
                while not todo.empty():
                    o = todo.get()
                    if o[0] == "quit":
                        return
                    obey(o)
            except Exception as e:
                fail(e)
            if camera.n != last:
                last, img, t = camera.n, camera.img, camera.t
                try:
                    note, bad = look(img, t), 0
                except Exception as e:                         # one picture that goes wrong is like a lost one: the car drives on from memory. It has to stop only when that goes on
                    bad, slip["mistake"] = bad + 1, "%s: %s" % (type(e).__name__, e)      # in every later line of drive.csv, column "more"
                    if bad > MISTAKES:
                        fail(e)
                shots[last % RING] = img
                out.put(("picture", last, t, cmd, errors, note, new_commands()))
                continue
            if camera.ended:
                out.put(("ended",))
                time.sleep(0.05)
            camera.fresh.wait(0.004)
            camera.fresh.clear()
    finally:
        camera.on = False
        halts()
        out.cancel_join_thread()


class Recording:
    """original.mp4, overlay.mp4, drive.csv (one line a picture) and commands.csv (every command sent), zipped at the end.
    To play a drive again: picture k of original.mp4 is line k of drive.csv, there is the second it came; frame in commands.csv = the newest picture the driver had looked at."""

    def __init__(self, text, size=(WIDE // 2, HIGH // 2)):
        self.size, self.dir = size, HERE / "Drives" / time.strftime("Drive_%Y%m%d_%H%M%S")
        while self.dir.exists():                               # two drives in one second
            self.dir = self.dir.with_name(self.dir.name + "b")
        self.dir.mkdir(parents=True)
        code = cv2.VideoWriter_fourcc(*"mp4v")
        self.original = cv2.VideoWriter(str(self.dir / "original.mp4"), code, 25, (640, 360))
        self.overlay = cv2.VideoWriter(str(self.dir / "overlay.mp4"), code, 25, size)
        self.file = open(self.dir / "drive.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["time", "frame", "wheel", "speed", "word", "steer_byte", "gas_byte", "dashes", "send_errors", "x", "y", "heading", *INFO, "look_ms", "more", *LAST])
        (self.dir / "about.txt").write_text(text, encoding="utf-8")
        self.commands = []

    def add(self, img, shown, row):
        self.original.write(img)
        self.overlay.write(cv2.resize(shown, self.size, interpolation=cv2.INTER_AREA))
        self.csv.writerow(row)

    def close(self, t0):
        self.original.release()
        self.overlay.release()
        self.file.close()
        with open(self.dir / "commands.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "steer_byte", "gas_byte", "word", "frame", "picture_time", *INFO])
            w.writerows(["%.4f" % (t - t0), steer, gas, word, n, "%.4f" % (seen - t0), *[neat(info.get(k)) for k in INFO]] for t, steer, gas, word, n, seen, info in self.commands)
        shutil.make_archive(str(self.dir), "zip", self.dir)
        return self.dir.name + ".zip"


def neat(v):
    return "" if v is None else "%.3f" % v if isinstance(v, (float, np.floating)) else v


def write(out, y, size, thick, *parts):
    """One line of text in the black bar. Too long: smaller letters, so that nothing is ever cut off."""
    parts, font, gap = [q for q in parts if q[0]], cv2.FONT_HERSHEY_SIMPLEX, 26
    need = sum(cv2.getTextSize(q, font, size, thick)[0][0] for q, _ in parts)
    size, x = size * min((WIDE - 30 - gap * len(parts)) / max(need, 1), 1.0), 14
    for q, color in parts:
        cv2.putText(out, q, (x, y), font, size, color, thick, cv2.LINE_AA)
        x += cv2.getTextSize(q, font, size, thick)[0][0] + gap


def draw_road(out, road):
    """What the car has learned so far: the middle of the road yellow, its edges blue, the car an arrow. The planned path is green where it is fast, orange where it is slow. Always scaled to fit."""
    out[:] = 35
    mid, line, car, closed, edges, old = road or (None, None, None, False, [], [])
    line = None if line is None or len(line) < 2 else line
    P = [q for q in (mid, None if line is None else line[:, :2], None if car is None else np.array([car[:2]], np.float32), *edges, *old) if q is not None and len(q)]
    if not P or not all(np.isfinite(q).all() for q in P):
        return
    P, h, w = np.concatenate(P), out.shape[0], out.shape[1]
    low, high = P.min(0), P.max(0)
    k = min((w - 50) / max(high[0] - low[0], 60.0), (h - 50) / max(high[1] - low[1], 60.0))
    x0, y0 = w / 2 - k * (low[0] + high[0]) / 2, h / 2 + k * (low[1] + high[1]) / 2
    dots = lambda Q: np.stack([x0 + k * Q[:, 0], y0 - k * Q[:, 1]], 1).round().astype(np.int32)
    for Q in edges:
        cv2.polylines(out, [dots(Q)], closed, BLUE, 2, cv2.LINE_AA)
    for Q in (*old, mid):
        if Q is not None:
            cv2.polylines(out, [dots(Q)], closed, YELLOW, 1 if closed and line is not None else 2, cv2.LINE_AA)
    if line is not None:
        Q, fast = dots(line).tolist(), (line[:, 2] - line[:, 2].min()) / max(float(np.ptp(line[:, 2])), 5.0)
        for a, b, f in zip(Q, Q[1:] + Q[:1] * closed, fast.tolist()):
            cv2.line(out, a, b, tuple(int(q0 + (q1 - q0) * f) for q0, q1 in zip((0, 130, 255), GREEN)), 4, cv2.LINE_AA)
    if car is not None:
        c, s = math.cos(car[2]), math.sin(car[2])
        Q = np.array([(x0 + k * car[0] + c * a - s * b, y0 - k * car[1] - s * a - c * b) for a, b in ((22, 0), (-10, 11), (-4, 0), (-10, -11))]).round().astype(np.int32)
        cv2.fillPoly(out, [Q], WHITE, cv2.LINE_AA)
        cv2.polylines(out, [Q], True, (0, 0, 0), 2, cv2.LINE_AA)


def draw(img, head, color, second, third="", marks=(), road=None):
    out = np.zeros((HIGH, WIDE, 3), np.uint8)
    pic = cv2.resize(img, (int(640 * ZOOM), int(360 * ZOOM)))
    dashes, edges = marks or ((), ())
    if edges:                                              # the edges of the road blue, the dashes yellow
        cv2.polylines(pic, [np.round(q * ZOOM).astype(np.int32) for q in edges], True, BLUE, 3, cv2.LINE_AA)
    for q in dashes:
        cv2.circle(pic, (int(q[0] * ZOOM), int(q[1] * ZOOM)), 8, (0, 255, 255), 2, cv2.LINE_AA)
    out[BAR:, :pic.shape[1]] = pic
    draw_road(out[BAR:, pic.shape[1]:], road)
    write(out, 42, 1.3, 3, (head, color))
    write(out, 74, 0.7, 2, *second)
    write(out, 99, 0.6, 1, (third, RED if third.startswith("ERROR") else YELLOW if third.startswith("WIFI") else WHITE), laptop())
    return out


class Page:
    """What the window shows: the plain page of draw(), or the racing-game look (look.py) when the second start file asks for it. When the look fails, the plain page goes on"""
    look, size = None, (WIDE // 2, HIGH // 2)

    def __init__(self):
        if os.environ.get("RACE_LOOK"):
            try:
                from look import Look
                self.look = Look()
                self.size = self.look.size
            except Exception as e:
                self.no(e)

    def no(self, e):
        self.look = None
        print("The new look does not work on this computer (%s: %s). The plain window goes on." % (type(e).__name__, e), flush=True)

    def __call__(self, img, *words, live=None):
        if self.look is not None:
            try:
                return self.look.draw(img, *words, live=live, laptop=laptop())
            except Exception as e:
                self.no(e)
        return draw(img, *words)


def on_screen():
    """The window opens where it was closed the last time. When a part of it would be outside the screen, it goes back to the top left corner"""
    x, y, w, h = cv2.getWindowImageRect(TITLE)
    left, top, wide, high = (ctypes.windll.user32.GetSystemMetrics(k) for k in (76, 77, 78, 79))      # all screens together
    if x < left or y < top or x + w > left + wide or y + h > top + high:
        cv2.moveWindow(TITLE, 0, 0)


def last_commands(notes):
    """What the driving part still sends until it has stopped."""
    out, t = [], time.perf_counter()
    while time.perf_counter() - t < 1.0:
        try:
            q = notes.get(timeout=0.05)
        except queue.Empty:
            continue
        if q[0] in ("picture", "log"):
            out += q[-1]
        if q[0] == "log":
            break
    return out


def main():
    door = only_one()
    first_in_line(False)
    ring = shared_memory.SharedMemory(create=True, size=RING * 360 * 640 * 3)
    shots = np.ndarray((RING, 360, 640, 3), np.uint8, ring.buf)
    orders, ears = mp.Pipe()
    notes = mp.Queue()
    ask, work = mp.Pipe()
    mp.Process(target=think, args=(work,), daemon=True).start()
    worker = mp.Process(target=drive, args=(ears, notes, ring.name, SOURCE, IS_FILE, CAR, ask), daemon=True)
    worker.start()
    seen, wifi = Seen(), Wifi()
    doctor = Doctor(seen)
    black, leave = np.zeros((360, 640, 3), np.uint8), threading.Event()
    keep = when_black_window_closes(lambda: (leave.set(), time.sleep(4.8)))  # noqa: F841
    rec, start, race, note, result, lap_t, laps, laps0, raced, problem, closing, done, gear, t_dashes, known, roads, learn, whole = None, None, None, "", "", [], 0.0, 0.0, 0.0, None, None, False, 0, -9.0, False, 0, False, None      # gear 0 = automatic; whole = laps in the first 60 seconds from the key on, with the warm-up lap
    clock = lambda now: RACE_S - (now - race) if race else WARM_S - (now - start)                                         # seconds left of the race, or of the warm-up
    page, source = Page(), "SIMULATION" if IS_FILE else "REAL CAR"
    cv2.imshow(TITLE, page(black, doctor.text[0], RED, ((doctor.text[1], WHITE),)))
    on_screen()
    while True:
        key = cv2.waitKey(1) & 0xFF
        now = time.perf_counter()
        shut = cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1                # its X was pressed
        if key in (ord("q"), ord("Q"), 27, ord("/")) or shut or leave.is_set() or told_to_close(door):
            break
        if not worker.is_alive():
            problem = problem or "the driving part has stopped"
            stop_car()
            if start is None:
                print("ERROR " + problem, flush=True)
                break
        if start is not None and closing is None and (key == ord(" ") or clock(now) < 0 or problem or done):
            orders.send(("stop",))
            closing = now
        if start is None:                                                             # the numbers: the same keys on a Hebrew keyboard
            test, learn = key in (ord("t"), ord("T"), 0xE0, 0xD0), key in (ord("w"), ord("W"), ord("'"))
            if (test or learn or key in (ord("g"), ord("G"), 13, 0xF2, 0xE2)) and seen.img is not None:
                rec = Recording("%s, %s, %s" % (TITLE, "turning test" if test else "warm-up lap only" if learn else "gear %d: %s" % (gear, GEARS[gear - 1]) if gear else "automatic gear", laptop()[0]), page.size)
                orders.send(("go", "test" if test else "learn" if learn else "race"))
                rec.t0, start, note, result, laps, laps0, raced, problem, closing, done, whole = now, now, "", "", 0.0, 0.0, 0.0, None, None, False, None
                race = now if known and not test and not learn else None                  # it knows the road: the time runs from the key on
                lap_t = [now] if race else []
            elif ord("1") <= key < ord("1") + len(GEARS):
                gear = key - ord("0")
                orders.send(("gear", gear))
            elif key in (ord("a"), ord("A"), 0xF9, 0xE9):
                gear = 0
                orders.send(("gear", 0))
            elif key in (ord("n"), ord("N"), 0xEE, 0xDE):                             # the lecturer puts down another board
                orders.send(("new",))
                note = "The old road is forgotten"
            elif key == ord(" "):                                                     # stop always works
                orders.send(("stop",))
        shown, speed = None, ("SPEED %d: %s" % (gear, GEARS[gear - 1]["name"]) if gear else "SPEED automatic: faster after every clean lap", YELLOW)
        for _ in range(40):
            try:
                q = notes.get_nowait()
            except queue.Empty:
                break
            if q[0] == "error":
                problem = q[1]
            elif q[0] == "ended":
                seen.ended = True
            elif q[0] == "log" and closing is not None:
                rec.commands += q[1]
                closing = -1.0
            elif q[0] == "picture":
                n, t, (steer, gas, word), errors, x, sent = q[1:]
                if rec is not None:
                    rec.commands += sent
                if time.perf_counter() - t > 2.0:              # this window slept (the mouse held it): the picture is overwritten by now
                    continue
                img = shots[n % RING].copy()
                seen.img, seen.t = img, t
                racing, marks, way, info, road, took = x or (False, ([], []), 0.0, {}, None, 0.0)
                if len(marks[0]) >= 3:
                    t_dashes = t
                if start is None:
                    ok = t - t_dashes < 0.3
                    known, roads = bool(info.get("known")), info.get("roads", 0)
                    hint = "It knows this road from its own drive. The car may stand anywhere. Another board: it notices that by itself (or press N)." if known else "The car may stand anywhere on the road. W: it learns the road and stops by itself, then G = 60 s from zero."
                    if SMALL:
                        hint = "CONES AND PEOPLE: it drives past a small thing and makes a full stop for a person. For most laps use the other start file."
                    elif TWO:
                        hint = "TWO CARS: it looks for a car in front, stays behind it and passes where there is room. For most laps use the other start file."
                    old = "" if IS_FILE else wifi.words()
                    ready = ("READY: press G   (it knows this road%s)" % (" and starts from here" if info.get("parked") else "") if known else "READY: press W for the warm-up lap   (or G for warm-up and race in one go)") if ok else "Put the car on the road, dashes in front of it", GREEN if ok else RED
                    shown = page(img, *((result, GREEN, (ready,)) if result else (*ready, (speed, (KEYS, WHITE)))),      # the result of the last race stays big on the screen until the next start
                                 "ERROR " + problem if problem else "    ".join(q for q in (old, note, "" if old else hint) if q), marks, road,
                                 live=dict(kind="wait", ok=ok, known=known, result=result, speed=speed[0], old=old, note=note, hint=hint, problem=problem, info=info, gear=gear, gears=len(GEARS), source=source))
                if start is None or not racing:
                    continue
                if info.get("roads", roads) != roads:          # it has learned a road in this drive
                    roads = info["roads"]
                    if raced < SAME or race is None:           # else it was lost in the middle of the race and has learned the same road once more: time and laps go on
                        race, lap_t = None, []
                if race is None and word == "RACE":            # the warm-up is over: now the 60 seconds count
                    race, laps0, lap_t = now, way, [now]
                laps = way - laps0
                both = race is not None and race - start > 1.0           # the warm-up lap and the race in one go: whoever counts from the key on sees these laps too
                if both and whole is None and now - start >= RACE_S:
                    whole = way
                raced = laps if word == "RACE" else raced         # what it drives while it looks for its place or learns another board is not raced
                if race and laps >= len(lap_t):
                    lap_t.append(now)
                last_lap = "   last lap %.1f s   best %.1f s" % (lap_t[-1] - lap_t[-2], min(b - a for a, b in zip(lap_t, lap_t[1:]))) if len(lap_t) > 1 else ""
                done = done or word in ("TEST DONE", "MAP READY")                     # one more picture with STOP can come before the drive is closed
                what, color = WORDS.get(word, (word, YELLOW))
                if info.get("car") and word in ("RACE", "LEARN", "NO LINE", "HOLD", "FIND"):          # another car: CAR AHEAD, PASS LEFT, PASS RIGHT
                    what, color = info["car"], YELLOW
                if not gear and info.get("gear"):
                    speed = "SPEED %d of %d, automatic%s" % (info["gear"], len(GEARS), "   CONES AND PEOPLE" if SMALL else "   TWO CARS" if TWO else ""), YELLOW
                shown = page(img, "TURNING TEST   " + word[5:] if word.startswith("TEST") else "RACE %4.1f s left   %.1f laps   %s" % (max(clock(now), 0.0), laps, what) if race else
                             "WARM-UP %2.0f s   %s" % (now - start, what), color,
                             (speed, ("its path: %.1f s a lap" % info["plan_s"] if info.get("plan_s") else "", GREEN),
                              ("%2.0f cm/s now%s   steering %d   throttle %d %%   SPACE = stop   Q = quit" % (info.get("v") or 0.0, last_lap, steer, round((gas - 128) / 1.27)), WHITE)),
                             "ERROR " + problem if problem else "From the key on, with the warm-up lap: %.1f laps in %.0f s" % ((way, now - start) if whole is None else (whole, RACE_S)) if both else "", marks, road,
                             live=dict(kind="drive", word=word, steer=steer, gas=gas, laps=laps, race=race, start=start, now=now, lap_t=lap_t, info=info, gear=gear, gears=len(GEARS), problem=problem, source=source))
                if t >= start:
                    info.setdefault("laps", laps)
                    rec.add(img, shown, ["%.4f" % (t - start), n, round((steer - 64) / 1.28), round((gas - 128) / 1.27), word, steer, gas, len(marks[0]), errors,
                                         *([""] * 3 if road[2] is None else ["%.2f" % road[2][0], "%.2f" % road[2][1], "%.3f" % road[2][2]]),
                                         *[neat(info.get(k)) for k in INFO], "%.1f" % took, " ".join("%s=%s" % (k, neat(v)) for k, v in info.items() if k not in INFO and k not in LAST), *["%.4f" % (info.get(k) or 0.0) for k in LAST]])
        if closing is not None and (closing < 0 or now - closing > 1.5 or not worker.is_alive()):
            if closing > 0:                                    # the driving part did not answer
                stop_car()
            best = ", best lap %.1f s" % min(b - a for a, b in zip(lap_t, lap_t[1:])) if len(lap_t) > 1 else ""
            what = "Turning test" if test else "Warm-up lap: it knows the road after %.0f s. Now press G" % (now - start) if learn and done else "RACE: %.1f laps in %.0f s%s" % (laps, min(now - race, RACE_S), best) if race else "Stopped in the warm-up after %.0f s" % (now - start)
            result = "RESULT: %.1f LAPS in %.0f s%s" % (laps, min(now - race, RACE_S), best.replace(",", "  ")) if race and not test else ""
            if whole is not None:
                result += "  (first %.0f s from the key: %.1f laps)" % (RACE_S, whole)
                what += ". The first %.0f s from the key on, with the warm-up lap: %.1f laps" % (RACE_S, whole)
            note = "%s. Saved: Drives\\%s" % (what, rec.close(rec.t0))
            print(note + ("   ERROR " + problem if problem else ""), flush=True)
            rec = start = race = closing = None
        if shown is not None:
            cv2.imshow(TITLE, shown)
        elif now - seen.t > 1.0:
            cv2.imshow(TITLE, page(black if seen.img is None else seen.img, doctor.text[0], RED, ((doctor.text[1], WHITE),),
                                   "Q = quit" if start is None else "The throttle is off until the picture is back.   SPACE = stop   Q = quit"))
            time.sleep(0.03)
        else:
            time.sleep(0.004)
        if seen.ended and start is None:
            break
    doctor.on = False
    try:
        if rec is not None:                                    # Q or X in the middle of a drive
            orders.send(("stop",))
            rec.commands += last_commands(notes)
        orders.send(("quit",))
    except OSError:
        pass
    worker.join(2.0)
    if worker.is_alive():
        worker.terminate()
        stop_car()
    if rec is not None:
        print("Saved: Drives\\" + rec.close(rec.t0), flush=True)
    cv2.destroyAllWindows()
    door.close()
    ring.close()
    try:
        ring.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    mp.freeze_support()
    try:
        main()
    except Exception:                                          # a mistake in the window: Python ends the driving part at once, and the car would go on with its last command
        for p in mp.active_children():
            p.terminate()
        stop_car()
        raise
