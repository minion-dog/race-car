"""Race Car 1: drives the planned fastest line of a board it knows, for 60 seconds.
1-5 = gear (before the start), G = go, SPACE = stop, Q = quit. T = turning test: four circles, needs 1 x 1 m of free space.
Packet and addresses: course starter, github.com/naomital/my-car-control."""
import csv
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
from multiprocessing import shared_memory
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import place  # noqa: E402
from gears import BOARD_NAMES, GEARS, START  # noqa: E402
from race_driver import BOARDS, CIRCLES, RaceDriver  # noqa: E402

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "rtsp://172.16.11.1/live/ch00_1"     # arguments: only for testing
CAR = (sys.argv[2] if len(sys.argv) > 2 else "172.16.11.1", int(sys.argv[3]) if len(sys.argv) > 3 else 23458)
IS_FILE = len(sys.argv) > 1
BASE = bytes.fromhex("ca47d500000000006680808000008099")
RACE_S, TITLE, RING = 60.0, "Race Car 1", 64          # RING = how many pictures the window may be behind
HERE = Path(__file__).resolve().parent
GREEN, RED, WHITE, YELLOW = (80, 230, 80), (60, 60, 255), (255, 255, 255), (0, 230, 255)


def only_one():
    """Two open windows fight: the idle one keeps sending STOP. A new window therefore closes the old one (Line Car 2 and 3 use the same door)."""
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
        import ctypes

        class Power(ctypes.Structure):
            _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        me, full = ctypes.c_void_p(k.GetCurrentProcess()), Power(1, 1, 0)
        k.SetProcessInformation(me, 4, ctypes.byref(full), ctypes.sizeof(full))
        k.SetPriorityClass(me, 0x80 if most else 0x8000)
    except Exception:
        pass


def make_brain(board, gear):
    q = GEARS[board][gear]
    return RaceDriver(board, line=str(BOARDS / q["line"]), start_cm=START.get(board), **q["cfg"])


def drive(orders, out, ring_name, source, is_file, car):
    """The driving process: camera -> eyes -> place -> steering -> car, in one straight loop. The window lives in another process and can never hold it up.
    A command goes out right after every picture and every 25 ms in between."""
    first_in_line()
    cv2.setNumThreads(2)
    ring = shared_memory.SharedMemory(name=ring_name)
    shots = np.ndarray((RING, 360, 640, 3), np.uint8, ring.buf)
    camera, sock = Camera(source, is_file), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    brain, which, last, t_send, log, errors, cmd, error = None, None, 0, 0.0, [], 0, (0x80, 0x80, "STOP"), None

    def send(steer, gas):
        nonlocal errors
        p = bytearray(BASE)
        p[9], p[10] = steer, gas
        p[14] = p[9] ^ p[10] ^ p[11]
        try:
            sock.sendto(bytes(p), car)
        except OSError:
            errors += 1

    def steer_now():
        nonlocal cmd, t_send
        t = time.perf_counter()
        cmd = brain.act(t) if brain is not None and brain.racing else (0x80, 0x80, "STOP")
        if t - camera.t > 0.5:
            cmd = (cmd[0], 0x80, cmd[2])
        send(cmd[0], cmd[1])
        t_send = t
        if brain is not None and brain.racing:
            log.append((t, cmd[0], cmd[1]))

    try:
        while True:
            while orders.poll():
                o = orders.recv()
                if o[0] == "quit":
                    return
                if o[0] == "choose":
                    if which is None or which[0] != o[1]:
                        brain = make_brain(o[1], o[2])
                    else:
                        q = GEARS[o[1]][o[2]]
                        brain.set_line(str(BOARDS / q["line"]), **q["cfg"])
                    which = o[1:3]
                elif o[0] == "go":
                    gc.collect()
                    gc.disable()
                    log.clear()
                    error = None
                    brain.start(o[1])
                elif o[0] == "stop":
                    brain.stop()
                    steer_now()
                    gc.enable()
                    out.put(("log", list(log)))
            try:
                if camera.n != last:
                    last, img, t = camera.n, camera.img, camera.t
                    note = None
                    if brain is not None:
                        (brain.see if brain.racing else brain.wait)(img, t)
                        took = time.perf_counter() - t
                        steer_now()
                        p, a = brain.spot, brain.place.main
                        note = (brain.racing, brain.on_line, None if p is None else (p.x, p.y, p.th, p.v, p.s, p.side, p.angle, p.sure, p.lost), brain.laps, brain.racer.info.get("e", 0.0),
                                brain.racer.info.get("goal", 0.0), [q[:2] for q in brain.marks], 0.0 if a is None else a.quality, 0.0 if a is None else a.kappa,
                                brain.ready or (brain.start_cm is None and len(brain.follow.line) > 0), brain.racer.power, took * 1e3)
                    shots[last % RING] = img
                    out.put(("picture", last, t, cmd, errors, note))
                    continue
                if time.perf_counter() - t_send > 0.025:
                    steer_now()
            except Exception as e:                         # a mistake in the program must stop the car, not let it run on
                if brain is not None:
                    brain.stop()
                send(0x80, 0x80)
                if error is None:
                    error = "%s: %s" % (type(e).__name__, e)
                    out.put(("error", error))
            if camera.ended:
                out.put(("ended",))
                time.sleep(0.05)
            camera.fresh.wait(0.004)
            camera.fresh.clear()
    except (EOFError, OSError):                            # the window is gone
        pass
    finally:
        camera.on = False
        for _ in range(5):
            send(0x80, 0x80)
            time.sleep(0.03)
        out.cancel_join_thread()


class Recording:
    """original.mp4, overlay.mp4, drive.csv (one line a picture) and commands.csv (every command sent), zipped at the end."""

    def __init__(self, text):
        self.dir = HERE / "Drives" / time.strftime("Drive_%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        code = cv2.VideoWriter_fourcc(*"mp4v")
        self.original = cv2.VideoWriter(str(self.dir / "original.mp4"), code, 25, (640, 360))
        self.overlay = cv2.VideoWriter(str(self.dir / "overlay.mp4"), code, 25, (640, 360))
        self.file = open(self.dir / "drive.csv", "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["time", "frame", "wheel", "speed", "state", "steer_byte", "gas_byte", "dashes", "bend", "send_errors", "cm_s",
                           "x", "y", "heading", "along", "beside", "angle", "sure", "lost", "quality", "from_line", "goal", "laps", "power", "look_ms"])
        (self.dir / "about.txt").write_text(text, encoding="utf-8")
        self.commands = []

    def add(self, img, shown, row):
        self.original.write(img)
        self.overlay.write(shown)
        self.csv.writerow(row)

    def close(self, t0):
        self.original.release()
        self.overlay.release()
        self.file.close()
        with open(self.dir / "commands.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "steer_byte", "gas_byte"])
            w.writerows(["%.4f" % (t - t0), a, b] for t, a, b in self.commands)
        shutil.make_archive(str(self.dir), "zip", self.dir)
        return self.dir.name + ".zip"


class Chart:
    """The small map in the corner: the lane, the planned line, the car."""

    def __init__(self, board, line):
        m, z = place.Map(str(BOARDS / (board + "_map.npz"))), np.load(BOARDS / line)
        self.k = min(150.0 / m.size[0], 215.0 / m.size[1])
        self.h, self.w = int(m.size[1] * self.k) + 9, int(m.size[0] * self.k) + 9
        self.img = np.full((self.h, self.w, 3), 35, np.uint8)
        for P, c, w in ((m.left, WHITE, 1), (m.right, WHITE, 1), (np.stack([z["x"], z["y"]], 1), YELLOW, 1)):
            cv2.polylines(self.img, [np.array([self.at(*q) for q in P[::2]], np.int32)], True, c, w, cv2.LINE_AA)
        self.arrow = None
        if board in START:
            i = int(START[board] / m.step) % m.n
            x, y, a = m.mid[i, 0], m.mid[i, 1], m.head[i]
            self.arrow = (self.at(x - 9 * math.cos(a), y - 9 * math.sin(a)), self.at(x + 9 * math.cos(a), y + 9 * math.sin(a)))

    def at(self, x, y):
        return int(4 + x * self.k), int(self.h - 5 - y * self.k)

    def put(self, out, p, on, arrow=False):
        a = self.img.copy()
        if arrow and self.arrow:
            cv2.arrowedLine(a, *self.arrow, GREEN if on else RED, 4, cv2.LINE_AA, tipLength=0.45)
        if p is not None:
            c = GREEN if on else RED
            cv2.circle(a, self.at(p[0], p[1]), 4, c, -1, cv2.LINE_AA)
            cv2.line(a, self.at(p[0], p[1]), self.at(p[0] + 9 * math.cos(p[2]), p[1] + 9 * math.sin(p[2])), c, 2, cv2.LINE_AA)
        out[64:64 + self.h, 636 - self.w:636] = a


def draw(img, big, color, small, marks=(), chart=None, p=None, on=False, arrow=False):
    out = img.copy()
    for q in marks:
        cv2.circle(out, (int(q[0]), int(q[1])), 5, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (640, 58), (0, 0, 0), -1)
    cv2.putText(out, big, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(out, small, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    if chart is not None:
        chart.put(out, p, on, arrow)
    return out


def main():
    door = only_one()
    first_in_line(False)
    ring = shared_memory.SharedMemory(create=True, size=RING * 360 * 640 * 3)
    shots = np.ndarray((RING, 360, 640, 3), np.uint8, ring.buf)
    orders, ears = mp.Pipe()
    notes = mp.Queue()
    worker = mp.Process(target=drive, args=(ears, notes, ring.name, SOURCE, IS_FILE, CAR), daemon=True)
    worker.start()
    seen = Seen()
    doctor = Doctor(seen)
    black = np.zeros((360, 640, 3), np.uint8)
    boards = [b for b in GEARS if GEARS[b]]
    board, gear, chart = boards[0], 1, None

    def choose(b, g):
        nonlocal board, gear, chart
        board, gear = b, g
        orders.send(("choose", b, g))
        chart = Chart(b, GEARS[b][g]["line"])

    choose(board, gear)
    rec, start, note, lap_t, laps, problem, closing, test, done = None, None, "", [], 0.0, None, None, False, False
    while True:
        key = cv2.waitKey(1) & 0xFF
        now = time.perf_counter()
        if key in (ord("q"), ord("Q"), 27, ord("/")) or told_to_close(door):
            break
        if not worker.is_alive():
            problem = problem or "the driving part has stopped"
            stop_car()
            if start is None:
                print("ERROR " + problem, flush=True)
                break
        if start is not None and closing is None and (key == ord(" ") or now - start > RACE_S or problem or done):
            orders.send(("stop",))
            closing = now
        if start is None:
            test = key in (ord("t"), ord("T"), 0xE0, 0xD0)                            # the last two: the same key on a Hebrew keyboard
            if (test or key in (ord("g"), ord("G"), 13, 0xF2, 0xE2)) and seen.img is not None:
                rec = Recording("turning test: %s" % CIRCLES if test else "%s, gear %d: %s" % (board, gear, GEARS[board][gear]))
                orders.send(("go", test))
                rec.t0, start, note, lap_t, laps, problem, closing, done = now, now, "", [now], 0.0, None, None, False
            elif ord("1") <= key <= ord("9") and key - ord("0") in GEARS[board]:
                choose(board, key - ord("0"))
            elif key in (ord("b"), ord("B"), 0xF0) and len(boards) > 1:
                choose(boards[(boards.index(board) + 1) % len(boards)], 1)
        shown = None
        for _ in range(40):
            try:
                q = notes.get_nowait()
            except queue.Empty:
                break
            if q[0] == "error":
                problem = q[1]
            elif q[0] == "ended":
                seen.ended = True
            elif q[0] == "log" and rec is not None:
                rec.commands = q[1]
                closing = -1.0
            elif q[0] == "picture":
                n, t, (steer, gas, word), errors, x = q[1:]
                img = shots[n % RING].copy()
                seen.img, seen.t = img, t
                if x is None:
                    continue
                racing, on, p, way, e, goal, marks, quality, kappa, ready, power, took = x
                if start is None or not racing:
                    if start is None:
                        g = GEARS[board][gear]
                        keys = "1-%d = gear%s   T = turning test   SPACE = stop   Q = quit" % (len(GEARS[board]), "   B = board" if len(boards) > 1 else "")
                        shown = draw(img, "%s   GEAR %d: %s" % ("READY: press G" if ready else BOARD_NAMES[board], gear, g["name"]), GREEN if ready else RED,
                                     (note + "   " if note else "") + (keys if ready else "" if note else "Put the car on the red arrow of the map.   T = turning test (1 x 1 m free)"), marks, chart, None, ready, True)
                    continue
                laps = way
                if laps >= len(lap_t):
                    lap_t.append(now)
                last_lap = "   last lap %.1f s" % (lap_t[-1] - lap_t[-2]) if len(lap_t) > 1 else ""
                v = p[3] if p is not None else 0.0
                done = word == "TEST DONE"
                shown = draw(img, "TURNING TEST   SPACE = stop" if word.startswith("TEST") else "%4.1f s   %.1f laps%s" % (max(RACE_S - (now - start), 0.0), laps, last_lap), GREEN if on else RED,
                             "%s   %2.0f cm/s   steering %d   throttle %d %%   SPACE = stop" % (
                                 {"RACE": "RACE LINE", "BLIND": "RACE LINE, eyes lost it"}.get(word, word if word.startswith("TEST") else "looking for my place, following the dashes"), v, steer, round((gas - 128) / 1.27)),
                             marks, chart, p, on)
                if t >= start:
                    row = ["%.3f" % (t - start), n, round((steer - 64) / 1.28), round((gas - 128) / 1.27), word, steer, gas, len(marks), "%.4f" % kappa, errors, "%.1f" % v]
                    row += [""] * 14 if p is None else ["%.2f" % p[0], "%.2f" % p[1], "%.3f" % p[2], "%.1f" % p[4], "%.2f" % p[5], "%.3f" % p[6], "%.2f" % p[7], int(p[8]),
                                                       "%.2f" % quality, "%.2f" % e, "%.1f" % goal, "%.3f" % laps, "%.2f" % power, "%.1f" % took]
                    rec.add(img, shown, row)
        if closing is not None and (closing < 0 or now - closing > 1.5 or not worker.is_alive()):
            note = "%.1f laps. Saved: Drives\\%s" % (laps, rec.close(rec.t0))
            print(note + ("   ERROR " + problem if problem else ""), flush=True)
            rec = start = closing = None
        if shown is not None:
            cv2.imshow(TITLE, cv2.resize(shown, (1280, 720)))
        elif now - seen.t > 1.0:
            cv2.imshow(TITLE, cv2.resize(draw(black if seen.img is None else seen.img, doctor.text[0], RED, doctor.text[1]), (1280, 720)))
            time.sleep(0.03)
        else:
            time.sleep(0.004)
        if seen.ended and start is None:
            break
    doctor.on = False
    try:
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
    main()