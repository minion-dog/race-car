"""Line Car 3 = Line Car 2 + backs up in a left bend that is too tight for the car. It follows the dashed line for 60 seconds. G = go, SPACE = stop, Q = quit.
Packet and addresses: course starter, github.com/naomital/my-car-control."""
import csv
import os
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from driver import Driver  # noqa: E402

SOURCE = sys.argv[1] if len(sys.argv) > 1 else "rtsp://172.16.11.1/live/ch00_1"     # arguments: only for testing
CAR = (sys.argv[2] if len(sys.argv) > 2 else "172.16.11.1", 23458)
IS_FILE = len(sys.argv) > 1
BASE = bytes.fromhex("ca47d500000000006680808000008099")
RACE_S, OLD_S = 60.0, 0.4
HERE = Path(__file__).resolve().parent
GREEN, RED, WHITE = (80, 230, 80), (60, 60, 255), (255, 255, 255)


def only_one():
    """Two open windows fight: the idle one sends STOP 20 times a second. A new window therefore closes the old one."""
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
    print("Another Line Car window is open and does not close. Close it by hand.", flush=True)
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


class Camera(threading.Thread):
    """Always keeps only the newest picture."""

    def __init__(self):
        super().__init__(daemon=True)
        self.img, self.t, self.n, self.on, self.ended = None, 0.0, 0, True, False
        self.start()

    def run(self):
        while self.on:
            if IS_FILE:
                cap = cv2.VideoCapture(SOURCE)
            else:                                          # one decoder thread = the shortest delay
                cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
            good = time.perf_counter()
            while self.on and cap.isOpened():
                ok, img = cap.read()
                if not ok:
                    if IS_FILE or time.perf_counter() - good > 2.5:
                        break
                    time.sleep(0.01)                       # one bad picture is not a lost connection
                    continue
                good = time.perf_counter()
                if img.shape[:2] != (360, 640):
                    img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
                self.img, self.t = img, time.perf_counter()
                self.n += 1
                if IS_FILE:
                    time.sleep(1 / 26)
            cap.release()
            self.ended = IS_FILE
            if IS_FILE:
                return
            time.sleep(0.5)


class Car(threading.Thread):
    """Sends the last command 20 times a second. An old picture or a sleeping program means: throttle off."""

    def __init__(self, camera):
        super().__init__(daemon=True)
        self.camera, self.sock = camera, socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.steer = self.gas = 0x80
        self.t, self.on, self.errors = 0.0, True, 0
        self.start()

    def set(self, steer, gas):
        self.steer, self.gas, self.t = steer, gas, time.perf_counter()

    def send(self):
        now = time.perf_counter()
        gas = self.gas if now - self.t < OLD_S and now - self.camera.t < OLD_S else 0x80
        p = bytearray(BASE)
        p[9], p[10] = self.steer, gas
        p[14] = p[9] ^ p[10] ^ p[11]
        try:
            self.sock.sendto(bytes(p), CAR)
        except OSError:
            self.errors += 1

    def run(self):
        while self.on:
            self.send()
            time.sleep(0.05)


class Recording:
    """original.mp4, overlay.mp4 and drive.csv, zipped at the end."""

    def __init__(self):
        self.dir = HERE / "Drives" / time.strftime("Drive_%Y%m%d_%H%M%S")
        self.dir.mkdir(parents=True)
        code = cv2.VideoWriter_fourcc(*"mp4v")
        self.original = cv2.VideoWriter(str(self.dir / "original.mp4"), code, 25, (640, 360))
        self.overlay = cv2.VideoWriter(str(self.dir / "overlay.mp4"), code, 25, (640, 360))
        self.file = open(self.dir / "drive.csv", "w", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(["time", "frame", "wheel", "speed", "state", "steer_byte", "gas_byte", "dashes", "bend", "send_errors", "cm_s"])

    def add(self, img, shown, row):
        self.original.write(img)
        self.overlay.write(shown)
        self.csv.writerow(row)

    def close(self):
        self.original.release()
        self.overlay.release()
        self.file.close()
        shutil.make_archive(str(self.dir), "zip", self.dir)
        return self.dir.name + ".zip"


def draw(img, line, big, color, small):
    out = img.copy()
    pts = [(int(u), int(v)) for _, _, u, v in line]
    for a, b in zip(pts, pts[1:]):
        cv2.line(out, a, b, GREEN, 3, cv2.LINE_AA)
    for a in pts:
        cv2.circle(out, a, 6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (640, 58), (0, 0, 0), -1)
    cv2.putText(out, big, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    cv2.putText(out, small, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return out


def main():
    door = only_one()
    camera = Camera()
    car, doctor = Car(camera), Doctor(camera)
    black = np.zeros((360, 640, 3), np.uint8)
    brain, rec = Driver(), None
    start, last_n, note, shown = None, 0, "", None
    while not camera.ended:
        key = cv2.waitKey(1) & 0xFF
        now = time.perf_counter()
        if key in (ord("q"), ord("Q"), 27, ord("/")) or told_to_close(door):
            break
        stop = key == ord(" ") or (start is not None and now - start > RACE_S)
        if stop and start is not None:
            car.set(0x80, 0x80)
            start = None
            note = "Saved: Drives\\" + rec.close()
            print(note, flush=True)
            rec = None
        if key in (ord("g"), ord("G"), 13, 0xF2, 0xE2) and start is None and camera.img is not None:
            brain.start()
            rec, start, note = Recording(), now, ""
        if camera.n == last_n:
            if now - camera.t > 1.0:
                car.set(0x80, 0x80)
                cv2.imshow("Line Car 3", cv2.resize(draw(black if camera.img is None else camera.img, [], doctor.text[0], RED, doctor.text[1]),
                                                  (1280, 720)))
                time.sleep(0.03)
            continue
        last_n, img, t = camera.n, camera.img, camera.t
        steer, gas, word = brain.step(img, t)
        if start is None:
            car.set(0x80, 0x80)
            brain.stop()
            seen = bool(brain.line)
            shown = draw(img, brain.line, "I SEE THE LINE, clockwise: press G" if seen else "NO LINE - put the car on the dashes",
                         GREEN if seen else RED, note or "G = go     SPACE = stop     Q = quit")
        else:
            car.set(steer, gas)
            side = "STRAIGHT" if abs(brain.bend) < 0.008 else "LEFT" if brain.bend > 0 else "RIGHT"
            shown = draw(img, brain.line, "%4.1f s   %s   %s" % (RACE_S - (now - start), word, side), GREEN if word == "LINE" else RED,
                         "steering %d   throttle %d %%   SPACE = stop" % (steer, round((gas - 128) / 1.27)))
            rec.add(img, shown, ["%.3f" % (now - start), last_n, round((steer - 64) / 1.28), round((gas - 128) / 1.27), word,
                                 steer, gas, len(brain.line), "%.4f" % brain.bend, car.errors, "%.1f" % brain.speed])
        cv2.imshow("Line Car 3", cv2.resize(shown, (1280, 720)))
    car.set(0x80, 0x80)
    car.on = camera.on = doctor.on = False
    for _ in range(5):
        car.send()
        time.sleep(0.03)
    if rec is not None:
        print("Saved: Drives\\" + rec.close(), flush=True)
    cv2.destroyAllWindows()
    door.close()


main()
