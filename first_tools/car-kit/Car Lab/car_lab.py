"""Car Lab: measures the real FPV car so the simulator matches it.

Each test records the car's video (with the time every frame arrived) and every command sent,
into a results folder. At the end everything is zipped on the Desktop to send back.
The car always gets STOP when a test ends, on any error, and on Ctrl+C.
"""
from __future__ import annotations

import csv
import datetime as dt
import os
import socket
import sys
import threading
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

CAR_IP, PORT = "172.16.11.1", 23458
RTSP = "rtsp://172.16.11.1/live/ch00_1"
BASE = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STOP, CENTER = 0x80, 0x80
HZ = 20.0
OUT = Path.home() / "Desktop" / ("CarLab_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S"))


def packet(steer: int, thr: int) -> bytes:
    p = BASE[:]
    p[9], p[10] = steer & 0xFF, thr & 0xFF
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


class Car:
    """Sends the current command 20 times a second; logs every change with its time."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.cmd = (CENTER, STOP)
        self.log = []
        self.run = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            try:
                self.sock.sendto(packet(*self.cmd), (CAR_IP, PORT))
            except OSError:
                pass
            time.sleep(1 / HZ)

    def set(self, steer: int, thr: int):
        self.cmd = (steer, thr)
        try:
            self.sock.sendto(packet(steer, thr), (CAR_IP, PORT))   # send at once, don't wait for the loop
        except OSError:
            pass
        self.log.append((time.perf_counter(), steer, thr))

    def stop(self):
        for _ in range(5):
            self.set(CENTER, STOP)
            time.sleep(0.02)

    def close(self):
        self.stop()
        self.run = False


class Video:
    """Reads the stream in a thread; keeps every frame (small copy) with its arrival time."""

    def __init__(self):
        self.cap = cv2.VideoCapture(RTSP, cv2.CAP_FFMPEG)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.frames, self.times = [], []
        self.recording = False
        self.last = None
        self.last_t = 0.0
        self.run = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            t = time.perf_counter()
            if not ok:
                time.sleep(0.01)
                continue
            self.last, self.last_t = f, t
            if self.recording:
                self.frames.append(cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA))
                self.times.append(t)

    def wait_ready(self, timeout=15):
        t0 = time.time()
        while self.last is None and time.time() - t0 < timeout:
            time.sleep(0.1)
        return self.last is not None

    def start(self):
        self.frames, self.times = [], []
        self.recording = True

    def end(self):
        self.recording = False
        return self.frames, self.times

    def close(self):
        self.run = False
        time.sleep(0.2)
        self.cap.release()


def save(name, frames, times, cmds, extra=None):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    if frames:
        w = cv2.VideoWriter(str(d / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
        for f in frames:
            w.write(f)
        w.release()
    with open(d / "frames.csv", "w", newline="") as fh:
        c = csv.writer(fh)
        c.writerow(["frame", "t"])
        c.writerows([(i, f"{t:.4f}") for i, t in enumerate(times)])
    with open(d / "cmds.csv", "w", newline="") as fh:
        c = csv.writer(fh)
        c.writerow(["t", "steer", "throttle"])
        c.writerows([(f"{t:.4f}", s, th) for t, s, th in cmds])
    if extra:
        with open(d / "notes.txt", "w") as fh:
            fh.write(extra)
    print(f"   saved: {len(frames)} frames, {len(cmds)} commands")


def ask(msg):
    return input("\n>> " + msg + "\n   (Enter = go, s = skip, q = quit): ").strip().lower()


def run_script(car, vid, name, steps, note=""):
    """steps: list of (seconds, steer, throttle). Records from 0.5 s before to 1.5 s after."""
    c0 = len(car.log)
    vid.start()
    time.sleep(0.5)
    try:
        for sec, s, th in steps:
            car.set(s, th)
            time.sleep(sec)
    finally:
        car.stop()
    time.sleep(1.5)
    frames, times = vid.end()
    save(name, frames, times, car.log[c0:], note)


# ---------------- tests ----------------

def test_stream(car, vid):
    print("\n[1] VIDEO CHECK: 5 seconds of video, frame rate, and one photo.")
    vid.start()
    time.sleep(5)
    frames, times = vid.end()
    if len(times) > 2:
        dts = np.diff(times)
        print(f"   {len(times)} frames, {1/np.median(dts):.1f} fps, biggest gap {dts.max()*1000:.0f} ms")
        h, w = vid.last.shape[:2]
        print(f"   full size {w}x{h}")
        (OUT / "1_stream").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / "1_stream" / "photo_full.jpg"), vid.last)
    save("1_stream", frames, times, [])


def test_video_delay(car, vid):
    print("\n[2] VIDEO DELAY (car does NOT move).")
    print("   Put the car facing the laptop screen, camera about 10-20 cm away.")
    print("   A window will flash black/white 20 times; the camera must see it.")
    if ask("Ready?") != "":
        return
    win = "FLASH"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    black = np.zeros((400, 400, 3), np.uint8)
    white = np.full((400, 400, 3), 255, np.uint8)
    cv2.imshow(win, black)
    cv2.waitKey(800)
    vid.start()
    flips = []
    state = 0
    for _ in range(20):
        state ^= 1
        cv2.imshow(win, white if state else black)
        cv2.waitKey(1)
        flips.append((time.perf_counter(), state))
        t_end = time.perf_counter() + 1.2
        while time.perf_counter() < t_end:
            cv2.waitKey(10)
    time.sleep(1.5)
    frames, times = vid.end()
    cv2.destroyWindow(win)
    br = np.array([f[90:270, 160:480].mean() for f in frames])
    lo, hi = np.percentile(br, 10), np.percentile(br, 90)
    delays = []
    if hi - lo > 15:
        mid = (lo + hi) / 2
        for tf, st in flips:
            for t, b in zip(times, br):
                if t > tf and ((b > mid) if st else (b < mid)):
                    delays.append(t - tf)
                    break
    note = "flips (t,state):\n" + "\n".join(f"{t:.4f},{s}" for t, s in flips)
    if delays:
        d = np.array(delays) * 1000
        msg = f"video delay: median {np.median(d):.0f} ms, min {d.min():.0f}, max {d.max():.0f} (n={len(d)})"
        print("   " + msg)
        print("   (includes the laptop screen's own delay, about 20-40 ms)")
        note = msg + "\n" + note
    else:
        print("   Could not see the flashes clearly. Move the camera closer to the screen and run [2] again.")
    save("2_video_delay", frames, times, [], note)


def test_throttle(car, vid):
    print("\n[3] SPEED PER THROTTLE. Floor needs about 1.5 m clear in front of the car.")
    print("   For each step: put the car at the start, pointing straight, then press Enter.")
    print("   It drives straight for 0.8 s, then lets go (coasting) and stops.")
    for b in [0x88, 0x8C, 0x90, 0x96, 0xA0, 0xB0, 0xC8, 0xFF]:
        a = ask(f"Throttle 0x{b:02X} ({(b-0x80)/0x7F*100:.0f}%)")
        if a == "q":
            return
        if a == "s":
            continue
        run_script(car, vid, f"3_throttle_{b:02X}", [(0.8, CENTER, b), (1.5, CENTER, STOP)])


def test_steering(car, vid):
    print("\n[4] TURNING CIRCLES. About 60x60 cm clear floor.")
    print("   Slow throttle, wheel held at one position for 3 s (the car drives a circle).")
    for s, label in [(0x40, "full 0x40"), (0xC0, "full 0xC0"), (0x60, "half 0x60"), (0xA0, "half 0xA0")]:
        a = ask(f"Steering {label}")
        if a == "q":
            return
        if a == "s":
            continue
        run_script(car, vid, f"4_steer_{s:02X}", [(3.0, s, 0x90), (0.5, CENTER, STOP)])


def test_gyro(car, vid):
    print("\n[5] GYRO / SELF-STABILIZING. About 1.5 m clear in front.")
    print("   Drives straight, steers hard for 0.3 s, then wheel back to centre.")
    print("   Watch: does the car keep the new direction, or turn back by itself?")
    for s in (0x40, 0xC0):
        a = ask(f"Gyro test, kick 0x{s:02X}")
        if a == "q":
            return
        if a == "s":
            continue
        run_script(car, vid, f"5_gyro_{s:02X}", [(0.6, CENTER, 0x90), (0.3, s, 0x90), (1.2, CENTER, 0x90), (0.3, CENTER, STOP)])
        seen = input("   What did it do? (k = kept the new direction, b = turned back, other text = describe): ")
        with open(OUT / f"5_gyro_{s:02X}" / "what_you_saw.txt", "w") as fh:
            fh.write(seen)


def test_brake(car, vid):
    print("\n[6] BRAKING. About 1.5 m clear. Does a short reverse stop the car faster than letting go?")
    for name, steps in [("coast", [(0.8, CENTER, 0xA0), (1.5, CENTER, STOP)]),
                        ("reverse", [(0.8, CENTER, 0xA0), (0.25, CENTER, 0x60), (1.25, CENTER, STOP)])]:
        a = ask(f"Brake test: {name}")
        if a == "q":
            return
        if a == "s":
            continue
        run_script(car, vid, f"6_brake_{name}", steps)


def test_lens(car, vid):
    print("\n[7] LENS CALIBRATION (car does NOT move). The laptop screen shows a checkerboard.")
    print("   Hold the car so its camera sees the WHOLE board, 15-40 cm from the screen.")
    print("   Press SPACE (with the board window active) for each photo; change the angle and")
    print("   distance every time (straight, tilted, near, far, board in the corners of the view).")
    print("   About 15 good photos are enough. Press D when done.")
    cols, rows, sq = 10, 7, 60                      # 9 x 6 inner corners
    board = np.full((rows * sq + 2 * sq, cols * sq + 2 * sq), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                board[sq + r * sq: sq + (r + 1) * sq, sq + c * sq: sq + (c + 1) * sq] = 0
    win = "BOARD"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    d = OUT / "7_lens"; d.mkdir(parents=True, exist_ok=True)
    good, msg = 0, "SPACE = photo, D = done"
    while True:
        shown = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        cv2.putText(shown, f"{good} good   {msg}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow(win, shown)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("d"), ord("D"), 27):
            break
        if k != 32 or vid.last is None:
            continue
        f = vid.last.copy()
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        ok, _ = cv2.findChessboardCorners(g, (9, 6), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        cv2.imwrite(str(d / f"view_{'ok' if ok else 'bad'}_{int(time.time()*1000)}.jpg"), f)
        good += bool(ok)
        msg = "good photo" if ok else "board NOT found - whole board in view, less glare"
        print("   " + msg)
    cv2.destroyWindow(win)
    with open(d / "notes.txt", "w") as fh:
        fh.write(f"good views: {good}, board 9x6 inner corners, square {sq}px on screen\n")


TESTS = [("1", "Video check", test_stream), ("2", "Video delay (car still)", test_video_delay),
         ("3", "Speed per throttle", test_throttle), ("4", "Turning circles", test_steering),
         ("5", "Gyro / self-stabilizing", test_gyro), ("6", "Braking", test_brake), ("7", "Lens calibration (car still)", test_lens)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print(" CAR LAB  -  results go to:", OUT)
    print("=" * 60)
    car = Car()
    print("Connecting to the car's video ...")
    vid = Video()
    if not vid.wait_ready():
        print("\nNO VIDEO. Check: laptop is on the car's WiFi, phone is disconnected from the car,")
        print("car is switched ON and the camera light is green. Then run again.")
        car.close()
        vid.close()
        input("Enter to close")
        return
    print("Video OK.")
    try:
        while True:
            print("\nTests:")
            for k, n, _ in TESTS:
                print(f"  {k}  {n}")
            print("  a  ALL in order")
            print("  z  finish: zip the results to the Desktop")
            c = input("Choose: ").strip().lower()
            if c == "z":
                break
            todo = TESTS if c == "a" else [t for t in TESTS if t[0] == c]
            for _, _, fn in todo:
                fn(car, vid)
                car.stop()
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C.")
    finally:
        car.close()
        vid.close()
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob("*"):
            z.write(p, p.relative_to(OUT.parent))
    print("\nDONE. Send this file in the chat:\n  ", zp)
    input("Enter to close")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # always leave the car stopped
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for _ in range(5):
                s.sendto(packet(CENTER, STOP), (CAR_IP, PORT))
        except Exception:
            pass
        print("ERROR:", repr(e))
        input("Enter to close")
