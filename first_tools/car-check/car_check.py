"""Car Check: live view from the car's camera + every test from one window.
Keys (click the video window first):
  T  AUTOMATIC TEST: runs every step by itself and measures from the video whether and when the car moved
  1 wheels full one way   2 wheels full other way   3 forward 50%   4 forward 100%
  5 reverse 50%           6 reverse 100%            (each one runs 2 s, then stops)
  W/S throttle up/down, A/D steer, SPACE stop + straight, R record on/off, Q quit
Everything shown on screen is also written to car_check_log.txt."""
import os, socket, subprocess, threading, time
import cv2
import numpy as np

CAR_IP, PORT = "172.16.11.1", 23458
RTSP = "rtsp://172.16.11.1/live/ch00_1"
BASE = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
LOG = open("car_check_log.txt", "a", encoding="utf-8")


def log(s):
    line = time.strftime("%H:%M:%S ") + s
    print(line); LOG.write(line + "\n"); LOG.flush()


def packet(st, th):
    p = BASE[:]; p[9], p[10] = st & 0xFF, th & 0xFF; p[14] = p[9] ^ p[10] ^ p[11]; return bytes(p)


class Link:
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.st, self.th = 0x80, 0x80
        self.sent, self.err = 0, ""
        self.until = None
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            if self.until is not None and time.time() > self.until:
                self.st, self.th, self.until = 0x80, 0x80, None
                log("   test step over: stop + straight")
            try:
                self.sock.sendto(packet(self.st, self.th), (CAR_IP, PORT)); self.sent += 1; self.err = ""
            except OSError as e:
                self.err = str(e)
            time.sleep(0.05)

    def set(self, st, th, secs=None):
        self.st, self.th = max(0, min(255, st)), max(0, min(255, th))
        self.until = time.time() + secs if secs else None


class Video:
    def __init__(self):
        self.frame, self.times, self.ok = None, [], False
        self.keep = None      # list of (arrival time, small gray frame) while an automatic test runs
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            cap = cv2.VideoCapture(RTSP)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while cap.isOpened():
                ok, f = cap.read()
                if not ok:
                    break
                now = time.time()
                self.frame, self.ok = f, True
                self.times.append(now); self.times = self.times[-40:]
                if self.keep is not None:
                    self.keep.append((now, cv2.cvtColor(cv2.resize(f, (192, 108)), cv2.COLOR_BGR2GRAY)))
            self.ok = False
            cap.release()
            time.sleep(1.0)

    def fps(self):
        t = self.times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 5 and t[-1] > t[0] else 0.0


def net_info():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((CAR_IP, PORT)); me = s.getsockname()[0]
    except OSError:
        me = "none"
    ssid = "?"
    try:
        out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True, timeout=5).stdout
        for l in out.splitlines():
            if l.strip().startswith("SSID") and "BSSID" not in l:
                ssid = l.split(":", 1)[1].strip()
    except Exception:
        pass
    return me, ssid


TESTS = {ord("1"): ("wheels full one way", 0x40, 0x80), ord("2"): ("wheels full other way", 0xC0, 0x80),
         ord("3"): ("forward 50%", 0x80, 0xC0), ord("4"): ("forward 100%", 0x80, 0xFF),
         ord("5"): ("reverse 50%", 0x80, 0x40), ord("6"): ("reverse 100%", 0x80, 0x00)}


AUTO = [  # (what, steering, throttle, seconds)  -- then the car rests before the next step
    ("still (camera noise)", 0x80, 0x80, 2.0),
    ("forward 50%", 0x80, 0xC0, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("forward 100%", 0x80, 0xFF, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("reverse 50%", 0x80, 0x40, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("reverse 100%", 0x80, 0x00, 0.6), ("rest", 0x80, 0x80, 1.5),
    ("brake: forward 100%", 0x80, 0xFF, 0.7), ("brake: full reverse", 0x80, 0x00, 0.25), ("rest", 0x80, 0x80, 1.5),
    ("coast: forward 100%", 0x80, 0xFF, 0.7), ("coast: let go", 0x80, 0x80, 1.5),
    ("steer one way, slow", 0x40, 0xB0, 1.0), ("rest", 0x80, 0x80, 1.0),
    ("steer other way, slow", 0xC0, 0xB0, 1.0), ("rest", 0x80, 0x80, 1.0),
]


def motion(frames):
    """Per frame: how fast the picture moves forward/back (zoom) and sideways (turning), from optical flow."""
    out = []
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 2, 13, 2, 5, 1.1, 0)
        h, w = a.shape
        ys, xs = np.mgrid[0:h, 0:w]
        rx, ry = xs - w / 2, ys - h / 2
        r = np.hypot(rx, ry) + 1e-6
        zoom = np.median((fl[..., 0] * rx + fl[..., 1] * ry) / r)      # + = moving forward
        side = np.median(fl[..., 0])                                     # + = picture slides right (car turns left)
        out.append((t1, float(zoom), float(side), float(np.median(np.hypot(fl[..., 0], fl[..., 1])))))
    return out


def auto_test(link, vid):
    folder = time.strftime("auto_test_%H%M%S")
    os.makedirs(folder, exist_ok=True)
    log(f"AUTO TEST start -> folder {folder}")
    vid.keep = []
    plan = []
    for what, st, th, secs in AUTO:
        t = time.time()
        link.set(st, th)
        plan.append((t, what, st, th))
        log(f"   {what}: steering 0x{st:02X} throttle 0x{th:02X} for {secs} s")
        while time.time() - t < secs:
            time.sleep(0.005)
    link.set(0x80, 0x80)
    time.sleep(0.5)
    frames, vid.keep = vid.keep, None
    mo = motion(frames)
    with open(os.path.join(folder, "commands.csv"), "w") as fh:
        fh.write("time,step,steering,throttle\n")
        for t, w, st, th in plan:
            fh.write(f"{t:.4f},{w},{st},{th}\n")
    with open(os.path.join(folder, "motion.csv"), "w") as fh:
        fh.write("time,zoom,side,flow\n")
        for row in mo:
            fh.write("%.4f,%.4f,%.4f,%.4f\n" % row)
    # summary: for each step, how much the picture moved, and how long after the command it started moving
    noise = [m[3] for m in mo if plan[0][0] <= m[0] < plan[1][0]]
    thr = (np.median(noise) if noise else 0.05) * 3 + 0.08
    log(f"   camera noise level {np.median(noise) if noise else float('nan'):.3f} px/frame, 'moving' above {thr:.3f}")
    for k, (t, what, st, th) in enumerate(plan):
        t_end = plan[k + 1][0] if k + 1 < len(plan) else t + 2
        seg = [m for m in mo if t <= m[0] < t_end + 0.6]
        if not seg or what == "rest":
            continue
        moving = [m for m in seg if m[3] > thr]
        onset = (moving[0][0] - t) * 1000 if moving else None
        z = np.mean([m[1] for m in seg]); sd = np.mean([m[2] for m in seg])
        log(f"   {what:24s} moved: {'YES' if moving else 'no '}  start after {onset:5.0f} ms  forward {z:+.2f}  turn {sd:+.2f}"
            if moving else f"   {what:24s} moved: no")
    log(f"AUTO TEST done. {len(frames)} frames. Files in {folder} (send this folder to Claude).")


def main():
    me, ssid = net_info()
    log(f"Car Check start. WiFi: {ssid}  laptop address toward car: {me}"
        + ("  (GOOD)" if me.startswith("172.16.11.") else "  (PROBLEM: not on the car's network)"))
    link, vid = Link(), Video()
    rec, writer = False, None
    cv2.namedWindow("Car Check", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Car Check", 1100, 700)
    last_net = time.time()
    while True:
        if time.time() - last_net > 5:
            me, ssid = net_info(); last_net = time.time()
        f = vid.frame.copy() if vid.frame is not None else np.zeros((720, 1280, 3), np.uint8)
        h, w = f.shape[:2]
        lines = [f"WiFi {ssid}   laptop {me}   video {'OK' if vid.ok else 'NONE'} {vid.fps():.0f} fps",
                 f"steering 0x{link.st:02X} ({(link.st-128)/64*100:+.0f}%)   throttle 0x{link.th:02X} ({(link.th-128)/127*100:+.0f}%)   packets sent {link.sent}"
                 + (f"   SEND ERROR {link.err}" if link.err else ""),
                 "T = AUTOMATIC TEST (car on the floor, 1.5 m clear)  |  1-6 single tests  W S A D drive  SPACE stop  R rec  Q quit"]
        if rec:
            lines.append("RECORDING")
        cv2.rectangle(f, (0, 0), (w, 34 * len(lines) + 12), (0, 0, 0), -1)
        for i, s in enumerate(lines):
            cv2.putText(f, s, (14, 34 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        if rec and vid.frame is not None:
            if writer is None:
                writer = cv2.VideoWriter(time.strftime("car_check_%H%M%S.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(f)
        cv2.imshow("Car Check", f)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("t"):
            auto_test(link, vid)
        elif k in TESTS:
            name, st, th = TESTS[k]; link.set(st, th, 2.0); log(f"TEST {chr(k)}: {name} for 2 s")
        elif k == ord("w"):
            link.set(link.st, min(0xFF, max(link.th, 0x80) + 0x10)); log(f"throttle 0x{link.th:02X}")
        elif k == ord("s"):
            link.set(link.st, max(0x00, min(link.th, 0x80) - 0x10)); log(f"throttle 0x{link.th:02X}")
        elif k == ord("a"):
            link.set(max(0x40, link.st - 0x10), link.th); log(f"steering 0x{link.st:02X}")
        elif k == ord("d"):
            link.set(min(0xC0, link.st + 0x10), link.th); log(f"steering 0x{link.st:02X}")
        elif k == ord(" "):
            link.set(0x80, 0x80); log("stop + straight")
        elif k == ord("r"):
            rec = not rec
            if not rec and writer is not None:
                writer.release(); writer = None
            log("recording " + ("on" if rec else "off"))
    link.set(0x80, 0x80); time.sleep(0.3)
    if writer is not None:
        writer.release()
    log("Car Check closed.")


if __name__ == "__main__":
    main()
