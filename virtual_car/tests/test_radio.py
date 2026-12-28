"""The radio of the virtual car: does it speak like the real one? Nothing here talks to a real car: every address is one of this PC.
Run: python -m unittest discover -s virtual_car/tests"""
import os
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import radio  # noqa: E402

LIVE = "rtsp_transport;%s|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0"          # as race_car.py opens the camera
QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 45]


def command(steer, gas):
    """16 bytes as every program of the course sends them"""
    p = bytearray(bytes.fromhex("ca47d500000000006680808000008099"))
    p[9], p[10] = steer, gas
    p[14] = p[9] ^ p[10] ^ p[11]
    return bytes(p)


def grey(bright, mark=0):
    """A camera picture of one brightness, with a white square whose place says which one it is"""
    img = np.full((360, 640, 3), bright, np.uint8)
    img[100:160, 40 + 60 * mark:100 + 60 * mark] = 255
    return cv2.imencode(".jpg", img, QUALITY)[1].tobytes()


class RadioTest(unittest.TestCase):
    """What goes through the air"""

    def open(self, which=lambda _: 0, address="127.0.0.91"):
        self.heard = []
        r = radio.Radio(address, which, lambda *q: self.heard.append(q), (0, 0))
        self.addCleanup(r.close)
        return r

    def test_tc_vir_1_commands(self):
        """TC-VIR-1: a command arrives as it was sent, for the right car. Anything that is no command for this car does nothing: too short, another beginning, a wrong check byte."""
        r = self.open()
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(s.close)
        good = command(0x20, 0xA8)
        broken = bytearray(good)
        broken[10] ^= 1
        for p in (good, good[:15], b"\x00" + good[1:], bytes(broken), b"close", command(0xFF, 0x5C)):
            s.sendto(p, (r.address, r.ports[0]))
        end = time.perf_counter() + 3
        while len(self.heard) < 2 and time.perf_counter() < end:
            time.sleep(0.01)
        time.sleep(0.1)
        self.assertEqual([q[:3] for q in self.heard], [(0, 0x20, 0xA8), (0, 0xFF, 0x5C)])

    def test_tc_vir_2_packets(self):
        """TC-VIR-2: the packets of a picture, put together again, are the same picture to the last byte, and none is too big for a network."""
        rng = np.random.default_rng(1)
        jpeg = cv2.imencode(".jpg", cv2.resize(rng.integers(0, 255, (45, 80, 3), np.uint8), (640, 360)), QUALITY)[1].tobytes()
        got = []
        radio.Viewer(0, got.append).show(radio.pieces(jpeg), 90000)
        self.assertGreater(len(got), 5)
        self.assertLessEqual(max(len(p) for p in got), 1472)                   # what fits into one packet of Ethernet or WiFi
        numbers, data, tables = [], b"", b""
        for i, p in enumerate(got):
            first, kind, n, stamp, _ = struct.unpack(">BBHII", p[:12])
            self.assertEqual((first, kind & 0x7F, stamp, kind >> 7), (0x80, 26, 90000, i == len(got) - 1))
            numbers.append(n)
            at, rest = int.from_bytes(p[13:16], "big"), p[20:]
            self.assertEqual((p[16], p[17], p[18] * 8, p[19] * 8), (1, 255, 640, 360))
            if at == 0:
                size = struct.unpack(">H", rest[2:4])[0]
                tables, rest = rest[4:4 + size], rest[4 + size:]
            self.assertEqual(at, len(data))
            data += rest
        self.assertEqual([(q - numbers[0]) & 0xFFFF for q in numbers], list(range(len(got))))
        _, _, _, right_tables, right = radio.apart(jpeg)
        self.assertEqual((tables, data), (right_tables, right))
        self.assertEqual(len(tables), 128)

    def test_tc_vir_3_camera(self):
        """TC-VIR-3: OpenCV sees the pictures, opened exactly as the race program does it (UDP) and as most other programs do it (TCP). When the program is gone nobody sends to it any more."""
        r = self.open()
        for way in ("udp", "tcp"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = LIVE % way
            stop = self.film(r, lambda k: grey(90, k // 5 % 8))
            cap = cv2.VideoCapture("rtsp://%s:%d/live/ch00_1" % (r.address, r.ports[1]), cv2.CAP_FFMPEG)
            self.assertTrue(cap.isOpened(), way)
            seen = set()
            for _ in range(60):
                ok, img = cap.read()
                self.assertTrue(ok, way)
                self.assertEqual(img.shape, (360, 640, 3))
                self.assertAlmostEqual(float(img[300, 320].mean()), 90, delta=6)
                seen.add(int(img[130, 70::60, 1].argmax()))
            cap.release()
            stop()
            self.assertGreaterEqual(len(seen), 5, "%s: always the same picture" % way)
            end = time.perf_counter() + 3
            while r.viewers and time.perf_counter() < end:
                r.send(0, grey(90), 1.0)
                time.sleep(0.05)
            self.assertEqual(r.viewers, [], way)

    def film(self, r, picture):
        """Sends pictures until the returned function is called"""
        on = [True]

        def go():
            k = 0
            while on[0]:
                r.send(0, picture(k), k / 25)
                k += 1
                time.sleep(0.04)
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return lambda: (on.clear(), on.append(False), t.join())

    def test_tc_vir_5_taken(self):
        """TC-VIR-5: a second virtual car at the same address says so. It does not take the commands away from the first one."""
        r = self.open()
        with self.assertRaises(OSError):
            radio.Radio(r.address, lambda _: 0, print, r.ports)


if __name__ == "__main__":
    unittest.main()
