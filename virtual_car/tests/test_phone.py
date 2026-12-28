"""A phone as the driver of a virtual car: its page, the thumbs, the QR code, what the game tells it, and the whole way. SIMULATION, and no real phone: a program or a browser without a window plays the phone.
Run: python -m unittest discover -s virtual_car/tests       With the windows, for half a minute: EX4_WINDOW=1
Everything here listens at 127.0.0.1 only: nothing opens this PC to its WiFi."""
import http.client
import itertools
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2  # noqa: E402
import game  # noqa: E402
import numpy as np  # noqa: E402
import virtual_car as vc  # noqa: E402
ways = sys.path[:]
with mock.patch.object(sys, "argv", sys.argv[:1]):      # race_car.py would take the words of the test for its own
    import phone_car as pc  # noqa: E402
sys.path[:] = ways                                     # the programs that a test starts must find what they always find

BROWSER = next((q for q in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Google\Chrome\Application\chrome.exe") if Path(q).exists()), None)
GREEN = np.full((360, 640, 3), (60, 200, 40), np.uint8)
NUMBERS = itertools.count(60)                          # of the cars in these tests: far from those of an open game


class Someone:
    """A phone, as a program: one connection, one request after the other"""

    def __init__(self, address, me="a"):
        self.me, self.n, (self.host, self.port, self.code) = me, 0, re.match(r"http://([\d.]+):(\d+)/(\w+)/", address).groups()
        self.line = http.client.HTTPConnection(self.host, int(self.port), timeout=5)

    def ask(self, how, what, body=None):
        self.line.request(how, what if what.startswith("/") else "/%s/%s" % (self.code, what), body)
        answer = self.line.getresponse()
        return answer.status, answer.read(), answer.headers

    def drive(self, wheel=0.0, way=0, gear=2, **more):
        """(status, picture, what the referee says)"""
        status, picture, head = self.ask("POST", "drive", json.dumps({"me": self.me, "wheel": wheel, "way": way, "gear": gear, "n": self.n, **more}))
        about = json.loads(head["X-Car"]) if "X-Car" in head else {}
        self.n = about.get("n", self.n)
        return status, picture, about


class PhoneTest(unittest.TestCase):
    """The page and the thumbs"""

    def setUp(self):
        self.phone = pc.Phone(next(NUMBERS), b'{"key": "oval"}')
        self.phone.open("127.0.0.1")
        self.addCleanup(lambda: (self.phone.server.shutdown(), self.phone.server.server_close()))
        self.film = True
        threading.Thread(target=self.camera, daemon=True).start()
        self.addCleanup(setattr, self, "film", False)

    def someone(self, me="a"):
        a = Someone(self.phone.address(), me)
        self.addCleanup(a.line.close)
        return a

    def camera(self):
        while self.film:
            self.phone.show(GREEN)
            time.sleep(0.04)

    def test_tc_vir_30_only_this_page(self):
        """TC-VIR-30: only who knows the code gets the page, and only its own files leave this PC. Without its last stroke the address still works."""
        a = self.someone()
        for name, begins in (("", b"<!DOCTYPE html>"), ("phone.js", b"/*"), ("hands.js", b"/*"), ("hud.js", b"/*"), ("style.css", b"/*"), ("board.json", b'{"key"')):
            status, body, head = a.ask("GET", name)
            self.assertEqual((name, status, body[:len(begins)]), (name, 200, begins))
            self.assertEqual(int(head["Content-Length"]), len(body))
        status, _, head = a.ask("GET", "/" + a.code)
        self.assertEqual((status, head["Location"]), (308, "/%s/" % a.code))
        for path in ("/", "/aaaaaa/", "/%s" % a.code[:5], "/%s/phone_car.py" % a.code, "/%s/../phone_car.py" % a.code, "/%s/..%%2fphone_car.py" % a.code, "/%s/C:/Windows/win.ini" % a.code, "/%s/drive" % a.code, "/phone.js"):
            self.assertEqual((path, a.ask("GET", path)[0]), (path, 404))
        self.assertEqual(self.someone().ask("POST", "/aaaaaa/drive", "{}")[0], 404)
        self.assertEqual(self.phone.who, None)

    def test_tc_vir_31_garbage(self):
        """TC-VIR-31: a request that is no driving order changes nothing, and the page still works afterwards."""
        good = dict(me="a", wheel=0, way=1, gear=2, n=0)
        for wrong in (b"", b"hello", b"[1, 2]", b"\xff\xfe", b"{}", *(json.dumps({**good, **q}).encode() for q in ({"wheel": 1.2}, {"wheel": float("nan")}, {"wheel": "left"}, {"way": 2}, {"way": float("inf")}, {"gear": 6}, {"gear": -1}, {"n": None}))):
            self.assertEqual((wrong, self.someone().ask("POST", "drive", wrong)[0]), (wrong, 400))
        self.assertEqual(self.someone().ask("POST", "drive", b" " * 301)[0], 413)
        self.assertEqual((self.phone.who, self.phone.way), (None, 0))
        self.assertEqual(self.someone().drive(way=1)[0], 200)

    def test_tc_vir_32_pictures(self):
        """TC-VIR-32: every picture of the camera reaches the phone once, over one connection and without a delay; when the camera sends nothing the phone hears it after 0.2 s and its thumbs still count."""
        a, seen, t0 = self.someone(), [], time.perf_counter()
        for _ in range(25):
            status, picture, about = a.drive()
            seen.append(about["n"])
        self.assertLess(time.perf_counter() - t0, 1.6)                             # 25 pictures take 1 s
        self.assertEqual((status, about["number"], seen), (200, self.phone.number, sorted(set(seen))))
        img = cv2.imdecode(np.frombuffer(picture, np.uint8), 1)
        self.assertEqual(img.shape, (360, 640, 3))
        self.assertLess(np.abs(img.astype(int) - GREEN).max(), 6)
        self.film = False
        time.sleep(0.1)
        a.drive()
        t0 = time.perf_counter()
        self.assertEqual(a.drive(way=1, gear=4)[:2], (204, b""))
        self.assertTrue(0.15 < time.perf_counter() - t0 < 0.5)
        self.assertEqual((self.phone.way, self.phone.gear), (1, 4))

    def test_tc_vir_33_thumbs(self):
        """TC-VIR-33: half a wheel is half a wheel, all the way is the stop; the gears are the six of Manual Car. A phone that says nothing for 0.6 s: throttle off, wheels straight, as with no key held."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as car, mock.patch.object(pc.mc, "OUT_S", 0.10):
            car.bind(("127.0.0.1", 0))
            with mock.patch.object(pc.rc, "CAR", car.getsockname()):
                hands = pc.mc.Hands(pc.Keys(self.phone))
                a, got = self.someone(), {}
                try:
                    time.sleep(0.1)
                    straight = hands.steer
                    for name, q in (("go", dict(way=1)), ("half", dict(way=1, wheel=0.5)), ("left", dict(way=1, wheel=1)), ("right", dict(way=1, wheel=-1)), ("last", dict(way=1, gear=5)), ("back", dict(way=-1, gear=0)), ("free", {})):
                        end = time.perf_counter() + 0.4
                        while time.perf_counter() < end:
                            a.drive(**q)
                        got[name] = hands.steer, hands.gas, hands.gear
                    for _ in range(8):
                        a.drive(way=1, wheel=1)
                    before = hands.gas
                    time.sleep(0.45)
                    still = hands.gas
                    time.sleep(0.45)
                    silent = hands.steer, hands.gas
                finally:
                    hands.on = False
                    hands.join(1)
                    hands.sock.close()
            car.setblocking(False)
            self.assertEqual((car.recv(32)[:3].hex(), len(got)), ("ca47d5", 7))      # it really went out as the orders of the car
        self.assertGreater(got["go"][1], 0x88)
        self.assertEqual((got["go"][0], got["go"][2]), (straight, 3))
        self.assertTrue(5 < got["half"][0] < straight - 10, got)
        self.assertEqual((got["left"][0], got["right"][0]), (0x00, 0xFF))
        self.assertEqual((got["last"][1], got["last"][2]), (0xFF, 6))
        self.assertTrue(0x50 < got["back"][1] < 0x78 and got["back"][2] == 1, got)
        self.assertEqual(got["free"][:2], (straight, 0x80))
        self.assertTrue(before > 0x88 and still > 0x88)                            # a short gap in the WiFi is no reason to stop
        self.assertEqual(silent, (straight, 0x80))

    def test_tc_vir_34_one_phone(self):
        """TC-VIR-34: a second phone is told that the car is taken and changes nothing. When the first one was silent for 3 s, it may drive."""
        a, b = self.someone("a"), self.someone("b")
        self.assertEqual(a.drive(way=1, gear=4)[0], 200)
        self.assertEqual(b.drive(way=-1, wheel=1, gear=0)[0], 409)
        self.assertEqual((self.phone.who, self.phone.way, self.phone.wheel, self.phone.gear), ("a", 1, 0.0, 4))
        self.phone.heard -= 3.1
        self.assertEqual(self.someone("b").drive(way=-1)[0], 200)
        self.assertEqual((self.phone.who, self.phone.way), ("b", -1))
        self.assertEqual(a.drive(way=1)[0], 409)

    TRY = """
(async () => {
  const wait = ms => new Promise(q => setTimeout(q, ms)), $ = id => document.getElementById(id), w = innerWidth, h = innerHeight, range = Math.max(56, Math.min(110, Math.min(w, h) * 0.2)), errors = [];
  addEventListener("error", e => errors.push(String(e.message)));
  const finger = (pad, type, id, x, y) => $(pad).dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: "touch", clientX: x, clientY: y, bubbles: true, cancelable: true }));
  const tell = async step => { const m = $("map"), ink = m.width ? m.getContext("2d").getImageData(0, 0, m.width, m.height).data.reduce((s, q) => s + (q > 0), 0) : 0;
    await fetch("told", { method: "POST", body: JSON.stringify({ step, errors, start: !$("start").hidden, hud: !$("hud").hidden, hint: $("hint").hidden ? "" : $("hint").textContent, laps: $("laps").textContent, unit: $("unit").textContent,
      time: $("time").textContent, place: $("place").hidden ? "" : $("place").textContent, warns: !$("warn").hidden, speed: $("speed").textContent, gear: $("gear").textContent, number: $("number").textContent, map: ink, pixel: [...$("scene").getContext("2d").getImageData(320, 180, 1, 1).data] }) }); };
  await wait(700); await tell("open");
  $("drive").click(); await wait(200); await tell("drive");
  finger("gas", "pointerdown", 1, w * 0.8, h * 0.7); await wait(300); await tell("go");
  finger("gas", "pointermove", 1, w * 0.8, h * 0.7 - range * 0.36 * 2); await wait(300); await tell("faster");
  finger("steer", "pointerdown", 2, w * 0.2, h * 0.7); finger("steer", "pointermove", 2, w * 0.2 - range * 0.5, h * 0.7); await wait(400); await tell("left");
  finger("gas", "pointermove", 1, w * 0.8, h * 0.7 + range * 0.36 * 4); await wait(300); await tell("back");
  finger("gas", "pointerup", 1, w * 0.8, h * 0.7); finger("steer", "pointerup", 2, w * 0.2, h * 0.7); await wait(400); await tell("off");
  await wait(400); await tell("news");
  await wait(400); await tell("other");
})();
"""

    @unittest.skipUnless(BROWSER, "no Edge or Chrome on this computer")
    def test_tc_vir_35_page(self):
        """TC-VIR-35: the page in a real browser: DRIVE, then two fingers that steer and drive, the picture of the camera, the numbers and the map of the referee, the warning beside the road, and the word that another phone has the car."""
        phone, told = self.phone, {}
        phone.board = vc.map_for_phone(game.Plan(shape="oval", number=4101)).encode()

        class Told(pc.Page):
            def do_POST(self):
                if self.asked()[0] != "told":
                    return super().do_POST()
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                told[q["step"]] = dict(q, says=(phone.wheel, phone.way, phone.gear))
                if q["step"] == "off":
                    phone.news = dict(laps=3.25, unit="LAPS", left=17.4, done=False, v=55.6, out=True, place=2, behind=1.4, cars=[[60, 40, 0.5], [90, 50, 1.0]])
                    phone.told, phone.number = time.perf_counter() + 60, 2
                if q["step"] == "news":
                    phone.who, phone.heard = "somebody else", time.perf_counter() + 60
                self.answer(204)

        phone.server.RequestHandlerClass = Told
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as there:
            page, script = Path(there) / "page.html", Path(there) / "try.js"
            page.write_text(pc.FILES[""].read_text(encoding="utf-8").replace("</body>", '<script src="try.js"></script></body>'), encoding="utf-8")
            script.write_text(self.TRY, encoding="utf-8")
            with mock.patch.dict(pc.FILES, {"": page, "try.js": script}):
                it = subprocess.Popen([BROWSER, "--headless=new", "--no-first-run", "--user-data-dir=" + str(Path(there) / "user"), "--window-size=900,420", phone.address()], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                end = time.perf_counter() + 40
                while "other" not in told and time.perf_counter() < end:
                    time.sleep(0.1)
                subprocess.run(["taskkill", "/PID", str(it.pid), "/T", "/F"], capture_output=True)
                it.wait(10)
        self.assertEqual(list(told), ["open", "drive", "go", "faster", "left", "back", "off", "news", "other"])
        self.assertEqual(told["other"]["errors"], [])
        self.assertEqual((told["open"]["start"], told["open"]["hud"], told["open"]["says"]), (True, False, (0, 0, 2)))
        self.assertLess(max(abs(a - b) for a, b in zip(told["open"]["pixel"], (40, 200, 60, 255))), 6)
        self.assertEqual((told["drive"]["start"], told["drive"]["hud"]), (False, True))
        self.assertIn("Hold here", told["drive"]["hint"])
        self.assertEqual((told["go"]["says"], told["go"]["hint"], told["go"]["gear"]), ((0, 1, 2), "", "GEAR 3 of 6"))
        self.assertEqual(told["faster"]["says"], (0, 1, 4))
        self.assertAlmostEqual(told["left"]["says"][0], 0.5 ** 1.25, delta=0.02)
        self.assertEqual((told["back"]["says"][1:], told["back"]["gear"]), ((-1, 0), "BACK"))
        self.assertEqual(told["off"]["says"][:2], (0, 0))
        q = told["news"]
        self.assertEqual((q["laps"], q["unit"], q["time"], q["place"], q["warns"], q["speed"], q["number"]), ("3.25", "LAPS", "17.4", "PLACE 2 OF 2, 1.4 S BEHIND", True, "2.0", "2"))
        self.assertGreater(q["map"], 5000)
        self.assertIn("ANOTHER PHONE", told["other"]["hint"])


class CodeTest(unittest.TestCase):
    """The QR code and the way to it"""

    def test_tc_vir_36_code(self):
        """TC-VIR-36: the QR code can be read in the smallest window, also with the longest address. In no network the window says so instead."""
        for address in ("http://10.0.0.7:8000/abcdef/", "http://192.168.137.111:65535/xyz789/"):
            for size in (0.36, 0.5, 1):
                img = cv2.resize(pc.card(address, 1, 1, 3, True, 720, 1440), None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
                self.assertEqual((size, cv2.QRCodeDetector().detectAndDecode(img)[0]), (size, address))
        img = pc.card("", 1, 1, 0, False, 720, 1440)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(img)[0], "")
        self.assertLess(img.min(), 60)

    def test_tc_vir_37_addresses(self):
        """TC-VIR-37: the QR code never shows an address where no phone can come: not this PC's own, not one without a network, not the one in the WiFi of the real car. The key N shows the next one."""
        with mock.patch.object(pc, "own_addresses", lambda: ["172.16.11.23", "169.254.7.7", "192.168.137.1", "10.9.8.7", "192.168.137.1"]), mock.patch.object(pc.socket.socket, "connect", side_effect=OSError):
            self.assertEqual(pc.addresses(), ["192.168.137.1", "10.9.8.7"])
        with mock.patch.object(pc, "own_addresses", lambda: ["172.16.11.1"]), mock.patch.object(pc.socket.socket, "connect", side_effect=OSError):
            self.assertEqual(pc.addresses(), ["172.16.11.1"])                      # the hotspot of this PC, as "Let Other PCs In.bat" makes it
        phone = pc.Phone()
        phone.server, phone.can = mock.Mock(server_address=("", 8000)), ["192.168.137.1", "10.9.8.7"]
        seen = []
        for phone.at in range(3):
            seen.append(phone.address())
        self.assertEqual(seen, ["http://192.168.137.1:8000/%s/" % phone.code, "http://10.9.8.7:8000/%s/" % phone.code, seen[0]])

    def test_tc_vir_38_never_the_real_car(self):
        """TC-VIR-38: started for the real car it ends at once and says why: no page, no command."""
        done = subprocess.run([sys.executable, str(HERE.parent / "phone_car.py")], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 1)
        self.assertIn("only the virtual cars", done.stderr)
        self.assertNotIn("PHONE: http", done.stdout)


class GameTest(unittest.TestCase):
    """What the game tells the phone"""

    def test_tc_vir_39_referee(self):
        """TC-VIR-39: the phone gets its own laps, the time that is left, its place and how far behind it is, and where all cars are; after 60 s the laps that count. On free floor it gets cards and no map."""
        cars = [{k: v if v is None else np.array([v])[0] for k, v in q.items()} for q in (        # the game sends numbers of numpy: json does not take all of them
            dict(x=10.126, y=20.0, th=0.5, v=44.44, laps=6.0, laps60=None, s=50.0, out=False), dict(x=30, y=40, th=1.0, v=30, laps=4.8, laps60=None, s=50.0, out=True))]
        q = vc.for_phone(game.Plan(), cars, 1)
        self.assertEqual((q["laps"], q["unit"], q["left"], q["done"], q["out"], q["place"], q["behind"], q["v"]), (4.8, "LAPS", 10.0, False, True, 2, 10.0, 30))
        self.assertEqual(q["cars"], [[10.13, 20.0, 0.5], [30, 40, 1]])
        cars[1].update(laps=np.float64(9.0), laps60=np.float64(5.51), s=np.float64(80.0))
        self.assertEqual([vc.for_phone(game.Plan(), cars, 1)[k] for k in ("laps", "left", "done")], [5.51, 0, True])
        self.assertEqual([vc.for_phone(game.Plan(what="qr"), cars, 0)[k] for k in ("laps", "unit")], [24.0, "CARDS"])
        self.assertLess(len(json.dumps(vc.for_phone(game.Plan(), cars * 2, 0))), 600)      # it travels in the head of every picture
        self.assertEqual(vc.map_for_phone(game.Plan(what="qr")), "")
        b = game.Plan(shape="oval", number=4101).board()
        q = json.loads(vc.map_for_phone(game.Plan(shape="oval", number=4101)))
        self.assertEqual((q["key"], q["size"], q["way"]), ("oval", [float(k) for k in b.size], [float(b.way[0])]))
        self.assertLess(np.abs(np.array(q["left"]) - np.asarray(b.left)[::6]).max(), 0.051)
        self.assertLess(np.abs(np.array(q["mid"][0]) - np.asarray(b.mid)[0]).max(), 0.051)

    def test_tc_vir_40_chosen(self):
        """TC-VIR-40: the phone stands in the list of drivers, two of them may drive in one game, and its short name fits beside a car."""
        can = vc.drivers()
        self.assertIn(vc.PHONE, [d.name for d in can])
        plan, who = vc.from_words(["race", "phone", "phone"], can)
        self.assertEqual(([d.name for d in who], plan.cars, plan.race), ([vc.PHONE] * 2, 2, True))
        self.assertEqual(vc.short(vc.PHONE), "Phone")
        self.assertEqual(vc.NEWS_FROM, pc.NEWS)


@unittest.skipUnless(os.environ.get("EX4_WINDOW"), "opens windows: EX4_WINDOW=1")
class WholeTest(unittest.TestCase):
    """The program, the game and a phone, over the network"""

    def test_tc_vir_41_a_lap_by_phone(self):
        """TC-VIR-41: a phone that looks at the numbers of the referee drives a whole lap without leaving the road; when it says nothing any more the car stands, and the drive is saved."""
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"VIRTUAL_DRIVES": folder, "VIRTUAL_PHONE": "127.0.0.1"}):
            table = vc.Table(game.Plan(shape="oval", number=4101), [vc.Driver(vc.PHONE, HERE.parent / "phone_car.py")], [(0.36, (0, 0))])
            state, on = [None], [True]

            def look():
                while on[0]:
                    state[0] = table.news()
                    time.sleep(0.04)

            looker = threading.Thread(target=look, daemon=True)
            try:
                looker.start()
                end, address = time.perf_counter() + 40, None
                while address is None or not state[0] or not state[0]["watched"][0]:
                    self.assertLess(time.perf_counter(), end, "it did not start")
                    address = re.search(r"PHONE: (http://\S+)", (vc.HERE / "logs" / "car_1.txt").read_text(errors="replace"))
                    time.sleep(0.2)
                a = Someone(address[1])
                self.addCleanup(a.line.close)
                mid = np.array(json.loads(a.ask("GET", "board.json")[1])["mid"])
                pictures, wheel, end = 0, 0.0, time.perf_counter() + 45
                while time.perf_counter() < end:
                    status, picture, q = a.drive(wheel=round(wheel, 3), way=1, gear=1)
                    pictures += status == 200
                    if "cars" not in q:
                        continue
                    if q["laps"] >= 1.02:
                        break
                    x, y, th = q["cars"][0]
                    near = int(np.argmin(np.hypot(*(mid - (x, y)).T)))
                    goal = mid[(near + 5) % len(mid)] - (x, y)                       # 15 cm further on
                    off = (math.atan2(goal[1], goal[0]) - th + math.pi) % (2 * math.pi) - math.pi
                    wheel = max(-1.0, min(1.0, 2.2 * off))
                self.assertGreaterEqual(q["laps"], 1.0, q)
                self.assertGreater(pictures, 100)
                self.assertEqual(cv2.imdecode(np.frombuffer(picture, np.uint8), 1).shape, (360, 640, 3))
                self.assertEqual(state[0]["cars"][0]["outs"], 0)
                time.sleep(1.5)
                self.assertLess(abs(state[0]["cars"][0]["v"]), 1)
            finally:
                on[0] = False
                looker.join(1)
                table.close()
            self.assertEqual(len(list(Path(folder).glob("*/Drives/*.zip"))), 1)


if __name__ == "__main__":
    unittest.main()
