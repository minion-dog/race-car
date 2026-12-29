"""The page for a phone (TC-PHN): the real phone.py on 127.0.0.1. A small pretend program takes the place of the window, the real car is never used.

    python -m unittest discover -s phone -v

The last class starts the whole program with a film, a fake car and a window that nobody sees. It needs the computing time of the whole laptop,
so it only runs when somebody asks for it, never while the car drives, and only when race_car/ has the page:

    PowerShell:  $env:EX4_WINDOW = 1; python -m unittest discover -s phone -v
"""

import csv
import http.client
import json
import os
import re
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tests")]
import helpers  # noqa: E402
import phone  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

NOWHERE = "127.0.0.1", 9            # the car of these tests: this laptop, a port where nobody listens
PASS_S = 0.02                       # so long one pass of the window takes in the real program
AT_ONCE_S = 0.15                    # after STOP no throttle may come later than this
CALL_S = 0.001                      # so long show() and key() may hold up the window at most (median)
OTHER_WIFI = "203.0.113.1", 23458   # an address from the examples of the internet standards: no such car
GARBAGE = [b"\x00\xff\x16\x03\x01" * 50, b"GET\r\n\r\n", b"HELLO CAR\r\n\r\n", b"GET / HTTP/9.9\r\n\r\n", b"GET /" + b"a" * 100_000 + b" HTTP/1.0\r\n\r\n",
           b"POST /../../stop HTTP/1.0\r\n\r\n", b"DELETE /x HTTP/1.0\r\n\r\n", b"GET /\xe9\xff HTTP/1.0\r\n\r\n", b"GET / HTTP/1.0\r\n" + b"X: y\r\n" * 5000 + b"\r\n"]

# =====================================================================
# THE PRETEND PROGRAM
# =====================================================================


class PretendProgram:
    """Does with the page what main() in race_car.py does: shows it a picture in every pass and asks it for a key. G starts, SPACE stops."""

    def __init__(self, car: tuple[str, int] = NOWHERE, pictures: bool = True) -> None:
        """Starts the page and the pretend window. pictures: False = the camera sends nothing."""
        self.orders, self.keys, self.took = [], [], []
        self.start, self.held, self.on, self.pictures, self.pipe_broken = None, False, True, pictures, False
        self.page = phone.Phone(self, car, lambda: self.orders.append(("stop_car", time.perf_counter())))
        self.thread = threading.Thread(target=self.window, daemon=True)
        self.thread.start()

    def send(self, order: tuple) -> None:
        """The pipe to the driving process: remembers what goes through and when."""
        if self.pipe_broken:
            raise BrokenPipeError
        self.orders.append((order[0], time.perf_counter()))

    def window(self) -> None:
        """The loop of the window. While held is True the mouse holds it: nothing happens."""
        n = 0
        while self.on:
            if self.held:
                time.sleep(0.001)
                continue
            picture = np.full((612, 1088, 3), n % 256, np.uint8) if self.pictures else None
            now, n = time.perf_counter(), n + 1
            key = self.page.key(phone.NONE)
            self.page.show(picture, "STOPPED" if self.start is None else "RACE", 0.0 if self.start is None else 60 - now + self.start, 2.5, [1.0, 9.0, 15.5], "a text")
            self.took.append(time.perf_counter() - now)
            if key != phone.NONE:
                self.keys.append(chr(key))
            if key == phone.GO and self.start is None:
                self.start = now
                self.page.orders.send(("go", False))
            elif key == phone.SPACE:
                self.start = None
                self.page.orders.send(("stop",))
            time.sleep(PASS_S)

    def names(self) -> list[str]:
        """Returns what went to the driving process, without the times."""
        return [name for name, _ in self.orders]


class Hand:
    """A phone: asks the page as the browser does."""

    def __init__(self, text: str) -> None:
        """Takes the address as it stands in the window of the program."""
        self.host, self.code = re.search(r"http://([\d.]+:\d+)/(\w+)", text).groups()

    def ask(self, what: str = "", method: str = "GET", code: str | None = None) -> tuple[int, bytes]:
        """Returns the status and the answer. code: only to try a wrong one."""
        connection = http.client.HTTPConnection(self.host, timeout=3)
        try:
            connection.request(method, f"/{self.code if code is None else code}/{what}")
            answer = connection.getresponse()
            return answer.status, answer.read()
        finally:
            connection.close()

    def state(self) -> dict:
        """Returns what the page shows."""
        return json.loads(self.ask("now.json")[1])

    def start(self) -> tuple[int, bytes]:
        """Presses START, as somebody who has just looked at the page."""
        return self.ask("start?%r" % self.state()["t"], "POST")

    def stop(self) -> tuple[int, bytes]:
        """Presses STOP."""
        return self.ask("stop", "POST")

    def plug(self) -> socket.socket:
        """Opens a connection and says nothing yet."""
        host, port = self.host.split(":")
        return socket.create_connection((host, int(port)), 3)


# =====================================================================
# PUBLIC
# =====================================================================


class PageTest(unittest.TestCase):
    """The page and its buttons."""

    def open(self, **more) -> tuple[PretendProgram, Hand]:
        """Starts a pretend program with its page. Returns both when the address is there."""
        program = PretendProgram(**more)
        self.addCleanup(setattr, program, "on", False)
        self.assertTrue(wait(lambda: "http" in program.page.text), program.page.text)
        time.sleep(3 * PASS_S)
        return program, Hand(program.page.text)

    def test_tc_phn_1_the_page(self) -> None:
        """TC-PHN-1: the address gives a page with both buttons, the picture and the numbers. It needs nothing from the internet."""
        program, hand = self.open()
        status, page = hand.ask()
        self.assertEqual(200, status)
        for piece in (">START<", ">STOP<", 'id="picture"', 'id="laps"', 'id="best"', "prefers-color-scheme: dark", "width=device-width"):
            self.assertIn(piece, page.decode())
        self.assertNotRegex(page.decode(), r"(?i)(https?:)?//\w|@import|<script src")
        q = hand.state()
        self.assertEqual(("STOPPED", 2.5, 6.5, 6.5, "a text"), (q["state"], q["laps"], q["last"], q["best"], q["text"]))
        status, jpeg = hand.ask("now.jpg")
        self.assertEqual((200, phone.SIZE), (status, size(jpeg)))
        self.assertEqual([], program.names(), "only looking has given an order")

    def test_tc_phn_2_start_and_stop(self) -> None:
        """TC-PHN-2: START is the key G, STOP is SPACE, each arrives once in the window, and the page shows it."""
        program, hand = self.open()
        self.assertEqual(200, hand.start()[0])
        self.assertTrue(wait(lambda: program.start is not None))
        time.sleep(3 * PASS_S)
        self.assertEqual("RACE", hand.state()["state"])
        self.assertEqual(200, hand.stop()[0])
        self.assertTrue(wait(lambda: program.start is None))
        time.sleep(3 * PASS_S)
        self.assertEqual("STOPPED", hand.state()["state"])
        self.assertEqual(["g", " "], program.keys)
        self.assertEqual(["go", "stop", "stop"], program.names())            # one from the page itself, one from the window

    def test_tc_phn_3_stop_always(self) -> None:
        """TC-PHN-3: STOP reaches the driving process at once: when nothing drives, twice, and while the mouse holds the window. Without a driving process it goes to the car."""
        program, hand = self.open()
        program.held = True
        time.sleep(2 * PASS_S)
        for _ in range(2):
            moment = time.perf_counter()
            self.assertEqual(200, hand.stop()[0])
            self.assertEqual("stop", program.orders[-1][0])
            self.assertLess(program.orders[-1][1] - moment, AT_ONCE_S)
        self.assertEqual(["stop", "stop"], program.names())
        program.held = False
        self.assertTrue(wait(lambda: program.keys == [" "]), "the window did not get its key")
        program.pipe_broken = program.held = True
        self.assertEqual(200, hand.stop()[0])
        self.assertEqual("stop_car", program.names()[-1])

    def test_tc_phn_4_start_only_when_it_stands(self) -> None:
        """TC-PHN-4: START does nothing while the car drives, and nothing before the first picture. The page says why."""
        program, hand = self.open()
        hand.start()
        wait(lambda: program.start is not None)
        time.sleep(3 * PASS_S)
        self.assertEqual((409, b"It is driving already"), hand.start())
        _, blind = self.open(pictures=False)
        self.assertEqual((409, b"No picture from the car yet"), blind.start())
        self.assertEqual(404, blind.ask("now.jpg")[0])
        time.sleep(3 * PASS_S)
        self.assertEqual(["g"], program.keys)

    def test_tc_phn_5_late_start(self) -> None:
        """TC-PHN-5: a START that hung in the WiFi never starts the car: not after a later STOP, not after some seconds, and not when the window slept."""
        program, hand = self.open()
        seen = hand.state()["t"]
        hand.stop()
        self.assertTrue(wait(lambda: program.keys == [" "]), "the window did not get its key")      # GitHub is so quick that the window had not looked yet when it is held below
        for t in (seen, time.perf_counter() - phone.FRESH_S - 0.1, "nan", "inf", "-inf", "1e999", "", "abc"):
            with self.subTest(t):
                self.assertEqual(409, hand.ask(f"start?{t}", "POST")[0])
        program.held = True
        time.sleep(2 * PASS_S)
        self.assertEqual(200, hand.start()[0])
        time.sleep(phone.KEY_S + 0.1)
        program.held = False
        time.sleep(5 * PASS_S)
        self.assertEqual(200, hand.start()[0])                               # and the next one works again
        self.assertTrue(wait(lambda: program.start is not None))
        self.assertEqual([" ", "g"], program.keys)
        answer = hand.stop()[1].decode()                                     # the moment from which a START counts again: the page does not have to wait for the next state
        self.assertTrue(wait(lambda: program.start is None))
        time.sleep(3 * PASS_S)
        self.assertEqual(200, hand.ask(f"start?{answer}", "POST")[0])

    def test_tc_phn_6_stop_wipes_out_start(self) -> None:
        """TC-PHN-6: START and then STOP before the window has looked: it only gets the STOP. The SPACE of the keyboard does the same."""
        program, hand = self.open()
        program.held = True
        time.sleep(2 * PASS_S)
        hand.start()
        hand.stop()
        program.held = False
        self.assertTrue(wait(lambda: program.keys))
        time.sleep(3 * PASS_S)
        self.assertEqual([" "], program.keys)
        program.held = True
        time.sleep(2 * PASS_S)
        self.assertEqual(200, hand.start()[0])
        self.assertEqual(phone.SPACE, program.page.key(phone.SPACE))
        program.held = False
        time.sleep(3 * PASS_S)
        self.assertEqual([" "], program.keys)

    def test_tc_phn_7_wrong_code(self) -> None:
        """TC-PHN-7: without the right code nobody sees anything and nobody presses anything. Every start of the program has another code."""
        program, hand = self.open()
        for code in ("", "x", hand.code[:-1], hand.code + "a", hand.code.upper(), "%00", "..", "\u05d0".encode().decode("latin-1")):
            for what, method in (("", "GET"), ("now.json", "GET"), ("now.jpg", "GET"), ("stop", "POST"), (f"start?{time.perf_counter()}", "POST")):
                with self.subTest(code=code, what=what):
                    self.assertEqual((404, b""), raw(hand, f"{method} /{code}/{what} HTTP/1.0\r\n\r\n".encode("latin-1")))
        self.assertEqual(404, hand.ask("start?1")[0], "a button must not be pressed by only opening an address")
        self.assertEqual(404, hand.ask("stop")[0])
        self.assertEqual(([], []), (program.keys, program.names()))
        self.assertGreater(len({self.open()[1].code for _ in range(4)} | {hand.code}), 4)

    def test_tc_phn_8_two_phones(self) -> None:
        """TC-PHN-8: two phones look at the same time, both get whole pictures, and the window is not held up."""
        program, hand = self.open()
        got = [[], []]
        end = time.perf_counter() + 2.0

        def look(pictures: list) -> None:
            while time.perf_counter() < end:
                hand.state()
                pictures.append(size(hand.ask("now.jpg")[1]))

        phones = [threading.Thread(target=look, args=(q,)) for q in got]
        before = len(program.took)
        for q in phones:
            q.start()
        for q in phones:
            q.join()
        for pictures in got:
            self.assertGreater(len(pictures), 8)
            self.assertEqual({phone.SIZE}, set(pictures))
        self.assertLess(float(np.median(program.took[before:])), CALL_S)

    def test_tc_phn_9_phone_goes_away(self) -> None:
        """TC-PHN-9: phones that disappear in the middle of a picture leave nothing behind, and the next one is served."""
        program, hand = self.open()
        threads = threading.active_count()
        for k in range(30):
            q = hand.plug()
            q.sendall(f"GET /{hand.code}/now.jpg HTTP/1.0\r\n\r\n".encode())
            if k % 2:
                q.recv(100)
            q.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh", 1, 0))              # gone without a goodbye
            q.close()
        self.assertEqual(200, hand.ask("now.jpg")[0])
        self.assertTrue(wait(lambda: threading.active_count() <= threads), "threads are left over")
        self.assertTrue(program.page.is_alive())

    def test_tc_phn_10_garbage(self) -> None:
        """TC-PHN-10: garbage gets no picture and gives no order. A STOP finds its way also between many connections that say nothing."""
        program, hand = self.open()
        for junk in GARBAGE:
            with self.subTest(junk[:20]):
                self.assertNotEqual(200, raw(hand, junk)[0])
        self.assertEqual([], program.names())
        silent = [hand.plug() for _ in range(3 * phone.MOST)]
        self.addCleanup(lambda: [q.close() for q in silent])
        moment = time.perf_counter()
        self.assertEqual(200, hand.stop()[0])
        self.assertLess(program.orders[0][1] - moment, AT_ONCE_S)
        self.assertLess(threading.active_count(), 2 * phone.MOST)
        self.assertTrue(program.page.is_alive())

    def test_tc_phn_11_listens_at_one_address(self) -> None:
        """TC-PHN-11: the page is only at the address of the laptop in the WiFi of the car. In another WiFi it is nowhere."""
        _, hand = self.open()
        port = int(hand.host.split(":")[1])
        others = {q[4][0] for q in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)} - {"127.0.0.1"}
        for address in others:
            with self.subTest(address), self.assertRaises(OSError):
                socket.create_connection((address, port), 1).close()
        away = PretendProgram(OTHER_WIFI)
        self.addCleanup(setattr, away, "on", False)
        self.assertTrue(wait(lambda: "waits" in away.page.text), away.page.text)
        self.assertIsNone(phone.in_wifi_of(OTHER_WIFI))

    def test_tc_phn_12_wifi_comes_back(self) -> None:
        """TC-PHN-12: the laptop loses the WiFi: the page closes. It comes back: the page is there again with the same code."""
        program, hand = self.open()
        with mock.patch.object(phone, "in_wifi_of", return_value=None):
            self.assertTrue(wait(lambda: "waits" in program.page.text, 3.0), program.page.text)
            self.assertRaises(OSError, hand.ask)
        self.assertTrue(wait(lambda: "http" in program.page.text, 3.0), program.page.text)
        again = Hand(program.page.text)
        self.assertEqual((hand.code, 200), (again.code, again.ask()[0]))


@unittest.skipUnless(os.environ.get("EX4_WINDOW"), "opens the window of the program: only with EX4_WINDOW=1")
@unittest.skipUnless((helpers.PROGRAM / "phone.py").exists(), "the program in race_car/ does not have the page yet")
class WholeProgramTest(unittest.TestCase):
    """The real program with a film as camera and a fake car."""

    def test_tc_phn_13_whole_program(self) -> None:
        """TC-PHN-13: P opens the page. START on the phone gives throttle, STOP ends it at once, with two phones that look all the time. The recording is complete."""
        import sim
        self.assertFalse(helpers.car_program_open(), "a car program is open on this laptop: close it and run the test again")
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        folder, car = Path(temporary.name), helpers.FakeCar()
        self.addCleanup(car.close)
        sim.make_film(folder / "film.mp4", sim.Board(5401, "oval"), 12.0)
        (folder / "program").mkdir()
        program = helpers.Program(folder / "program", folder / "film.mp4", car, helpers.free_port())
        self.addCleanup(program.close)
        self.assertTrue(car.wait_for(helpers.START_S, lambda q: True), program.said())
        self.assertNotIn("PHONE", program.said(), "the page is there without the key P")
        program.press("P")
        self.assertTrue(wait(lambda: "http" in program.said(), 5.0), program.said())
        hand, looking = Hand(program.said()), True

        def look() -> None:
            while looking:
                hand.state()
                hand.ask("now.jpg")
                time.sleep(0.25)

        for _ in range(2):
            threading.Thread(target=look, daemon=True).start()
        time.sleep(1.0)
        self.assertEqual({helpers.STOP}, {q.gas for q in car.heard})
        begin = time.perf_counter()
        self.assertEqual(200, hand.start()[0])
        self.assertTrue(car.wait_for(1.0, lambda q: q.gas > helpers.STOP), "no throttle after START")
        time.sleep(2.0)
        self.assertEqual("WARM-UP", hand.state()["state"])
        moment = time.perf_counter()
        self.assertEqual(200, hand.stop()[0])
        time.sleep(1.0)
        self.assertEqual([], [q for q in car.between(moment + AT_ONCE_S) if q.gas != helpers.STOP])
        self.assertTrue(wait(lambda: len(program.drives()) == 1, 5.0))
        with open(program.drives()[0] / "commands.csv", encoding="utf-8", newline="") as f:
            saved = [(int(q["steer_byte"]), int(q["gas_byte"])) for q in csv.DictReader(f)]
        heard = [(q.steer, q.gas) for q in car.between(begin)]
        place = next((k for k in range(len(heard)) if heard[k:k + len(saved)] == saved), None)
        self.assertTrue(saved and place is not None, "commands.csv is not what the car heard")
        self.assertEqual({(helpers.STOP, helpers.STOP)}, set(heard[place + len(saved):]), "the last commands are missing in commands.csv")
        self.assertTrue(wait(lambda: hand.state()["state"] == "STOPPED"))
        looking = False
        program.press("Q")
        self.assertTrue(program.ended(8.0), "the program is still open")


# =====================================================================
# HELPERS
# =====================================================================


def wait(what, seconds: float = 2.0) -> bool:
    """Waits until what() is true. Returns False when it does not happen in time."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if what():
            return True
        time.sleep(0.005)
    return False


def size(jpeg: bytes) -> tuple[int, int]:
    """Returns width and height of a picture. A cut off one gives an error."""
    if not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("this picture has no end")
    high, wide = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    return wide, high


def raw(hand: Hand, request: bytes) -> tuple[int, bytes]:
    """Sends these bytes. Returns the status (0 = no answer) and what came after the head."""
    with hand.plug() as q:
        answer = b""
        try:
            q.sendall(request)
            q.shutdown(socket.SHUT_WR)
            while piece := q.recv(65536):
                answer += piece
        except OSError:                                             # the page has hung up: also an answer
            pass
    head, _, body = answer.partition(b"\r\n\r\n")
    found = re.match(rb"HTTP/1\.\d (\d+)", head)
    return int(found[1]) if found else 0, body


if __name__ == "__main__":
    unittest.main()
