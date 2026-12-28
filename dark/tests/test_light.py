"""Light Test against a made-up car (TC-DRK-1 to TC-DRK-11, TC-DRK-19 and TC-DRK-20). Nothing here ever talks to a real car: the only address is 127.0.0.1, this laptop itself.

Run only this file:  python -m unittest discover -s dark/tests -p test_light.py -v
"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import fake_car  # noqa: E402
import light_test  # noqa: E402

NOTHING, OFF = b"\x00\x00", 0x80
HIDDEN = HERE.parents[1] / "tests" / "hidden_run.py"            # opens a window on a desktop that nobody sees


def try_it(bit=None, seed=1, **more):
    """One whole Light Test in made-up time. Returns the finder and the made-up car"""
    finder, car = light_test.Finder(), fake_car.FakeCar(bit, seed=seed, **more)
    fake_car.run(finder, light_test.packet, car)
    return finder, car


class Commands(unittest.TestCase):
    """What the car is told"""

    def test_tc_drk_1_never_gas_never_a_turn(self):
        """TC-DRK-1: whatever bit is tried, the wheels stay straight and the throttle stays off; the check byte is right, and never more than one unknown bit is on."""
        seen = set()
        for bit in (None, *range(16)):
            p = light_test.packet(bit)
            self.assertTrue(fake_car.is_right(p), p.hex(" "))
            self.assertEqual((p[9], p[10], p[11]), (OFF, OFF, OFF))
            seen.add(p[12:14])
        self.assertEqual(len(seen), 17)                         # 00 00 and 16 different ones
        self.assertEqual(light_test.packet().hex(), "ca47d50000000000668080800000" + "80" + "99")      # the same as "stop" of the race program
        self.assertEqual(light_test.packet(11)[14], 0x80 ^ 0x08)                                       # the unknown bytes count in the check byte
        with self.assertRaises(ValueError):
            light_test.packet(16)

    def test_tc_drk_2_every_bit_gets_its_two_seconds(self):
        """TC-DRK-2: each of the 16 bits is on for 2 seconds, and before and after it 00 00 is sent for at least 1.5 seconds."""
        finder, car, on = light_test.Finder(), fake_car.FakeCar(None), []
        fake_car.run(finder, light_test.packet, car, every=lambda t, f, bit: on.append(bit))
        self.assertEqual(car.wrong, [])
        runs = [[on[0], 0]]
        for q in on:
            if q != runs[-1][0]:
                runs.append([q, 0])
            runs[-1][1] += 1
        self.assertEqual([q for q, _ in runs if q is not None], list(range(16)))
        for bit, n in runs[1:-1]:
            self.assertTrue(1.9 < n / 29 < 2.1 if bit is not None else n / 29 > 1.5, (bit, n / 29))
        self.assertIsNone(runs[-1][0])


class Finding(unittest.TestCase):
    """Which bit is it?"""

    def test_tc_drk_3_finds_the_light(self):
        """TC-DRK-3: the bit that switches the light is named, and only this one: in a dark room, with a calm hand, whichever bit it is, blue or white light, also when the bit switches a light off."""
        for bit, more in ((0, {}), (11, {}), (15, dict(colour=(1, 1, 1))), (6, dict(kind="dark"))):
            with self.subTest(bit=bit, **more):
                finder, _ = try_it(bit, seed=bit + 1, **more)
                self.assertEqual(finder.found(), [bit], finder.report())
                self.assertEqual(finder.verdict(bit), "LIGHT")
                self.assertTrue(finder.where(bit).startswith("DARKER" if more.get("kind") == "dark" else "BRIGHTER"), finder.where(bit))
                self.assertIn("blue" if "colour" not in more else "all colours", finder.where(bit))

    def test_tc_drk_4_knows_a_push_button(self):
        """TC-DRK-4: a bit that works like a push button (once = on, once more = off) is found too and called BUTTON."""
        finder, _ = try_it(9, kind="button")
        self.assertEqual((finder.found(), finder.verdict(9)), ([9], "BUTTON"), finder.report())

    def test_tc_drk_5_knows_a_blinking_light(self):
        """TC-DRK-5: a light that blinks is found and called BLINKS."""
        finder, _ = try_it(4, kind="blinks")
        self.assertEqual((finder.found(), finder.verdict(4)), ([4], "BLINKS"), finder.report())

    def test_tc_drk_6_names_nothing_that_is_not_there(self):
        """TC-DRK-6: when no bit does anything, no bit is named, not even with a restless hand, or when the laptop's own window lights the wall and changes with every step. And the text says so."""
        for seed, more in ((1, dict(shake=0.0)), (2, dict(shake=3.0)), (3, dict(kind="screen"))):
            with self.subTest(**more):
                finder, _ = try_it(None, seed=seed, **more)
                self.assertEqual(finder.found(), [], finder.report())
                self.assertIn("NO BIT CHANGED THE LIGHT", finder.report()[0])

    def test_tc_drk_20_a_restless_hand_is_no_motor(self):
        """TC-DRK-20: the hand shakes so much that the picture moves again and again, whatever is on. No bit is called a motor because of that, and the text asks to lay the car down. A motor is only: twice at once after the bit went on, and not with three bits. Or the user saw it."""
        finder, _ = try_it(None, seed=2, shake=3.5)
        words = "\n".join(finder.report())
        self.assertNotIn("NEVER USE", words)
        self.assertIn("RESTLESS", words)
        for late_s, bits, key, verdict in ((0.3, (5,), "", "MOVES"), (1.2, (5,), "", "NOT SURE"), (0.3, (5, 7, 9), "", "NOT SURE"), (1.2, (5, 7, 9), "W", "MOVES")):
            with self.subTest(late_s=late_s, bits=bits, key=key):                               # the picture moves so long after one of these bits went on
                finder = light_test.Finder()
                finder.moving = lambda f=finder, s=late_s, b=bits: f.state == "ON" and f.bit in b and f.t_img - f.since > s
                fake_car.run(finder, light_test.packet, fake_car.FakeCar(None, shake=0.0), every=lambda t, f, bit, k=key: f.press(k) if k and bit == 5 else None)
                self.assertEqual(finder.verdict(5), verdict)

    def test_tc_drk_19_the_result_stays_on_the_screen(self):
        """TC-DRK-19: at the end the window asks to switch the car off. Then no picture comes any more, but the result must stay on the screen. At the start "NO PICTURE" is shown instead."""
        finder, car = try_it(11)
        camera = SimpleNamespace(img=car.picture(2000.0), t=2000.0)
        self.assertEqual(finder.state, "END")
        same = [np.array_equal(light_test.draw(q, camera, "", 2000.0), light_test.draw(q, camera, "", 2060.0)) for q in (finder, light_test.Finder())]
        self.assertEqual(same, [True, False])


class Safety(unittest.TestCase):
    """What it does when something goes wrong"""

    def test_tc_drk_7_a_motor_is_switched_off_at_once(self):
        """TC-DRK-7: the picture starts to move while a bit is on: 00 00 within 0.7 seconds, after the second time this bit is never tried again, and the text says never to use it."""
        finder, car, on = light_test.Finder(), fake_car.FakeCar(5, kind="motor"), []
        fake_car.run(finder, light_test.packet, car, every=lambda t, f, bit: on.append(bit))
        self.assertLess(on.count(5) / 29, 2 * 0.7)
        self.assertEqual(finder.verdict(5), "MOVES")
        self.assertTrue(any(q.startswith("NEVER USE byte 12 = 20") for q in finder.report()), finder.report())
        self.assertEqual(finder.found(), [])

    def test_tc_drk_8_no_picture_no_bit(self):
        """TC-DRK-8: when no pictures come, 00 00 is sent after 0.45 seconds. A bit with which they stop every time is left out after the third time, all others are still tried."""
        finder, car, blind = light_test.Finder(), fake_car.FakeCar(5, kind="lost"), []
        fake_car.run(finder, light_test.packet, car, every=lambda t, f, bit: blind.append((bit, t - f.t_img)))
        self.assertEqual([q for q in blind if q[0] is not None and q[1] > light_test.OLD_S], [])
        self.assertEqual(finder.verdict(5), "NO PICTURE")
        self.assertEqual({q["bit"] for q in finder.tried} - {None}, set(range(16)) - {5})

    def test_tc_drk_9_a_program_that_hangs(self):
        """TC-DRK-9: when nobody asks for the bit any more, because the program hangs, the sender goes back to 00 00 by itself within 0.4 seconds."""
        car = fake_car.FakeCar(None)
        ear = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ear.bind(("127.0.0.1", 0))
        ear.settimeout(1.0)
        radio = light_test.Radio(ear.getsockname())
        try:
            radio.hold(11)
            t, last = time.perf_counter(), 0.0
            while time.perf_counter() - t < 1.0:
                p = ear.recvfrom(64)[0]
                car.hear(p, 0.0)
                if p[12:14] != NOTHING:
                    last = time.perf_counter() - t
            self.assertEqual(car.wrong, [])
            self.assertTrue(0.0 < last < 0.45, last)
        finally:
            radio.off()
            radio.sock.close()
            ear.close()


@unittest.skipUnless(sys.platform == "win32" and HIDDEN.exists(), "needs Windows and tests/hidden_run.py of the project")
class WholeProgram(unittest.TestCase):
    """The real program with its window, on a desktop that nobody sees, with a made-up car on this laptop"""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="light_test_"))
        shutil.copyfile(HERE.parent / "light_test.py", self.folder / "light_test.py")            # so its results do not land in the project
        self.memory = shared_memory.SharedMemory(create=True, size=16 + 360 * 640 * 3)
        self.car = fake_car.Ear(fake_car.FakeCar(11), self.memory)
        self.hand, self.door = self.free_port(), self.free_port()
        self.output = open(self.folder / "output.txt", "w+", encoding="utf-8")
        self.program = subprocess.Popen([sys.executable, str(HIDDEN), str(self.hand), light_test.TITLE, str(self.folder / "light_test.py"), "shm:" + self.memory.name, "127.0.0.1", str(self.car.port)],
                                        stdin=subprocess.DEVNULL, stdout=self.output, stderr=self.output, creationflags=subprocess.CREATE_NO_WINDOW, env=dict(os.environ, CAR_DOOR=str(self.door)))
        self.wait(lambda: len(self.car.log) > 40, 40)           # it is there and sends

    def tearDown(self):
        if self.program.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.program.pid)], capture_output=True, check=False)
            self.program.wait(5)
        self.car.close()
        self.output.close()
        time.sleep(0.2)
        self.memory.close()
        self.memory.unlink()
        shutil.rmtree(self.folder, ignore_errors=True)

    @staticmethod
    def free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def wait(self, what, seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if what():
                return True
            time.sleep(0.02)
        self.fail("did not happen in %d seconds. The program said: %s" % (seconds, (self.folder / "output.txt").read_text(encoding="utf-8", errors="replace")))

    def tell(self, port, words):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(words, ("127.0.0.1", port))

    def bits(self):
        return [p[12:14] for _, p in list(self.car.log)]

    def ends_with_nothing(self):
        """The program is closed, and the last thing the car heard was 00 00, at least eight times"""
        self.wait(lambda: self.program.poll() is not None, 15)
        time.sleep(0.1)
        self.assertEqual(self.car.car.wrong, [])
        self.assertEqual(self.bits()[-8:], [NOTHING] * 8)

    def test_tc_drk_10_the_whole_program(self):
        """TC-DRK-10: before the key only 00 00 is sent. After SPACE it finds the bit of the made-up car, writes it into result.txt with the whole command, and ends with 00 00."""
        self.assertEqual(set(self.bits()), {NOTHING})
        self.tell(self.hand, b"key space")
        self.wait(lambda: list(self.folder.glob("Results/*/result.txt")), 240)
        words = next(self.folder.glob("Results/*/result.txt")).read_text(encoding="utf-8")
        self.assertIn("FOUND: byte 13 = 08", words)
        self.assertIn(light_test.packet(11).hex(" "), words)
        self.assertEqual(words.count("FOUND"), 1)
        self.assertGreater(min(Counter(self.bits())[light_test.packet(b)[12:14]] for b in range(16)), 15)      # every bit was really sent
        for name in ("before_and_on.png", "film.mp4", "every_picture.csv"):
            self.assertTrue(next(self.folder.glob("Results/*/" + name), None), name)
        self.tell(self.hand, b"key q")
        self.ends_with_nothing()

    def test_tc_drk_11_every_way_out_ends_with_nothing_on(self):
        """TC-DRK-11: SPACE switches the bit off at once. The X of the window and another car program that wants the car do too, and close it."""
        for way in ("space", "x", "another program"):
            with self.subTest(way):
                self.tell(self.hand, b"key space")
                n = len(self.car.log)
                self.wait(lambda: any(q != NOTHING for q in self.bits()[n:]), 20)
                t = time.perf_counter()
                self.tell(*((self.hand, b"key space") if way == "space" else (self.hand, b"x") if way == "x" else (self.door, b"close")))
                if way == "space":
                    time.sleep(1.5)
                else:
                    self.ends_with_nothing()
                late = [q - t for q, p in list(self.car.log) if p[12:14] != NOTHING]
                self.assertLess(max(late), 0.4)
            if way == "x":                                      # it is closed now: once more for the last way
                self.tearDown()
                self.setUp()


if __name__ == "__main__":
    unittest.main()
