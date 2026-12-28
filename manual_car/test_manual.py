"""Driving by hand (TC-MAN): manual_car.py. No window opens, and nothing is ever sent to a real car.

Hands turns the keys that are held into steering and throttle. Here it gets its keys and its clock from the test, so nothing waits. The last test plays the whole program without its window:
real threads, a fake car on this laptop, and a camera that always sees the same floor.

Run only this file:  python -m unittest discover -s manual_car -v
"""

import sys
import tempfile
import time
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tests")]
import helpers  # noqa: E402     comes first: from here on race_car.py knows only this laptop and never the real car
import manual_car as mc  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

OFF = helpers.STOP                  # throttle off
LEFT_END, RIGHT_END = 0x00, 0xFF    # the steering byte when the wheels are all the way left, all the way right
LOOK_S = 0.01                       # so often it looks at the keys
PICTURE_S = 0.04                    # and so often a picture comes
AT_ONCE_S = 0.15                    # after SPACE no throttle may come later than this
GEAR = 2                            # the gear after the start

# =====================================================================
# PUBLIC
# =====================================================================


class KeysTest(unittest.TestCase):
    """From the keys to steering and throttle."""

    def test_tc_man_1_nothing_held(self) -> None:
        """TC-MAN-1: nobody holds a key: no throttle and straight wheels. When the program stops, five commands say so."""
        you = Driver()
        you.hold(1.0)
        self.assertEqual(OFF, you.hands.gas)
        self.assertAlmostEqual(OFF, you.hands.steer, delta=8)
        you.hands.stop()
        self.assertEqual([(OFF, OFF)] * 5, you.told())

    def test_tc_man_2_only_while_held(self) -> None:
        """TC-MAN-2: forwards and backwards only as long as the key is held. The first look at the keys after it was let go switches the throttle off. Both keys together: nothing."""
        you = Driver()
        for key, drives in ((mc.UP, lambda gas: gas > 0x88), (mc.DOWN, lambda gas: gas < 0x78)):
            you.hold(0.5, key)
            self.assertTrue(drives(you.hands.gas), f"throttle {you.hands.gas:#x}")
            you.hold(LOOK_S)
            self.assertEqual(OFF, you.hands.gas)
        you.hold(0.5, mc.UP, mc.DOWN)
        self.assertEqual(OFF, you.hands.gas)

    def test_tc_man_3_smooth_steering(self) -> None:
        """TC-MAN-3: a short tap turns the wheels only a little. After 0.3 s they are all the way over there, and 0.12 s after the key was let go they are straight again."""
        for key, end in ((mc.LEFT, LEFT_END), (mc.RIGHT, RIGHT_END)):
            with self.subTest(end):
                you = Driver()
                you.hold(LOOK_S, mc.UP)
                straight = you.hands.steer
                you.hold(0.05, mc.UP, key)
                self.assertLess(0, abs(you.hands.steer - straight))
                self.assertLess(abs(you.hands.steer - straight), 40)
                you.hold(mc.OUT_S - 0.05, mc.UP, key)
                self.assertEqual(end, you.hands.steer)
                you.hold(mc.IN_S + LOOK_S, mc.UP)
                self.assertAlmostEqual(straight, you.hands.steer, delta=1)

    def test_tc_man_4_space(self) -> None:
        """TC-MAN-4: SPACE stops, also while the key for driving is still held. The car stays where it is until that key was let go once."""
        you = Driver()
        you.hold(0.5, mc.UP)
        you.hold(LOOK_S, mc.UP, mc.SPACE)
        self.assertEqual((OFF, 1), (you.hands.gas, you.hands.stops))
        you.hold(1.0, mc.UP)
        self.assertEqual(OFF, you.hands.gas, "it drives on although nobody pressed the key anew")
        you.hold(LOOK_S)
        you.hold(LOOK_S, mc.UP)
        self.assertGreater(you.hands.gas, 0x88)
        self.assertEqual(1, you.hands.stops)

    def test_tc_man_5_another_window(self) -> None:
        """TC-MAN-5: another window lies in front: no key counts there, the car stops at the next look."""
        you = Driver()
        you.hold(0.5, mc.UP)
        you.hold(LOOK_S, mc.UP, front=False)
        self.assertEqual(OFF, you.hands.gas)
        you.hold(LOOK_S, (0x35,), front=False)
        self.assertEqual(GEAR, you.hands.gear)

    def test_tc_man_6_gears(self) -> None:
        """TC-MAN-6: the keys 1 to 6 choose the gear, above the letters and in the number block. Every gear gives more throttle than the one before, the last one all there is. Backwards it is never more than 0x5C."""
        for row in (0x30, 0x60):
            you, forwards = Driver(), []
            for gear in range(1, len(mc.GEARS) + 1):
                you.hold(LOOK_S, (row + gear,))
                self.assertEqual(gear, you.hands.gear)
                you.hold(LOOK_S, mc.DOWN)
                self.assertGreaterEqual(you.hands.gas, helpers.MOST_BACK)
                you.hold(LOOK_S, mc.UP)
                forwards.append(you.hands.gas)
            self.assertEqual(sorted(set(forwards)), forwards)
            self.assertEqual(0xFF, forwards[-1])


class HelpTest(unittest.TestCase):
    """What the program does by itself, so the car is easy to drive."""

    def test_tc_man_7_speed_of_the_gear(self) -> None:
        """TC-MAN-7: a car that is faster than its gear gets less throttle, a slower one more, and one that does not move at all more and more until it rolls."""
        began = Driver().hold(LOOK_S, mc.UP).hands.gas
        want = mc.GEARS[GEAR - 1]
        gas = {speed: Driver().drive(4.0, speed).hands.gas for speed in (1.3 * want, want, 0.75 * want, 0.0)}
        self.assertLess(gas[1.3 * want], began)
        self.assertAlmostEqual(began, gas[want], delta=1)
        self.assertGreater(gas[0.75 * want], began)
        self.assertGreater(gas[0.0], began + 20)
        self.assertLessEqual(gas[0.0], began + mc.KICK)

    def test_tc_man_8_straight(self) -> None:
        """TC-MAN-8: a car that pulls to the left although nobody steers: after a while straight is a little to the right for it. And the other way round."""
        straight = Driver().hold(LOOK_S, mc.UP).hands.steer
        self.assertGreater(Driver().drive(4.0, 30.0, bend=0.02).hands.steer, straight + 3)
        self.assertLess(Driver().drive(4.0, 30.0, bend=-0.02).hands.steer, straight - 3)

    def test_tc_man_9_fast_car(self) -> None:
        """TC-MAN-9: a slow car may turn as sharply as it can. A fast one less, so its tyres hold."""
        for key, full in ((mc.LEFT, mc.FULL[0]), (mc.RIGHT, mc.FULL[1])):
            for speed in (30.0, 70.0, 95.0):
                with self.subTest(f"{speed:.0f} cm/s, sharpest bend {full}"):
                    you = Driver()
                    you.hands.v = speed
                    you.hold(1.0, mc.UP, key)
                    bend = abs(you.hands.wheel) * full
                    self.assertLessEqual(bend * speed ** 2, 1.01 * mc.GRIP)
                    if full * speed ** 2 < mc.GRIP:
                        self.assertAlmostEqual(full, bend)


class SafeTest(unittest.TestCase):
    """The car must stop, whatever happens."""

    def test_tc_man_10_mistake_in_the_program(self) -> None:
        """TC-MAN-10: the program itself makes a mistake in the middle of a drive: the last commands are those that stop the car, and the mistake is not lost."""
        you = Driver()
        you.hold(0.5, mc.UP)
        you.hands.send(you.hands.steer, you.hands.gas)
        you.keys.held = mock.Mock(side_effect=RuntimeError("broken"))
        you.hands.run()
        self.assertEqual("RuntimeError: broken", you.hands.error)
        self.assertGreater(you.told()[0][1], 0x88)
        self.assertEqual([(OFF, OFF)] * 5, you.told()[1:])

    def test_tc_man_11_whole_program(self) -> None:
        """TC-MAN-11: the program from the start to its end, only its window is played. The key is held: the car drives. SPACE: it stops at once, and the drive is saved with its films and tables. Q: the end.
        Every command that the car hears is a right one."""
        seen = play()
        self.assertTrue(all(helpers.is_right(q.packet) for q in seen.car.heard), "a command with a mistake")
        before, driving, after = seen.car.between(0.0, seen.up), seen.car.between(seen.up, seen.space), seen.car.between(seen.space + AT_ONCE_S)
        self.assertEqual({OFF}, {q.gas for q in before + after})
        self.assertGreater(max(q.gas for q in driving), 0x88)
        self.assertEqual({"original.mp4", "overlay.mp4", "drive.csv", "commands.csv", "about.txt"}, seen.files)
        self.assertRegex(seen.said, r"^MANUAL: 0\.0 LAPS in \d+ s\. Saved: Drives\\Drive_\w+\.zip$")


# =====================================================================
# HELPERS
# =====================================================================


class Held:
    """Takes the place of the keyboard."""

    def __init__(self) -> None:
        """Nobody touches it."""
        self.codes, self.window = set(), True

    def front(self) -> bool:
        """Is the window of the program in front?"""
        return self.window

    def held(self, codes: tuple) -> bool:
        """Is one of these keys held?"""
        return not self.codes.isdisjoint(codes)


class Driver:
    """The real Hands, without their thread. The test holds the keys, moves the clock on and keeps what would be sent."""

    def __init__(self) -> None:
        """The car stands, no key is held."""
        self.keys, self.now, self.packets = Held(), 100.0, []
        with mock.patch.object(mc.Hands, "start"):
            self.hands = mc.Hands(self.keys)
        self.hands.sock.close()
        self.hands.sock = SimpleNamespace(sendto=lambda packet, _: self.packets.append(packet))

    def hold(self, seconds: float, *keys: tuple, front: bool = True) -> "Driver":
        """Holds exactly these keys for so long. Returns itself."""
        self.keys.codes, self.keys.window = {code for key in keys for code in key}, front
        for _ in range(round(seconds / LOOK_S)):
            self.now += LOOK_S
            self.hands.think(self.now, LOOK_S)
        return self

    def drive(self, seconds: float, speed: float, bend: float = 0.0) -> "Driver":
        """Holds the key for driving, and the floor says: so fast (cm/s) and in this bend (1/cm, + = to the left). Returns itself."""
        for _ in range(round(seconds / PICTURE_S)):
            self.hold(PICTURE_S, mc.UP)
            way = speed * PICTURE_S
            self.hands.saw(self.now, way, bend * way, PICTURE_S)
        return self

    def told(self) -> list[tuple[int, int]]:
        """Returns steering and throttle of everything that was sent."""
        return [(packet[helpers.STEER], packet[helpers.GAS]) for packet in self.packets]


class Floor:
    """Takes the place of the camera: 25 pictures a second, always the same floor, so the car seems to stand."""

    def __init__(self) -> None:
        """Some paper with a pattern on it."""
        self.begin, self.on, self.ended = time.perf_counter(), True, False
        self.img = np.repeat(np.random.default_rng(1).integers(90, 200, (360, 640, 1), np.uint8), 3, axis=2)

    @property
    def n(self) -> int:
        """Returns the number of the newest picture."""
        return 1 + int((time.perf_counter() - self.begin) / PICTURE_S)

    @property
    def t(self) -> float:
        """Returns when it came."""
        return self.begin + (self.n - 1) * PICTURE_S


def play() -> SimpleNamespace:
    """Runs main() with a played window: the key UP is held for a second, then SPACE, then Q. Returns the fake car, when the keys were pressed, the files of the drive and what the program said."""
    seen = SimpleNamespace(car=helpers.FakeCar(), up=float("inf"), space=float("inf"), files=set(), said="")
    memory, begin = shared_memory.SharedMemory(create=True, size=256), time.perf_counter()

    def key(_: int) -> int:
        """Takes the place of cv2.waitKey, and holds the keys for the program."""
        now = time.perf_counter()
        if now - begin > 0.5 and seen.up > now:
            seen.up = now
            memory.buf[mc.UP[0]] = 1
        if now - seen.up > 1.0 and seen.space > now:
            seen.space = now
            memory.buf[mc.SPACE[0]] = 1
        return ord("q") if now - seen.space > 1.0 else 255

    arguments = [sys.argv[0], "no camera", *map(str, seen.car.address), memory.name]
    nothing = dict(on_screen=lambda: None, first_in_line=lambda *_: None, only_one=lambda: None, told_to_close=lambda _: False, when_black_window_closes=lambda _: None)
    try:
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys, "argv", arguments), mock.patch("builtins.print") as said, \
                mock.patch.multiple(mc.rc, CAR=seen.car.address, HERE=Path(folder), Camera=lambda *_: Floor(), Doctor=lambda _: SimpleNamespace(text=("NO PICTURE", ""), on=True), **nothing), \
                mock.patch.multiple(mc.cv2, waitKey=key, imshow=lambda *_: None, getWindowProperty=lambda *_: 1.0, destroyAllWindows=lambda: None):
            mc.main()
            seen.files = {q.name for q in Path(folder).glob("Drives/*/*")}
            seen.said = " ".join(str(q.args[0]) for q in said.call_args_list)
    finally:
        memory.close()
        memory.unlink()
        time.sleep(0.1)
        seen.car.close()
    return seen


if __name__ == "__main__":
    unittest.main()
