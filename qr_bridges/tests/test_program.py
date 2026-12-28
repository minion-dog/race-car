"""The whole program (TC-QRB-19 to TC-QRB-23, 26 and 27): bridges.py with its real threads, in real time. No window opens, and nothing is ever sent to a real car.

The window and the keyboard are played. The commands go to a fake car on this laptop; it moves as they say, and the program gets drawn pictures of what its camera would see then (demo.py).
SIMULATION: nothing here is a result of the real car."""
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "tests"), str(HERE)]
import helpers  # noqa: E402     comes first: from here on race_car.py knows only this laptop and never the real car
import world  # noqa: E402,F401     from here on the files of the program are found
import bridges  # noqa: E402
import card  # noqa: E402
import demo  # noqa: E402

OFF = helpers.STOP
LATE_S = 0.25                       # so much later than it should be a command may arrive: this laptop is busy while the tests run


class ProgramTest(unittest.TestCase):
    """From the key to the car"""

    def test_tc_qrb_19_from_g_to_space(self) -> None:
        """TC-QRB-19: before G no throttle. G: it drives to the card and reads it. SPACE: the throttle is off at once, and the drive is saved with its films and tables. Every command is a right one, the last ones are "off"."""
        seen = play({"g": ready, " ": lambda q: seen_card(q) or q > 25.0})
        self.assertTrue(all(helpers.is_right(q.packet) for q in seen.car.heard), "a command with a mistake")
        self.assertEqual({OFF}, {q.gas for q in seen.car.between(0.0, seen.at["g"])})
        self.assertGreater(max(q.gas for q in seen.car.between(seen.at["g"], seen.at[" "])), 0x88)
        self.assertEqual({OFF}, {q.gas for q in seen.car.between(seen.at[" "] + LATE_S)})
        self.assertIn("(1)", seen.said)
        self.assertRegex(seen.said, r"BRIDGES: STOPPED: YOU STOPPED IT\. 1 card in \d+ s\. Saved: Drives\\Drive_\w+\.zip")
        self.assertEqual({"original.mp4", "overlay.mp4", "drive.csv", "commands.csv", "about.txt"}, seen.files)
        self.assertGreater(seen.world.nearest, 5.0)

    def test_tc_qrb_20_camera_dies(self) -> None:
        """TC-QRB-20: in the middle of a drive no more pictures come: the fake car hears throttle for 0.45 seconds at the most, then "off", and it stays off although nobody pressed a key."""
        seen = play({"g": ready, "blind": 2.5, "q": 5.0})
        self.assertGreater(max(q.gas for q in seen.car.between(seen.at["g"], seen.at["blind"])), 0x88)
        self.assertEqual({OFF}, {q.gas for q in seen.car.between(seen.at["blind"] + 0.45 + LATE_S)})
        self.assertGreater(len(seen.car.between(seen.at["blind"] + 1.0)), 50, "it must go on telling the car to stand")
        self.assertIn("NO PICTURE FROM THE CAR", seen.said)

    def test_tc_qrb_21_g_without_a_picture(self) -> None:
        """TC-QRB-21: there never was a picture: G does nothing, no throttle at all."""
        seen = play({"blind": 0.0, "g": 1.0, "q": 2.0})
        self.assertGreater(len(seen.car.heard), 20)
        self.assertEqual({OFF}, {q.gas for q in seen.car.heard})
        self.assertEqual(set(), seen.files)

    def test_tc_qrb_22_mistake_in_the_program(self) -> None:
        """TC-QRB-22: every look at a picture goes wrong: the car stops, and the window and the black window say which mistake it was."""
        seen = play({"g": ready, "break": 2.5, "q": 4.0})
        self.assertGreater(max(q.gas for q in seen.car.between(seen.at["g"], seen.at["break"])), 0x88)
        self.assertEqual({OFF}, {q.gas for q in seen.car.between(seen.at["break"] + 0.45 + 2 * LATE_S)})
        self.assertIn("ERROR RuntimeError: broken", seen.said)

    def test_tc_qrb_26_window_hangs(self) -> None:
        """TC-QRB-26: the window does not answer any more, for example because somebody drags it with the mouse: SPACE would not work now. After 2 seconds the car stops by itself."""
        seen = play({"g": ready, "hang": 2.5, "q": 5.0})
        self.assertGreater(max(q.gas for q in seen.car.between(seen.at["g"], seen.at["hang"])), 0x88)
        self.assertEqual({OFF}, {q.gas for q in seen.car.between(seen.at["hang"] + bridges.HANGS + LATE_S)})
        self.assertIn("WINDOW DID NOT ANSWER", seen.said)

    def test_tc_qrb_27_without_the_car(self) -> None:
        """TC-QRB-27: demo.py, the program in a drawn room: it drives and reads a card. The commands go to this laptop only, never to the address of the car, and the window says that it is a simulation."""
        seen = play({"g": ready, " ": lambda q: seen_card(q) or q > 30.0}, demo.main)
        self.assertEqual("127.0.0.1", seen.address[0])
        self.assertEqual({"QR Bridges SIMULATION"}, seen.titles)
        self.assertRegex(seen.said, r"BRIDGES: STOPPED: YOU STOPPED IT\. 1 card in")
        self.assertEqual([], seen.car.heard)

    def test_tc_qrb_23_window(self) -> None:
        """TC-QRB-23: the window can be drawn in every state, also before the first card, and its size never changes. On the map every card has its number, or a question mark as long as nobody has read it."""
        p = bridges.pl.Pilot()
        driver = SimpleNamespace(pilot=p, error=None, trail=[])
        seen = [(bridges.pl.finder.Seen(50.0, 0.1, 0.0, np.array([(300.0, 100), (400, 100), (400, 200), (300, 200)]), 0.9), q) for q in (None, card.Bridge(1, 2, "LEFT", False))]
        for sign in ("", *card.WAYS):
            for numbers in ((), (None,), (2,), (None, 2)):
                p.sign, p.spots, driver.trail = sign, [bridges.pl.Spot(50, 80 * i, math.pi - i, 0.0) for i in range(len(numbers))], [(0.0, 0.0), (10.0, 5.0)] * len(numbers)
                for q, q.number in zip(p.spots, numbers):
                    q.n = 9
                shown = bridges.window(np.zeros((360, 640, 3), np.uint8), seen, driver, 1.0, None, "")
                self.assertEqual((720, 1440, 3), shown.shape)
                words = (shown[bridges.rc.BAR:, int(640 * bridges.rc.ZOOM):] == bridges.rc.YELLOW).all(2).sum()      # only the numbers on the map have this colour there
                self.assertGreaterEqual(words, 40 * len(numbers), f"cards {numbers}: a card without its number or question mark")


# =====================================================================
# HELPERS
# =====================================================================

PLAY = SimpleNamespace(driver=None)


def seen_card(_: float) -> bool:
    """Has the program read a card?"""
    return bool(PLAY.driver and PLAY.driver.pilot.path)


def ready(q: float) -> bool:
    """The moment for G: there is a fresh picture. A busy laptop needs some time until the first one"""
    d = PLAY.driver
    return q > 20.0 or q > 1.0 and d is not None and d.shown is not None and time.perf_counter() - d.camera.t < 0.1


def play(plan: dict, program=None) -> SimpleNamespace:
    """Runs main() with a played window, one card stands 75 cm in front of the car. plan: key or happening -> so many seconds after the one before it, or a function that says when. program: another main(), with its own camera and car.
    Returns the fake car, when things happened, the files of the drive and what the program said"""
    car = helpers.FakeCar()
    room = demo.World(lambda: (car.heard[-1].steer, car.heard[-1].gas) if car.heard else (OFF, OFF), [(card.Bridge(1, 2, "LEFT", False), 75, 0, math.pi)], (0.0, 0.0, 0.0), 1)
    seen, begin, left = SimpleNamespace(car=car, world=room, at={}, files=set(), said="", address=None, titles=set()), time.perf_counter(), dict(plan)

    def broken(*_) -> None:
        raise RuntimeError("broken")

    def key(_: int) -> int:
        """Takes the place of cv2.waitKey"""
        now, seen.address = time.perf_counter(), bridges.rc.CAR
        if not left:
            return ord("q") if now - max(seen.at.values()) > 1.0 else 255
        (what, when), gone = next(iter(left.items())), now - max(seen.at.values(), default=begin)
        if when(gone) if callable(when) else gone > when:
            seen.at[what] = now
            del left[what]
            if what == "blind":
                seen.world.blind = True
            elif what == "hang":
                time.sleep(bridges.HANGS + 2.0)
            elif what == "break":
                PLAY.driver.eyes.look = broken
            else:
                return ord(what)
        return 255

    class Driver(bridges.Driver):
        def __init__(self, *more) -> None:
            super().__init__(*more)
            PLAY.driver = self

    def camera(*_) -> demo.World:
        seen.world.start()
        return seen.world

    PLAY.driver = None
    nothing = dict(on_screen=lambda: None, first_in_line=lambda *_: None, only_one=mock.Mock(side_effect=AssertionError("the door belongs to the real car")), when_black_window_closes=lambda _: None)
    try:
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print") as said, mock.patch.object(bridges, "Driver", Driver), \
                mock.patch.multiple(bridges.rc, CAR=car.address, HERE=Path(folder), Camera=camera, Doctor=lambda _: SimpleNamespace(text=("NO PICTURE", ""), on=True), **nothing), \
                mock.patch.multiple(bridges, TITLE=bridges.TITLE, KEYS=bridges.KEYS), mock.patch.object(bridges.rc, "TITLE", bridges.TITLE), \
                mock.patch.multiple(bridges.cv2, waitKey=key, imshow=lambda title, _: seen.titles.add(title), getWindowProperty=lambda *_: 1.0, destroyAllWindows=lambda: None):
            (program or bridges.main)()
            seen.files = {q.name for q in Path(folder).glob("Drives/*/*")}
            seen.said = " ".join(str(q.args[0]) for q in said.call_args_list)
    finally:
        seen.world.on = False
        time.sleep(0.1)
        car.close()
    return seen


if __name__ == "__main__":
    unittest.main()
