"""The racing-game look of the window (TC-LOK): race_car/look.py with hud.py, hud_art.py and ui.py, and the class Page of race_car.py that uses it. No window opens here: the tests only look at the pictures that would stand in it.

The look is an extra. The start file "... new look.bat" switches it on with RACE_LOOK=1. The driving part runs in another process and knows nothing of it, and when something goes wrong in it the plain window of the race goes on.

Run only this file:  python -m unittest discover -s tests -p test_look.py -v
"""

import os
import pathlib
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from helpers import STOP, race_car

import look

# =====================================================================
# CONSTANTS
# =====================================================================

WINDOW = 720, 1280, 3               # height, width, colours
FILM = {"with the new look": (640, 360), "without it": (race_car.WIDE // 2, race_car.HIGH // 2)}            # width and height of overlay.mp4
PICTURE = np.full((360, 640, 3), 90, np.uint8)                      # what the camera sees: grey
MARKS = [(320.0, 300.0), (322.0, 240.0)], [np.array([(100, 350), (110, 350), (200, 200), (195, 200)], np.int16)]      # two dashes and the edge of a line in it
ANGLE = np.linspace(0, 2 * np.pi, 80, endpoint=False)
MIDDLE = np.stack([60 * np.cos(ANGLE), 40 * np.sin(ANGLE)], 1).astype(np.float32)                           # a road, seen from above (cm)
ROAD = MIDDLE, np.column_stack([MIDDLE, np.full(len(ANGLE), 50.0)]).astype(np.float32), (60.0, 0.0, 1.5), True, [MIDDLE * 1.1, MIDDLE * 0.9], []      # middle, planned path with its speeds, car, closed, edges, old pieces
NOTHING = None, None, None, False, [], []                           # no road is known yet
FREE = slice(330, 690), slice(400, 900)                             # rows and columns of the window where the road lies before the car
WORDS = sorted(race_car.WORDS) + ["TEST 1 left", "TEST DONE", "STOP"]                                       # what the driving part can say. TC-LOK-1 draws all of them
INFO = dict(v=52.0, gear=3, plan_s=4.6, known=True, roads=1, laps=3.4)
HEAD = "RACE 41.0 s left   3.4 laps", race_car.GREEN, (("SPEED 3 of 6", race_car.YELLOW),), ""

# =====================================================================
# PUBLIC
# =====================================================================


class PageTest(unittest.TestCase):
    """Every page of the new look."""

    def test_tc_lok_1_every_word(self) -> None:
        """TC-LOK-1: whatever the driving part says, the new look has a page for it, 1280 x 720. Also when nothing of the road is known yet, or when no value comes with the word."""
        page = look.Look()
        for word in WORDS:
            for name, road, info in (("in the race", ROAD, INFO), ("right after the start", NOTHING, {}), ("no values", None, None)):
                with self.subTest(word, moment=name):
                    self.assertEqual(WINDOW, page.draw(PICTURE, *HEAD, MARKS, road, driving(word, info)).shape)

    def test_tc_lok_2_before_and_after_a_drive(self) -> None:
        """TC-LOK-2: the car stands: every state has its own page, 1280 x 720. The result of the last race can be read, and so can a fault."""
        page, pages = look.Look(), {}
        for name, changed in (("ready for the warm-up lap", {}), ("ready for the race", dict(known=True)), ("beside the road", dict(ok=False)), ("result", dict(known=True, result="RESULT: 12.2 LAPS in 60 s   best lap 4.6 s")),
                              ("fault", dict(problem="the camera is silent"))):
            pages[name] = page.draw(PICTURE, *HEAD, MARKS, ROAD, dict(WAITING, **changed))
        pages["no picture from the car"] = page.draw(np.zeros_like(PICTURE), *HEAD)
        for name, one in pages.items():
            with self.subTest(name):
                self.assertEqual(WINDOW, one.shape)
                self.assertEqual([], [other for other, two in pages.items() if other != name and np.array_equal(one, two)], "these look the same")

    def test_tc_lok_6_the_road_stays_free(self) -> None:
        """TC-LOK-6: before the start the keys stand at the left side. In the middle, where the road lies before the car, the camera picture can be seen whole.

        In Race Car 22 and 23 a big box with the keys stood right there (wish of 28 Dec: at the side or at the top).
        """
        page = look.Look()
        for name, changed in (("ready for the warm-up lap", {}), ("ready for the race", dict(known=True)), ("fault", dict(problem="the camera is silent"))):
            with self.subTest(name):
                light, dark = (page.draw(np.full_like(PICTURE, bright), *HEAD, [], NOTHING, dict(WAITING, **changed)) for bright in (90, 150))
                part = np.abs(light.astype(int) - dark).max(2)[FREE]
                self.assertGreater(float((part > 20).mean()), 0.97, "part of the road that can be seen")


class SwitchTest(unittest.TestCase):
    """The class Page of race_car.py: which of the two looks does the window have?"""

    def test_tc_lok_3_only_with_its_start_file(self) -> None:
        """TC-LOK-3: without the switch the window is the plain page of the race, the same to the last point. With RACE_LOOK=1 it is the new look."""
        plain, new = the_page(""), the_page("1")
        with mock.patch.object(race_car, "laptop", lambda: ("", race_car.WHITE)):
            np.testing.assert_array_equal(race_car.draw(PICTURE, *HEAD, MARKS, ROAD), plain(PICTURE, *HEAD, MARKS, ROAD, live=driving("RACE", INFO)))
            self.assertEqual(WINDOW, new(PICTURE, *HEAD, MARKS, ROAD, live=driving("RACE", INFO)).shape)
        self.assertEqual(list(FILM.values()), [new.size, plain.size])

    def test_tc_lok_4_a_fault_ends_only_the_look(self) -> None:
        """TC-LOK-4: something goes wrong in the new look in the middle of a race. In the same moment the plain page stands there, and it stays. The same when the look cannot even begin."""
        page = the_page("1")
        with mock.patch("builtins.print"), mock.patch.object(look.Look, "draw", side_effect=ValueError("played")) as broken:
            for _ in range(3):
                np.testing.assert_array_equal(race_car.draw(PICTURE, *HEAD, MARKS, ROAD), page(PICTURE, *HEAD, MARKS, ROAD, live=driving("RACE", INFO)))
            self.assertEqual(1, broken.call_count, "it tried again and again")
            self.assertIsNone(the_page("1").look)

    def test_tc_lok_5_film(self) -> None:
        """TC-LOK-5: the film of a drive shows the whole window that was open, 1280 x 720 or the plain one. A film with the wrong shape would be squeezed."""
        for name, size in FILM.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder, mock.patch.object(race_car, "HERE", pathlib.Path(folder)):
                drive = race_car.Recording("a test", size)
                drive.add(PICTURE, np.zeros((size[1] * 2, size[0] * 2, 3), np.uint8), [])
                drive.close(0.0)
                film = cv2.VideoCapture(str(drive.dir / "overlay.mp4"))
                self.assertEqual(size, (film.get(cv2.CAP_PROP_FRAME_WIDTH), film.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                film.release()


# =====================================================================
# HELPERS
# =====================================================================

WAITING = dict(kind="wait", ok=True, known=False, result="", speed="SPEED automatic", old="", note="", hint="", problem=None, info=INFO, gear=0, gears=6, source="REAL CAR")


def driving(word: str, info: dict | None) -> dict:
    """What main() tells the page during a drive, 19 seconds after the race began."""
    return dict(kind="drive", word=word, steer=100, gas=STOP + 40, laps=3.4, race=110.0, start=100.0, now=129.0, lap_t=[110.0, 115.0, 119.8, 124.6], info=info, gear=0, gears=6, problem=None, source="REAL CAR")


def the_page(switch: str) -> race_car.Page:
    """Returns the page of a program that was started with this value of RACE_LOOK."""
    with mock.patch.dict(os.environ, RACE_LOOK=switch):
        return race_car.Page()


if __name__ == "__main__":
    unittest.main()
