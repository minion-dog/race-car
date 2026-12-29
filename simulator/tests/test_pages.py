"""The pages of the simulator: every button and every key does something (TC-SET-14, TC-SIM). No window opens, no camera is opened, no sound is made, and nothing is saved.

Run only this file:  python -m unittest discover -s simulator/tests -p test_pages.py -v
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulator")]
import options  # noqa: E402
import settings_page  # noqa: E402
import start_page  # noqa: E402
import ui  # noqa: E402


class App:
    """Stands for the window: remembers where a page wants to go"""

    def __init__(self):
        self.at, self.went = (-1, -1), []

    def go(self, name, **more):
        self.went.append(name)


def click(page, x, y):
    page.app.at = x, y
    page.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
    page.mouse(cv2.EVENT_LBUTTONUP, x, y, 0)


def press(page, button):
    click(page, button.x + button.w // 2, button.y + button.h // 2)


class PagesTest(unittest.TestCase):
    def setUp(self):
        self.kept = dict(options.FIRST)
        for name, fake in (("get", self.kept.get), ("put", lambda **q: self.kept.update(q))):
            patch = mock.patch.object(options, name, fake)
            patch.start()
            self.addCleanup(patch.stop)


class SettingsTest(PagesTest):
    def test_tc_set_14_every_row_does_something(self) -> None:
        """TC-SET-14: the gear wheel of the opening page opens the settings. There every row reacts to a click and to its number, and BACK and ESC go back."""
        start = start_page.Page(App())
        press(start, start.sound)
        start.key(ord("s"))
        self.assertEqual(["settings", "settings"], start.app.went)
        page = settings_page.Page(App())
        self.assertEqual(5, len(page.rows))
        for (name, _), b in zip(settings_page.KEYS, page.keys):
            press(page, b)
            self.assertEqual(name, self.kept["keys"])
        page.key(ord("1"))
        self.assertEqual("both", self.kept["keys"])
        for i, name in ((1, "beeps"), (2, "motion")):
            before = self.kept[name]
            press(page, page.rows[i])
            self.assertEqual(not before, self.kept[name])
            page.key(ord("1") + i)
            self.assertEqual(before, self.kept[name])
        press(page, page.rows[3])
        press(page, page.rows[4])
        press(page, page.back)
        page.key(ui.ESC)
        self.assertEqual(["sound", "extras", "start", "start"], page.app.went)
        self.assertEqual((720, 1280, 3), page.draw().shape)

    def test_tc_set_15_a_broken_file(self) -> None:
        """TC-SET-15: a file of settings with nonsense in it, or one from before: the first values are used."""
        for wrong in ("x", 3, None):
            self.assertEqual("both", options.clean(dict(keys=wrong))["keys"])
        self.assertTrue(options.clean({})["beeps"])


if __name__ == "__main__":
    unittest.main()
