"""Where the window opens (TC-WIN): on_screen() in race_car.py. No window is opened here: Windows and OpenCV are played by two small classes.

Run only this file:  python -m unittest discover -s tests -p test_window.py -v
"""

import ast
import unittest
from types import SimpleNamespace
from unittest import mock

from helpers import PROGRAM, race_car

# =====================================================================
# CONSTANTS
# =====================================================================

WINDOW = 1000, 700                  # width and height of the window (pixels)
SCREENS = {                         # left, top, width, height of all screens together, as Windows says it
    "one screen": (0, 0, 1536, 864),
    "a second screen on the left": (-1920, 0, 3456, 1080),
}
LEFT, TOP, WIDE, HIGH = 76, 77, 78, 79                              # the numbers with which GetSystemMetrics is asked for these four

# =====================================================================
# THE PLAYED WINDOWS
# =====================================================================


class PlayedWindow:
    """Takes the place of cv2 in race_car.py: one window that stands somewhere and can be moved."""

    def __init__(self, x: int, y: int) -> None:
        """Opens it at this place (pixels)."""
        self.x, self.y, self.moves = x, y, 0

    def getWindowImageRect(self, _title: str) -> tuple[int, int, int, int]:
        """Returns where the window is: left, top, width, height."""
        return self.x, self.y, *WINDOW

    def moveWindow(self, _title: str, x: int, y: int) -> None:
        """Moves it."""
        self.x, self.y, self.moves = x, y, self.moves + 1


def open_window(x: int, y: int, screen: tuple[int, int, int, int]) -> PlayedWindow:
    """Lets a window open at x, y on a laptop with this screen and calls on_screen(). Returns the window as it stands then."""
    window, sizes = PlayedWindow(x, y), dict(zip((LEFT, TOP, WIDE, HIGH), screen))
    windows = SimpleNamespace(windll=SimpleNamespace(user32=SimpleNamespace(GetSystemMetrics=sizes.__getitem__)))
    with mock.patch.object(race_car, "cv2", window), mock.patch.object(race_car, "ctypes", windows):
        race_car.on_screen()
    return window


# =====================================================================
# PUBLIC
# =====================================================================


class WindowTest(unittest.TestCase):
    """Windows opens a window where it was closed the last time. When a second screen was unplugged since then, that place does not exist any more."""

    def test_tc_win_1_completely_on_the_screen(self) -> None:
        """TC-WIN-1: wherever the window would open, afterwards all of it is on the screen."""
        for name, (left, top, wide, high) in SCREENS.items():
            places = {
                "too far left": (left - 300, top + 50), "too far up": (left + 50, top - 40), "too far right": (left + wide - 200, top + 50),
                "too far down": (left + 50, top + high - 100), "just over the right edge": (left + wide - WINDOW[0] + 1, top),
                "just under the lower edge": (left, top + high - WINDOW[1] + 1), "far away": (left + 5 * wide, top + 5 * high),
            }
            for where, (x, y) in places.items():
                with self.subTest(f"{name}, {where}"):
                    window = open_window(x, y, (left, top, wide, high))
                    self.assertTrue(left <= window.x and window.x + WINDOW[0] <= left + wide, f"from {window.x} to {window.x + WINDOW[0]}")
                    self.assertTrue(top <= window.y and window.y + WINDOW[1] <= top + high, f"from {window.y} to {window.y + WINDOW[1]}")

    def test_tc_win_2_stays_where_it_is(self) -> None:
        """TC-WIN-2: a window that is completely on the screen is not moved, also when it touches the edges or stands on the second screen."""
        for name, (left, top, wide, high) in SCREENS.items():
            for x, y in ((left, top), (left + 30, top + 20), (left + wide - WINDOW[0], top + high - WINDOW[1])):
                with self.subTest(f"{name}, {x}, {y}"):
                    self.assertEqual(0, open_window(x, y, (left, top, wide, high)).moves)

    def test_tc_win_3_main_asks_for_it(self) -> None:
        """TC-WIN-3: main() calls on_screen() after the window was opened and before the program waits for a key."""
        tree = ast.parse((PROGRAM / "race_car.py").read_text(encoding="utf-8"))
        main = next(q for q in tree.body if isinstance(q, ast.FunctionDef) and q.name == "main")
        calls = {name: [q.lineno for q in ast.walk(main) if isinstance(q, ast.Call) and ast.unparse(q.func) == name] for name in ("cv2.imshow", "on_screen", "cv2.waitKey")}
        self.assertEqual(1, len(calls["on_screen"]))
        self.assertTrue(min(calls["cv2.imshow"]) < calls["on_screen"][0] < min(calls["cv2.waitKey"]), calls)


if __name__ == "__main__":
    unittest.main()
