"""Tests of the new overlay in the race window (TC-OVL-1 to 5). Run it inside a packed folder (menu/pack.py): python -B test_overlay.py. Nothing is sent to a car."""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "race_car"), str(HERE.parent / "dark"), str(HERE)]
import look  # noqa: E402
import race_overlay  # noqa: E402

USUAL = look.Look
Overlay = race_overlay.put_in(look, night=True)
A = np.linspace(0, 2 * np.pi, 200, endpoint=False)
MARKS = [(300.0, 300.0), (330.0, 260.0)], []


def ring(r):
    return np.stack([r * np.cos(A), r * np.sin(A)], 1).astype(np.float32)


def road(closed):
    return ring(40), np.column_stack([ring(40), 30 + 20 * np.cos(A)]), (40.0, 0.0, np.pi / 2), closed, [ring(34), ring(46)], []


def live(**more):
    return dict(dict(kind="drive", word="RACE", steer=128, gas=160, laps=1.0, race=1.0, start=0.5, now=3.0, lap_t=[1.0], info=dict(v=30.0, tilt=0.05, roll=0.0, yaw=0.0), gears=6), **more)


class OverlayTest(unittest.TestCase):
    def setUp(self):
        self.look, self.img = Overlay(), np.full((360, 640, 3), 150, np.uint8)

    def show(self, road_, **more):
        return self.look.draw(self.img, "", (255, 255, 255), (), "", MARKS, road_, live(**more))

    def test_1_known_board_shows_only_the_road(self):
        """First lap: frames round the dashes. The board is known: none any more, but path and walls are there"""
        self.show(road(False))
        self.assertEqual(2, len(self.look.paint.marks))
        out = self.show(road(True))
        self.assertEqual([], self.look.paint.marks)
        self.assertFalse(self.look.paint.empty)
        self.assertGreater(self.look.paint.rows[1], self.look.paint.rows[0], "no walls")
        self.assertEqual((720, 1280, 3), out.shape)

    def test_2_speed_colours(self):
        """The path is red where it is slow and green where it is fast"""
        for v, more, less in ((5.0, 2, 1), (90.0, 1, 2)):
            q = road(False)
            q[1][:, 2] = v
            color = self.look.paint
            color.paint(race_overlay.seen(((), ()), q, {}))
            part = color.sheet[color.sheet[:, :, 3] == 158].astype(int)
            self.assertGreater(part[:, more].mean(), part[:, less].mean() + 60)

    def test_3_odd_news_does_no_harm(self):
        """Nothing known yet, numbers missing: there is always a picture"""
        for q in (None, (None, None, None, False, [], []), (ring(40), None, (np.nan, 0.0, 0.0), True, [], [])):
            for info in (None, {}):
                self.assertEqual((720, 1280, 3), self.show(q, info=info).shape)

    def test_4_a_mistake_and_a_slow_laptop(self):
        """The overlay fails: the usual picture goes on. The laptop is too slow: first no walls, then the usual picture"""
        for _ in range(200):
            self.look.enough(80.0)
        self.assertGreaterEqual(self.look.less, 2)
        self.show(road(True))
        again = Overlay()
        again.paint.draw = lambda *_: 1 / 0
        self.assertEqual((720, 1280, 3), again.draw(self.img, "", (255,) * 3, (), "", MARKS, road(True), live()).shape)
        self.assertIsNone(again.paint)

    def test_5_night(self):
        """The night eyes are on: the window shows the bright picture, too"""
        self.img[:] = 25
        dark = self.show(road(True))[330:380, 300:900].mean()
        bright = self.show(road(True), info=dict(v=30.0, night=1))[330:380, 300:900].mean()
        self.assertGreater(bright, 2 * dark)


if __name__ == "__main__":
    unittest.main()