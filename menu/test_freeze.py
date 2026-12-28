"""Tests of the message for a frozen camera picture (TC-FRZ-1 to 4). Run it inside a packed folder: python -B test_freeze.py"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "race_car"), str(HERE)]
ARGS, sys.argv = sys.argv, sys.argv[:1]                              # race_car.py reads the arguments when it is loaded
import freeze  # noqa: E402


def blank():
    return np.zeros((720, 1280, 3), np.uint8)


class FreezeTest(unittest.TestCase):
    def test_1_steady_pictures_say_nothing(self):
        q = freeze.Freeze()
        for i in range(60):
            out = blank()
            q.new(out, "drive", 50 + i / 30)
            self.assertFalse(out.any())
            self.assertIsNone(q.between(50 + i / 30 + 0.02))

    def test_2_a_gap_is_told_during_and_after(self):
        q = freeze.Freeze()
        q.new(blank(), "drive", 50.0)
        self.assertIsNone(q.between(50.3))
        self.assertTrue(q.between(50.5).any())
        self.assertIsNone(q.between(50.55))                          # not more than ten times a second
        self.assertTrue(q.between(50.7).any())
        out = blank()
        q.new(out, "drive", 50.9)
        self.assertTrue(out.any())
        self.assertIsNone(q.between(50.95))
        out = blank()
        for i in range(120):
            out = blank()
            q.new(out, "drive", 50.93 + i / 30)
        self.assertFalse(out.any())                                  # three seconds later it is gone

    def test_3_longer_than_a_second(self):
        """Then the race window itself says NO PICTURE; when the picture is back, the message tells how long it was"""
        q = freeze.Freeze()
        q.new(blank(), "drive", 50.0)
        q.new(blank(), None, 51.1)
        self.assertIsNone(q.between(51.6))
        out = blank()
        q.new(out, "drive", 52.0)
        self.assertTrue(out.any())
        self.assertAlmostEqual(q.long, 2.0)

    def test_4_no_message_while_the_car_waits(self):
        q = freeze.Freeze()
        q.new(blank(), "wait", 50.0)
        self.assertIsNone(q.between(55.0))
        out = blank()
        q.new(out, "drive", 55.0)
        self.assertFalse(out.any())


if __name__ == "__main__":
    unittest.main()