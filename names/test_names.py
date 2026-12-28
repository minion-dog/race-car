"""Tests of the outlines and names: python -B test_names.py (TC-NAM-1 to 7). Everything here is drawn, no picture of a real board or person."""
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent / "signs", HERE.parent / "race_car") if q.exists()]
import cards  # noqa: E402
import names  # noqa: E402
words, sys.argv = sys.argv, sys.argv[:1]                     # race_car.py takes the words behind the command for the address of a car
import race_with_names as program  # noqa: E402
sys.argv = words
from lane import LENS  # noqa: E402

BOX = (300.0, 150.0, 380.0, 240.0)


def room():
    img = np.full((360, 640, 3), 165, np.uint8)
    img[:170] = 120, 130, 140
    return img


def thing(color, box=BOX, speed=0.0):
    img = room()
    x0, y0, x1, y1 = (int(v) for v in box)
    cv2.rectangle(img, (x0 + 5, y1 - 45), (x1 - 5, y1 - 3), color, -1)
    return img, [dict(box=box, ahead=20.0, speed=speed)]


class NamesTest(unittest.TestCase):
    def looks(self, img, things=(), times=3):
        n = names.Names(LENS)
        for k in range(times):
            n.see(img, things, k * 0.11)
        return n

    def test_1_every_sign_has_its_name(self):
        for name, words in cards.WORDS.items():
            img, _ = cards.Eye(LENS).put(room(), (0.0, 0.0, 0.0), [cards.sign(name, 26, 9, math.pi, back="phone")])
            self.assertEqual([q["words"] for q in self.looks(img).shown], [words])

    def test_2_the_light_says_its_colour(self):
        self.assertEqual([q[0] for q in names.LAMPS.values()], ["RED", "YELLOW", "GREEN"])

    def test_3_car_or_object(self):
        for color, speed, words in (((30, 170, 245), 0.0, "CAR"), ((90, 40, 40), 0.0, "OBJECT"), ((90, 40, 40), 30.0, "CAR")):
            self.assertEqual([q["words"] for q in self.looks(*thing(color, speed=speed)).shown], [words])

    def test_4_the_floor_is_no_thing(self):
        self.assertEqual(self.looks(room(), [dict(box=(0.0, 75.0, 360.0, 350.0), ahead=9.0, speed=0.0)]).shown, [])

    def test_5_one_look_is_not_enough(self):
        img, things = thing((30, 170, 245))
        out = np.zeros((720, 1280, 3), np.uint8)
        self.assertFalse(self.looks(img, things, 1).draw(out).any())
        self.assertTrue(self.looks(img, things, 2).draw(out).any())

    def test_6_odd_things(self):
        for box in (None, (math.nan,) * 4, (-50, -50, -10, -10), (630, 350, 700, 420), (10, 10, 10, 10), (100, 90, 50, 40)):
            for k in (dict(box=box), dict(box=box, ahead=None, speed=None)):
                self.looks(room(), [k]).draw(np.zeros((720, 1280, 3), np.uint8))

    def test_7_things_travel_to_the_window(self):
        there = program.unpacked(program.packed([dict(box=BOX, ahead=20.0, speed=-4.0), dict(box=None), {}]))
        self.assertEqual(there, [dict(box=list(BOX), ahead=20.0, speed=-4.0)])
        self.assertEqual(program.unpacked(None) + program.unpacked("") + program.unpacked("1,2;"), [])


if __name__ == "__main__":
    unittest.main()