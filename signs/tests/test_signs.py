"""Reading the signs in drawn camera pictures (signs.py with the drawings of cards.py). Drawn pictures are not the real camera: README.md says what was tried with real ones.
Run: python -m unittest discover -s signs/tests"""
import math
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cards  # noqa: E402
import signs  # noqa: E402

LENS = [290.0, 0.50, 322.0, 180.0, 0.05, -0.005, 3.38, 0.0]      # as lane.LENS of the race program
cv2.setNumThreads(1)
EYE, READER = cards.Eye(LENS), signs.Reader(LENS)


def room(rng, board=(165, 165, 160)):
    """A picture without a sign: a grey room, the board on the floor, some black dashes, the noise of the camera"""
    img = np.full((360, 640, 3), 105, np.uint8)
    img[196:] = board
    for k in range(5):
        x, y = int(320 + rng.uniform(-6, 6) * k), 345 - 32 * k
        cv2.line(img, (x, y), (x, y - 14), (45, 45, 45), max(9 - 2 * k, 2))
    return cv2.GaussianBlur(img, (0, 0), 0.8)


def film(img, rng):
    """What the video of the car makes of a picture: noise, colours half as sharp as light and dark, and lossy"""
    img = np.clip(img + rng.normal(0, 3, img.shape[:2] + (1,)), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], cv2.IMREAD_COLOR)


def shot(name, ahead, left=11.0, turned=0.0, back="phone", seed=0, light=1.0, **more):
    """The car stands at 0, 0 and looks along x; the sign stands so many cm ahead of the lens and to its left. Returns the picture and where the sign is in it"""
    rng = np.random.default_rng([seed, int(ahead * 10)])
    img, seen = EYE.put(room(rng, **more), (0.0, 0.0, 0.0), [cards.sign(name, ahead + cards.AHEAD, left, math.pi + turned, back=back)], light=light)
    return film(img, rng), seen[0]


class Reading(unittest.TestCase):
    def test_tc_sgn_11_every_sign(self):
        """TC-SGN-11: every sign is read by its right name from 15 to 45 cm away: on a phone, on paper and cut out, in good and in weak light, also turned by 20 degrees."""
        for name in cards.NAMES:
            for ahead in (15, 22, 30, 38, 45):
                for back, light, turned in (("phone", 1.0, 0.0), ("paper", 0.7, 0.35), (None, 0.85, -0.35)):
                    img, _ = shot(name, ahead, back=back, light=light, turned=turned)
                    self.assertEqual([q.name for q in READER.read(img)], [name], "%s, %d cm, on %s, turned %.2f" % (name, ahead, back, turned))

    def test_tc_sgn_12_never_another_one(self):
        """TC-SGN-12: from far away, in the dark or smeared a sign may stay unread, but it is never taken for another one. (The first reader took 6 of 30 STOP signs for NO ENTRY.)"""
        wrong, read = [], 0
        for name in cards.NAMES:
            for i in range(12):
                rng = np.random.default_rng([9, i])
                img, _ = shot(name, rng.uniform(45, 80), rng.uniform(-16, 16), rng.uniform(-0.6, 0.6), seed=i, light=rng.uniform(0.35, 1.0))
                n = int(rng.integers(1, 6))
                for q in READER.read(cv2.blur(img, (n, 1))):
                    read += 1
                    wrong += [(name, q.name, i)] * (q.name != name)
        self.assertEqual(wrong, [])
        self.assertGreater(read, 30)                       # else this test would show nothing

    def test_tc_sgn_13_the_lamp_says_it(self):
        """TC-SGN-13: the traffic light is read by the place of the lamp that shines: with three white lamps it is read all the same, and a green lamp at the top is no red light."""
        with mock.patch.dict(cards.LAMPS, dict.fromkeys(cards.LAMPS, "#ffffff")):
            for name in cards.LAMPS:
                img, _ = shot(name, 25)
                self.assertEqual([q.name for q in READER.read(img)], [name])
        with mock.patch.dict(cards.LAMPS, light_red=cards.LAMPS["light_green"], light_green=cards.LAMPS["light_red"]):
            for name in ("light_red", "light_green"):
                img, _ = shot(name, 25)
                self.assertEqual(READER.read(img), [])

    def test_tc_sgn_14_no_lamp(self):
        """TC-SGN-14: a traffic light with no lamp on, or with two lamps on, says nothing."""
        dark = dict.fromkeys(cards.LAMPS, cards.DARK)
        with mock.patch.dict(cards.LAMPS, dark):
            self.assertEqual(READER.read(shot("light_red", 25)[0]), [])
        with mock.patch.object(cards, "DARK", "#ffffff"):
            self.assertEqual(READER.read(shot("light_red", 25)[0]), [])

    def test_tc_sgn_15_nothing_there(self):
        """TC-SGN-15: red and blue things that are no signs are not read: a ball, a book, a bottle, stripes, on a grey and on a pink board."""
        for board in ((165, 165, 160), (190, 150, 215)):
            for i in range(40):
                rng = np.random.default_rng([3, i])
                img = room(rng, board=board)
                for _ in range(6):
                    x, y, r = int(rng.integers(20, 620)), int(rng.integers(110, 260)), int(rng.integers(8, 45))
                    color = [(40, 30, 200), (190, 80, 30), (60, 60, 230), (220, 120, 60)][int(rng.integers(4))]
                    k = int(rng.integers(5))
                    if k == 0:
                        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
                    elif k == 1:
                        cv2.rectangle(img, (x - r, y - r), (x + r, y + int(1.4 * r)), color, -1)
                    elif k == 2:
                        cv2.circle(img, (x, y), r, color, max(r // 4, 2), cv2.LINE_AA)
                    elif k == 3:
                        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, -1)
                        cv2.rectangle(img, (x - r // 2, y - r // 2), (x + r // 2, y + r // 3), (235, 235, 235), -1)
                    else:
                        for j in range(3):
                            cv2.line(img, (x - r, y + j * r // 3), (x + r, y + j * r // 3), color, max(r // 7, 2))
                self.assertEqual(READER.read(film(img, rng)), [], "picture %d on %s" % (i, board))

    def test_tc_sgn_16_where_it_stands(self):
        """TC-SGN-16: how far ahead and how far to the side a sign stands is right to a tenth of the way to it (at least 2 cm), and its height above the floor to 1 cm."""
        for name in cards.NAMES:
            for ahead, left in ((15, 9), (25, -12), (35, 14), (45, -10)):
                q = READER.read(shot(name, ahead, left)[0])[0]
                self.assertLess(math.hypot(q.ahead - ahead, q.left - left), max(2.0, 0.1 * ahead), "%s: %s" % (name, q))
                self.assertLess(abs(q.up - cards.LIFT - cards.CARD / 2), 1.0, "%s: %s" % (name, q))

    def test_tc_sgn_17_high_or_low(self):
        """TC-SGN-17: a sign that hangs too high is not read as one of our cards of 6 cm, for which the car would stop at once. It can only be a small one near the car, and that has to show its real size first (TC-SGN-39)."""
        for up in (14.0, 25.0):
            img, _ = EYE.put(room(np.random.default_rng(1)), (0.0, 0.0, 0.0), [cards.sign("stop", 48.0, 5.0, math.pi, up=up)])
            self.assertNotIn(cards.CARD, [q.card for q in READER.read(img)])

    @unittest.skipIf(os.environ.get("CI"), "a time: it is measured on the laptop, not on a shared computer")
    def test_tc_sgn_18_quick_enough(self):
        """TC-SGN-18: looking for signs takes less than 15 ms a picture (the best of 20), the camera sends one every 34 ms."""
        img, best = shot("limit_60", 25)[0], 9.0
        for _ in range(20):
            t = time.perf_counter()
            READER.read(img)
            best = min(best, time.perf_counter() - t)
        self.assertLess(best, 0.015)

    def test_tc_sgn_19_upside_down_or_covered(self):
        """TC-SGN-19: a card that is upside down, or of which a half or a third is covered, may stay unread, but it is never taken for another sign. (SPEED 30 upside down looks like 60, and a traffic light without its lower third has its yellow lamp where the green one should be.)"""
        n, every = cards.SIDE + 2 * cards.EDGE, slice(None)
        covered = dict(low_half=(slice(n // 2, n), every), high_half=(slice(0, n // 2), every), low_third=(slice(n * 2 // 3, n), every), high_third=(slice(0, n // 3), every), left_half=(every, slice(0, n // 2)), right_half=(every, slice(n // 2, n)))
        for name in cards.NAMES:
            for how in ("upside_down", *covered):
                for ahead in (17, 27, 38):
                    rng, card = np.random.default_rng(ahead), cards.sign(name, ahead + cards.AHEAD, 11.0, math.pi, back="phone")
                    if how == "upside_down":
                        card.img, card.there = cv2.rotate(card.img, cv2.ROTATE_180), cv2.rotate(card.there, cv2.ROTATE_180)
                    else:
                        card.img[covered[how]] = 120
                    got = {q.name for q in READER.read(film(EYE.put(room(rng), (0.0, 0.0, 0.0), [card])[0], rng))}
                    self.assertLessEqual(got, {name}, "%s, %s, %d cm" % (name, how, ahead))

    def test_tc_sgn_20_two_at_once(self):
        """TC-SGN-20: two signs in one picture, one on each side of the road: both are read, the nearer one first."""
        rng = np.random.default_rng(5)
        for near, far in (("stop", "light_green"), ("limit_60", "no_entry"), ("end", "limit_30"), ("light_red", "stop")):
            both = [cards.sign(far, 31 + cards.AHEAD, -11.0, math.pi, back="paper"), cards.sign(near, 20 + cards.AHEAD, 10.0, math.pi, back="phone")]
            self.assertEqual([q.name for q in READER.read(film(EYE.put(room(rng), (0.0, 0.0, 0.0), both)[0], rng))], [near, far])

    def test_tc_sgn_64_other_drawings(self):
        """TC-SGN-64: some signs look different elsewhere: the white hand on the STOP sign of Israel, and a 6 or a 9 that is nearly closed, as in many typefaces. They are read by what they mean. From further away they may stay unread, but 60 is never taken for 80."""
        for name, means in signs.MEANS.items():
            for ahead in (15, 22, 30, 38, 45):
                for back, turned in (("phone", 0.0), (None, 0.3)):
                    got = [q.name for q in READER.read(shot(name, ahead, back=back, turned=turned)[0])]
                    self.assertIn(got, [[means]] if ahead <= 30 else [[means], []], "%s, %d cm" % (name, ahead))


if __name__ == "__main__":
    unittest.main()
