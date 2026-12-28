"""Night eyes with drawn boards in darkened pictures (TC-DRK-12 to TC-DRK-16). SIMULATION: nobody has driven the real car in the dark yet.

Run only this file:  python -m unittest discover -s dark/tests -p test_night.py -v
"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "race_car"), str(ROOT / "sim")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import eyes  # noqa: E402
import night  # noqa: E402
import sim  # noqa: E402
from dark_room import DarkRoom  # noqa: E402

BOARDS = ((5301, "oval"), (5302, "bean"), (5303, "S"))          # made from a seed, no board of the lab
PLACES = 10                                                     # pictures from so many places on every board
SAME_CM = 1.5                                                   # a dash so near to where one was in the light is the same dash


def drawn():
    """What the camera would see on these boards in normal light"""
    out = []
    for seed, shape in BOARDS:
        board = sim.Board(seed, shape)
        camera = sim.Camera(board, np.random.default_rng(1))
        out += [camera.picture(*board.mid[k], board.way[k]) for k in np.linspace(0, board.n, PLACES, endpoint=False).astype(int)]
    return out


def awake():
    """Night eyes that are switched on already"""
    q = night.Night()
    q.on = True
    return q


def same_line(a, b):
    """Do two middle lines, [(cm ahead, cm left, column, row)], have a dash in common?"""
    return bool(a and b) and min(np.hypot(p[0] - q[0], p[1] - q[1]) for p in a for q in b) < SAME_CM


class NightTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.light = drawn()
        cls.lines = [eyes.middle_line(q) for q in cls.light]
        cls.seen = sum(map(bool, cls.lines))                    # in so many of them the eyes find the middle line in normal light

    def found(self, room, lift):
        """In how many of the darkened pictures is the same middle line found?"""
        return sum(same_line(eyes.middle_line(lift(room.picture(q))), line) for q, line in zip(self.light, self.lines))

    def test_tc_drk_12_by_day_nothing_changes(self):
        """TC-DRK-12: in normal light every picture comes back untouched, it is even the same object. A hand over the lens for half a second does not switch the night eyes on."""
        eyes_, black = night.Night(), np.zeros((360, 640, 3), np.uint8)
        for q in self.light + [black] * 18 + self.light:
            before = q.copy()
            self.assertIs(eyes_.lift(q), q)
            self.assertTrue(np.array_equal(before, q))
        self.assertFalse(eyes_.on)

    def test_tc_drk_13_on_in_the_dark_off_in_the_light(self):
        """TC-DRK-13: they switch on when the floor stays dark for a second, and off again within a second when the light is back."""
        eyes_, room = night.Night(), DarkRoom(30)
        dark = [room.picture(q) for q in self.light[:3]] * 12
        on = [eyes_.lift(q) is not q for q in dark]
        self.assertEqual(on.index(True), night.WAIT - 1)
        self.assertTrue(all(on[night.WAIT:]))
        back = [eyes_.lift(q) is q for q in self.light + self.light]
        self.assertLess(back.index(True), 30)
        self.assertTrue(all(back[30:]))

    def test_tc_drk_14_finds_the_middle_line_in_the_dark(self):
        """TC-DRK-14: where the board is only 40 bright (normal: about 160), the eyes alone find no middle line at all. With night eyes they find nearly all of them again, at 15 still most."""
        self.assertGreater(self.seen, 20)
        self.assertEqual(self.found(DarkRoom(40), lambda q: q), 0)
        self.assertGreaterEqual(self.found(DarkRoom(40), awake().lift) / self.seen, 0.8)
        self.assertGreaterEqual(self.found(DarkRoom(15), awake().lift) / self.seen, 0.7)

    def test_tc_drk_15_light_in_one_colour_only(self):
        """TC-DRK-15: only blue light, as the lamps of the car give it. The eyes look at red and at a mixture with hardly any blue: alone they find nothing, with night eyes they find the line."""
        room = DarkRoom(45)

        def blue(q):
            q = room.picture(q)
            q[..., 1:] = 0
            return q
        alone = sum(bool(eyes.middle_line(blue(q))) for q in self.light)
        eyes_ = awake()
        found = sum(same_line(eyes.middle_line(eyes_.lift(blue(q))), line) for q, line in zip(self.light, self.lines))
        self.assertEqual(alone, 0)
        self.assertGreaterEqual(found / self.seen, 0.7)

    def test_tc_drk_16_nothing_is_made_up(self):
        """TC-DRK-16: an empty floor in a black or nearly black room, only the noise of the camera: the night eyes make no middle line out of it, and hardly ever a dash."""
        grey = np.full((360, 640, 3), 160, np.uint8)
        for bright in (2, 3, 5, 7, 9, 12):
            with self.subTest(bright=bright):
                room, eyes_ = DarkRoom(bright, of=160), awake()
                seen = [eyes_.lift(room.picture(grey)) for _ in range(30)]
                self.assertEqual([k for k, q in enumerate(seen) if eyes.middle_line(q)], [])
                self.assertLessEqual(sum(q[4] < 0.75 for img in seen for q in eyes.dashes(img)[0]), 6)


if __name__ == "__main__":
    unittest.main()
