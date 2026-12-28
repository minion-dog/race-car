"""Steering with the hands (TC-HND): hand_eyes.py. No window opens and no camera is opened.

The hands are drawn (drawn.py): a person with a face, arms and a shirt, in good and in bad light, with the noise of a cheap camera. Where the hands are is known, so it can be measured
how well they are found. THESE ARE NOT REAL HANDS: a real person in a real room is still to be tried.

Run only this file:  python -m unittest discover -s hand_steering -v
"""

import copy
import math
import re
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import drawn  # noqa: E402
import hand_eyes as he  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

FPS = 20.0                          # so many pictures a second the played camera gives. A real one gives 15 to 30
WHEEL, STICK = drawn.WHEEL, drawn.STICK

# =====================================================================
# PUBLIC
# =====================================================================


class EyesTest(unittest.TestCase):
    """Are the hands found where they are?"""

    def test_tc_hnd_2_learns_only_two_hands(self) -> None:
        """TC-HND-2: nobody holds a hand up, or only one: it learns nothing, and it says which circle is empty."""
        for left, right, says in ((None, None, "BOTH FISTS INTO THE CIRCLES"), (WHEEL, None, "THE RIGHT CIRCLE IS EMPTY"), (None, STICK, "THE LEFT CIRCLE IS EMPTY")):
            with self.subTest(says):
                play = Play(PERSONS["bare arms"]).stay(2.5)
                play.go(0.3, left, right)
                play.stay(3.0)
                self.assertEqual(("HOLD", says), (play.eyes.state, play.eyes.hint))

    def test_tc_hnd_3_hands_there_too_early(self) -> None:
        """TC-HND-3: the hands are in the circles while it should see the place without hands. It waits 8 s for them to go down. When they go down only then, what was behind them is new, and it must not be
        learned as two hands: the car would listen to a wall. It says so and begins anew, and the second time it learns the right hands."""
        play = Play(PERSONS["dark skin"])
        play.go(0.2, WHEEL, STICK)
        while play.eyes.state == "EMPTY" and play.t < 12:
            play.stay(0.1)
        self.assertEqual("HOLD", play.eyes.state)
        self.assertGreater(play.t, 7.0, "it did not wait for the hands to go down")
        play.go(0.2, (*WHEEL[:1], 30.0, WHEEL[2]), (*STICK[:1], 30.0, STICK[2]))
        play.now, hints = (None, None), set()
        for _ in range(50):
            play.stay(0.1)
            hints.add(play.eyes.hint)
            self.assertNotEqual("FOLLOW", play.eyes.state, "it has learned a wall")
        self.assertIn(he.WERE_THERE, hints)
        play.up()
        self.assertEqual("FOLLOW", play.eyes.state, play.eyes.hint)
        self.assertLess(max(abs(rest.x - a) for rest, (a, _) in zip(play.eyes.rest, he.CIRCLES)), 0.03)

    def test_tc_hnd_4_learns_after_a_mistake(self) -> None:
        """TC-HND-4: the first try goes wrong: too far away, or hands that look like the wall behind them. It says for 3 s what is wrong. When that is changed, the next try succeeds."""
        far = (-26.5, 8.0, 90.0), (26.5, 8.0, 90.0)
        for says, person, hands in (("TOO FAR AWAY", {}, far), ("YOUR HANDS|I CANNOT TELL", dict(skin="light", room="skin"), (WHEEL, STICK))):
            with self.subTest(says):
                play = Play(dict(PERSONS["long sleeves"], **person)).stay(2.4)
                play.go(0.3, *hands)
                while not re.search(says, play.eyes.hint) and play.t < 12:
                    play.stay(0.1)
                self.assertRegex(play.eyes.hint, says)
                play.stay(2.5)
                self.assertRegex(play.eyes.hint, says, "nobody can read that so fast")
                if person:                               # gloves
                    play.person.skin = np.float32([60, 50, 45])
                play.go(0.3, WHEEL, STICK)
                play.stay(4.0)
                self.assertEqual("FOLLOW", play.eyes.state, play.eyes.hint)

    def test_tc_hnd_5_a_hand_goes_away(self) -> None:
        """TC-HND-5: a hand leaves the picture: after 0.3 s it is not seen any more. The other hand, the face and the bare arm are not taken for it. When it comes back to its place, it is found again."""
        play = Play(PERSONS["bare arms"]).learned()
        play.go(0.25, WHEEL, (17.0, 40.0, 60.0))
        wrong = 0
        for _ in range(45):
            play.go(1 / FPS, WHEEL, None)
            wrong += play.eyes.found[1] is not None
        self.assertLessEqual(wrong, 6, "something else is taken for the hand that is gone")
        self.assertIsNone(play.eyes.hands[1])
        self.assertIsNotNone(play.eyes.found[0])
        play.go(0.3, WHEEL, STICK)
        play.stay(0.3)
        self.assertIsNotNone(play.eyes.found[1])
        self.assertLess(abs(play.eyes.found[1].x - play.eyes.rest[1].x), 0.02)

    def test_tc_hnd_8_the_same_picture_again(self) -> None:
        """TC-HND-8: a camera that hangs gives the same picture again and again. That is no new picture: see() says False, and nothing counts as seen."""
        play = Play(PERSONS["bare arms"]).learned()
        img = play.person.picture(play.t, (WHEEL, STICK))
        self.assertTrue(play.eyes.see(img, play.t + 0.03))
        self.assertFalse(play.eyes.see(img, play.t + 0.06))

    def test_tc_hnd_27_half_a_hand(self) -> None:
        """TC-HND-27: only a small part of a hand can be seen at the place where it was learned. That once broke off the part that looks for the hands: the learned size is a number of numpy, and it made the
        rays 64 bits long. Now the small part is found and measured (it is too small for a hand, so it does not count)."""
        field = np.full((180, 320), -3.0, np.float32)
        cv2.circle(field, (230, 110), 8, 2.0, -1)
        x, y, r, _ = he.fist(field, 230.0, 110.0, np.float64(16.0), 1.6)
        self.assertLess(math.hypot(x - 230, y - 110), 0.5)
        self.assertAlmostEqual(8.0, r, delta=1.0)


# =====================================================================
# HELPERS
# =====================================================================

PERSONS = {
    "long sleeves": dict(seed=1, skin="middle", shirt="blue"),
    "bare arms": dict(seed=2, skin="light", shirt="grey", sleeves=False),
    "dark skin": dict(seed=3, skin="dark", shirt="white"),
    "one small lamp": dict(seed=6, skin="olive", shirt="grey", light=0.35),
    "wood behind": dict(seed=10, skin="light", shirt="red", room="wood"),
}


class Play:
    """A drawn person who does what the test says, and the program's eyes that look at it."""

    learned_eyes = {}

    def __init__(self, person: dict, cards: bool = False) -> None:
        """The hands are down."""
        self.kind, self.person, self.eyes = dict(person), drawn.Person(**person), he.HandEyes()
        self.t, self.now, self.cards = 0.0, (None, None), (1, 2) if cards else None

    def go(self, seconds: float, left: tuple | None, right: tuple | None, each=lambda: None) -> "Play":
        """Moves both hands to these places, and shows every picture on the way to the eyes. None = out of the picture, at once. Returns itself."""
        begin, n = self.now, max(round(seconds * FPS), 1)
        for i in range(1, n + 1):
            u = i / n
            u = u * u * (3 - 2 * u)
            old, self.now = self.now, tuple(None if b is None else b if a is None else tuple(p + (q - p) * u for p, q in zip(a, b)) for a, b in zip(begin, (left, right)))
            self.t += 1 / FPS
            self.eyes.see(self.picture(old), self.t)
            each()
        return self

    def picture(self, old: tuple = (None, None)) -> np.ndarray:
        """Returns what the camera sees now. old: where the hands were one picture before, for the motion blur."""
        moved = tuple(drawn.pixel_way(a, b, 0.35) for a, b in zip(old, self.now))
        return self.person.picture(self.t, self.now, moved, cards=self.cards)

    def stay(self, seconds: float) -> "Play":
        """The hands stay where they are."""
        return self.go(seconds, *self.now)

    def learned(self) -> "Play":
        """Hands down, then up into the circles until they are known. The same person is learned only once, that saves time."""
        key = repr((sorted(self.kind.items()), self.cards))
        if key not in self.learned_eyes:
            self.up()
            assert self.eyes.state == "FOLLOW", "not learned: " + self.eyes.hint
            self.stay(0.1)
            self.learned_eyes[key] = {k: copy.deepcopy(v) for k, v in vars(self.eyes).items() if k != "markers"}, self.t
        memory, self.t = self.learned_eyes[key]
        vars(self.eyes).update(copy.deepcopy(memory))
        self.now = WHEEL, STICK
        return self

    def up(self) -> None:
        """What a person does whom the program asks: hands down until it has seen the place, then both fists into the circles until they are known."""
        self.now = None, None
        for _ in range(20):
            if self.eyes.state == "EMPTY":
                self.stay(0.4)
        self.go(0.5, (*WHEEL[:1], 25.0, WHEEL[2]), (*STICK[:1], 25.0, STICK[2]))
        self.go(0.3, WHEEL, STICK)
        for _ in range(8):
            if self.eyes.state == "HOLD":
                self.stay(0.5)


if __name__ == "__main__":
    unittest.main()
