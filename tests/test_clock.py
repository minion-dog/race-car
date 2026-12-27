"""The clock of the pictures (TC-CLK): when was a picture taken? The laptop only knows when it arrived.

On 26 Dec Race Car 9 drove 7.6 laps on a hand-drawn board and left the road in the last one (drive 220149). For 0.35 seconds no picture had come through the WiFi, and the laptop, almost
empty, had left out others. Until then the program judged a late picture by the gap before it. After such a hole that was wrong by 0.04 seconds: 2 cm at 50 cm/s, half a dash.
On 27 Dec we looked closer at 11 such holes: in 9 of them no picture was lost at all, they only waited and then came all at once, 1 and 3 were missing in the other two. Race Car 10
learned the rhythm anew there and took pictures up to 0.25 seconds old for new ones: that is 10 cm of road.
The pictures here are made up with the rhythm that was measured in 36 real drives. No camera and no car are needed.

Run only this file:  python -m unittest discover -s tests -p test_clock.py -v
"""

import math
import random
import unittest
from typing import NamedTuple

import helpers  # noqa: F401  (sets the paths)
from beat import Beat

# =====================================================================
# CONSTANTS
# =====================================================================

SHORT, LONG = 1 / 30, 2 / 30        # seconds from one picture to the next: the camera takes 30 a second and leaves out every sixth
ROUND = 5                           # so many pictures, then the rhythm begins anew
LATE = 0.037                        # the last picture before the long step arrives so much later than the others (s)
UNEVEN = 0.003                      # and all of them a little unevenly (s)
SECONDS = 20.0                      # the length of one stream of pictures
WORLDS = 20                         # so many streams for every case
KNOWN = 1.0                         # after so many seconds the clock must know the rhythm, at the start and after a hole
HOLE = 10.0, 0.35                   # the hole in drive 220149: it begins at (s) and lasts (s)
HOLES = 0.25, 0.35                  # so long are the holes of the real drives (s)
BURST = 0.002                       # after it the pictures that waited come so quickly one after the other (s)
COUNTED = 0.3                       # so long after a hole the clock must have found out how many pictures are gone for good (s)
ERROR = 0.015                       # a picture is timed wrongly when it is further off than this (s): 0.7 cm at 50 cm/s
FEW = 0.5                           # percent of the pictures that may be timed wrongly

# =====================================================================
# THE MADE-UP STREAM OF PICTURES
# =====================================================================


class Picture(NamedTuple):
    """One picture that the program looks at."""

    number: int                     # counted where it arrived
    arrived: float                  # s
    taken: float                    # s, what the clock should say


def stream(seed: int, left_out: float = 0.0, hole: tuple[float, float] | None = None, lost: tuple[float, ...] = (), held: tuple[float, float] | None = None, gone_for_good: int = 0) -> list[Picture]:
    """Makes up the pictures of one drive.

    left_out: the share of the pictures that the slow laptop does not look at. They arrived, so they are counted.
    hole: no picture comes (from, how long). Those of that time are gone for good and are not counted.
    lost: at these moments one single picture is gone, without a hole.
    held: no picture comes (from, how long), but those of that time are only held back and then come all at once. The first ones of them, gone_for_good, never come and are not counted.
    """
    chance, pictures, number, gone, burst = random.Random(seed), [], 0, list(lost), []
    place, taken = chance.randrange(ROUND), 0.0
    while taken < SECONDS:
        arrived = taken + (LATE if place == ROUND - 1 else 0.0) + abs(chance.gauss(0, UNEVEN))
        missing = hole is not None and hole[0] < taken < hole[0] + hole[1]
        if gone and taken > gone[0]:
            missing, gone = True, gone[1:]
        if held is not None and held[0] < arrived < sum(held):
            missing, arrived = len(burst) < gone_for_good, sum(held) + BURST * len(burst)
            burst.append(arrived)
        elif burst:                                                 # nobody overtakes the pictures that waited
            arrived = max(arrived, burst[-1] + BURST)
        if not missing:
            if chance.random() >= left_out:
                pictures.append(Picture(number, arrived, taken))
            number += 1
        taken += LONG if place == ROUND - 1 else SHORT
        place = (place + 1) % ROUND
    late = [q for q in pictures if q.arrived in burst]              # while the program looks at the first of them all the others arrive, and of these it takes only the newest
    return [q for q in pictures if q not in late[1:-1]]


def timed(pictures: list[Picture], seed: int = 0) -> list[tuple[Picture, float]]:
    """Asks the clock about every picture, and tells it after each how far the car turned and drove since the one before, as the driver does."""
    clock, chance, answers, last = Beat(), random.Random(seed), [], None
    for picture in pictures:
        answers.append((picture, clock.when(picture.arrived, picture.number)))
        if last is not None:
            passed = picture.taken - last.taken
            turning, speed = 1.8 * math.sin(0.9 * picture.taken), 35 + 15 * math.sin(1.3 * picture.taken)       # rad/s, cm/s: like a lap with bends
            clock.learn(turning * passed * (1 + chance.gauss(0, 0.05)), speed * passed + chance.gauss(0, 0.1))
        last = picture
    return answers


def wrong(answers: list[tuple[Picture, float]], begin: float, end: float) -> float:
    """Returns how many percent of the pictures between two moments are timed wrongly."""
    errors = [abs(said - picture.taken) > ERROR for picture, said in answers if begin <= picture.taken < end]
    return 100 * sum(errors) / len(errors)


# =====================================================================
# PUBLIC
# =====================================================================


class ClockTest(unittest.TestCase):
    """Whole streams of pictures, with everything that went wrong in the real drives."""

    def check(self, begin: float, end: float, **trouble) -> None:
        """Times WORLDS streams with this trouble and asks for the share of wrong ones between two moments."""
        shares = [wrong(timed(stream(seed, **trouble), seed), begin, end) for seed in range(WORLDS)]
        self.assertLessEqual(sum(shares) / WORLDS, FEW)

    def test_tc_clk_1_usual_rhythm(self) -> None:
        """TC-CLK-1: one picture in five comes late. The clock says when it was taken, not when it arrived."""
        self.check(KNOWN, SECONDS)

    def test_tc_clk_2_slow_laptop(self) -> None:
        """TC-CLK-2: the laptop leaves out pictures, up to 17 % as in drive 215852. The gaps between the others say nothing then, but the numbers do."""
        for left_out in (0.05, 0.17):
            with self.subTest(left_out=left_out):
                self.check(KNOWN, SECONDS, left_out=left_out)

    def test_tc_clk_3_hole_in_the_wifi(self) -> None:
        """TC-CLK-3: the hole of drive 220149. One second later every picture is timed right again, also when the laptop leaves out others."""
        for left_out in (0.0, 0.05):
            with self.subTest(left_out=left_out):
                self.check(sum(HOLE) + KNOWN, SECONDS, left_out=left_out, hole=HOLE)

    def test_tc_clk_4_one_picture_lost(self) -> None:
        """TC-CLK-4: a single picture never arrives and nothing else shows it. The clock notices that all later ones come too late, and learns the rhythm again."""
        self.check(HOLE[0] + KNOWN, SECONDS, lost=(HOLE[0],))

    def test_tc_clk_5_never_later_than_it_arrived(self) -> None:
        """TC-CLK-5: no picture was taken after it arrived."""
        for seed in range(WORLDS):
            for picture, said in timed(stream(seed, left_out=0.05, hole=HOLE), seed):
                self.assertLessEqual(said, picture.arrived + 1e-9)

    def test_tc_clk_8_burst_after_a_hole(self) -> None:
        """TC-CLK-8: the WiFi holds the pictures back and then they come all at once. The clock says of each of them how old it is, and all later ones are timed right too."""
        for seconds in HOLES:
            with self.subTest(seconds=seconds):
                self.check(HOLE[0], HOLE[0] + seconds, held=(HOLE[0], seconds))             # the pictures of the burst
                self.check(HOLE[0] + seconds, SECONDS, held=(HOLE[0], seconds))             # and everything after it

    def test_tc_clk_9_pictures_lost_in_a_hole(self) -> None:
        """TC-CLK-9: 1 and 3 pictures of the hole never come, as in two of the real drives. The clock finds out how many are missing, 0.3 seconds later every picture is timed right again."""
        for seconds in HOLES:
            for missing in (1, 3):
                with self.subTest(seconds=seconds, missing=missing):
                    self.check(HOLE[0] + seconds + COUNTED, SECONDS, held=(HOLE[0], seconds), gone_for_good=missing)

    def test_tc_clk_6_without_numbers(self) -> None:
        """TC-CLK-6: whoever looks at every picture need not count them."""
        clock, pictures = Beat(), stream(1)
        answers = [(picture, clock.when(picture.arrived)) for picture in pictures]
        self.assertLessEqual(wrong(answers, KNOWN, SECONDS), FEW)


class OldRuleTest(unittest.TestCase):
    """The rule until Race Car 9, to show that these tests can fail: a picture after a long gap was taken 37 ms earlier than it arrived, all others when they arrived."""

    def test_tc_clk_7_the_gap_says_nothing_on_a_slow_laptop(self) -> None:
        """TC-CLK-7: with 17 % of the pictures left out, the old rule times more than one picture in ten wrongly."""
        answers, last = [], None
        for picture in stream(1, left_out=0.17):
            late = last is not None and picture.arrived - last.arrived > 0.055
            answers.append((picture, picture.arrived - (LATE if late else 0.0)))
            last = picture
        self.assertGreater(wrong(answers, KNOWN, SECONDS), 10)


if __name__ == "__main__":
    unittest.main()