"""Steering with the hands (TC-HND): hand_eyes.py, hand_stick.py and hand_car.py. No window opens, no camera is opened, and nothing is ever sent to a real car.

The hands are drawn (drawn.py): a person with a face, arms and a shirt, in good and in bad light, with the noise of a cheap camera. Where the hands are is known, so it can be measured
how well they are found. THESE ARE NOT REAL HANDS: a real person in a real room is still to be tried.

Run only this file:  python -m unittest discover -s hand_steering -v
"""

import copy
import math
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tests")]
import helpers  # noqa: E402     comes first: from here on race_car.py knows only this laptop and never the real car
import drawn  # noqa: E402
import hand_camera as hcam  # noqa: E402
import hand_car as hc  # noqa: E402
import hand_eyes as he  # noqa: E402
import hand_sees  # noqa: E402
import hand_stick as hs  # noqa: E402
import hand_view as hv  # noqa: E402

mc = hc.mc

# =====================================================================
# CONSTANTS
# =====================================================================

FPS = 20.0                          # so many pictures a second the played camera gives. A real one gives 15 to 30
OFF = helpers.STOP                  # throttle off, wheels straight
LEFT_END, RIGHT_END = 0x00, 0xFF    # the steering byte when the wheels are all the way left, all the way right
STRAIGHT = 8                        # so far from 0x80 "straight" may be: the program knows how this car drives straight on
WHEEL, STICK = drawn.WHEEL, drawn.STICK
CM = drawn.F / drawn.W / STICK[2]   # one cm at the place of the hands, in shares of the width of the picture
LIFTED, LOWERED = -9.0, 9.0         # so far (cm) a person lifts and lowers the stick hand
PLACES = {1: (-8, LIFTED), 2: (-8, LOWERED), 3: (0, LIFTED), 4: (0, LOWERED), 5: (9, LIFTED), 6: (9, LOWERED), hs.R: (17, LOWERED)}      # where the stick hand goes for every gear: cm to the right, cm down

# =====================================================================
# PUBLIC
# =====================================================================


class EyesTest(unittest.TestCase):
    """Are the hands found where they are?"""

    def test_tc_hnd_1_finds_both_hands(self) -> None:
        """TC-HND-1: after 2 s in the circles it knows both hands and follows them: less than 1.5 cm off to the side on average 0.7, and their size (that is how forward and back are read) less than 9 % off.
        With long sleeves and bare arms, light and dark skin, in good light and with one small lamp."""
        for name, person in PERSONS.items():
            with self.subTest(name):
                play = Play(person).learned()
                sides, sizes = [], []
                for a, b in ((-8, 0), (6, 0), (0, -11.0), (3, 13.0), (-3, 0)):
                    left, right = (WHEEL[0] + a, WHEEL[1], WHEEL[2]), (STICK[0] - a, STICK[1], STICK[2] + b)
                    play.go(0.4, left, right)
                    play.stay(0.2)
                    self.assertNotIn(None, play.eyes.found, "a hand is not seen")
                    for hand, true, rest, begin in zip(play.eyes.found, (left, right), play.eyes.rest, (WHEEL, STICK)):
                        sides.append(abs(hs.aside(hand.x, hand.r, rest) - (true[0] - begin[0])))
                        sizes.append(abs(hand.r / rest.r * true[2] / begin[2] - 1))
                self.assertLess(max(sides), 1.5)
                self.assertLess(np.mean(sides), 0.7)
                self.assertLess(max(sizes), 0.09)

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

    def test_tc_hnd_31_hands_of_a_real_person(self) -> None:
        """TC-HND-31: the log of 29 Dec 2026, with drawn hands. While it steers, the wheel hand goes up 13 cm beside the wheel: it has not let go. Then both hands go down, and nothing is taken for them.
        They come back 11 cm beside the place where they were learned: 1.2 s later both are found, and each one is the right one. Before, they had to come back within 6 cm."""
        for name, person in PERSONS.items():
            with self.subTest(name):
                play, seen = Play(person).learned(), []
                look = lambda play=play, seen=seen: seen.append(play.eyes.hands[0] is not None)
                play.go(0.5, (-21.0, -8.0, 55.0), STICK, look)
                play.go(0.7, (-21.0, -8.0, 55.0), STICK, look)
                self.assertTrue(all(seen), "the wheel hand is up beside the wheel, and it is seen in only %d of %d pictures" % (sum(seen), len(seen)))
                play.go(0.3, (-20.0, 45.0, 60.0), (20.0, 45.0, 60.0))
                wrong = []
                play.go(1.5, None, None)
                play.go(1.5, None, None, lambda play=play, wrong=wrong: wrong.append(play.eyes.found != [None, None]))
                self.assertLessEqual(sum(wrong), 3, "something else is taken for the hands that are gone")
                left, right = (WHEEL[0] - 9, WHEEL[1] + 6, WHEEL[2]), (STICK[0] + 9, STICK[1] + 6, STICK[2])
                play.go(0.05, (left[0], 45.0, 55.0), (right[0], 45.0, 55.0))
                play.go(0.4, left, right)
                play.go(1.2, left, right)
                self.assertNotIn(None, play.eyes.hands, "a hand that came back is not found")
                for hand, true, rest, begin in zip(play.eyes.hands, (left, right), play.eyes.rest, (WHEEL, STICK)):
                    self.assertLess(abs(hs.aside(hand.x, hand.r, rest) - (true[0] - begin[0])), 2.0)

    def test_tc_hnd_35_never_the_face(self) -> None:
        """TC-HND-35: the videos of 29 Dec: the person leans over, and the stick jumped from the hand to the face (in 64 of 64 pictures with the old finder). Now the head is followed too. The stick hand is gone and the
        head is where the gears are: nothing is found. The hand is there as well: it is found, not the face. The person comes 1.35 times closer: the bigger hand is still found."""
        for name, person in PERSONS.items():
            for lean, near, hand in (((110, 10), 1.0, None), ((110, 10), 1.0, (9, 6)), ((70, 20), 1.35, (6, 0))):
                with self.subTest(name, lean=lean, near=near, hand=hand):
                    play, wrong, seen = Play(person).learned(), 0, 0
                    for i in range(50):
                        u = min(i / 25, 1.0)
                        play.person.lean, play.person.near = (lean[0] * u, lean[1] * u), 1 + (near - 1) * u
                        z = STICK[2] / play.person.near
                        true = hand and (STICK[0] + hand[0] * u, STICK[1] + hand[1] * u, z)
                        play.go(1 / FPS, (WHEEL[0], WHEEL[1], z), true)
                        q = play.eyes.found[1]
                        if i > 25 and q:
                            seen += 1
                            wrong += not hand or math.hypot(q.x - 0.5 - drawn.F * true[0] / z / drawn.W, q.y - play.eyes.high / 2 - drawn.F * true[1] / z / drawn.W) > 0.05
                    self.assertEqual(0, wrong, "the face is taken for the hand")
                    self.assertGreaterEqual(seen, 22 if hand else 0)
                    self.assertAlmostEqual(0.5 + lean[0] / drawn.W, play.eyes.head[0] / he.WIDE, delta=0.03)

    def test_tc_hnd_6_somebody_behind(self) -> None:
        """TC-HND-6: somebody with the same skin walks behind the person, once while the hands are learned and once while they drive: the hands stay where they are."""
        play = Play(dict(PERSONS["bare arms"], other=True)).learned()
        for _ in range(60):
            play.go(1 / FPS, WHEEL, STICK)
            for hand, rest in zip(play.eyes.found, play.eyes.rest):
                self.assertIsNotNone(hand)
                self.assertLess(math.hypot(hand.x - rest.x, hand.y - rest.y) * hs.FIST / rest.r, 2.5)

    def test_tc_hnd_7_light_changes(self) -> None:
        """TC-HND-7: the camera makes the picture a third darker and warmer while somebody drives: both hands are still found where they are."""
        play = Play(PERSONS["bare arms"]).learned()
        for i in range(60):
            play.person.gain, play.person.white = 1 - 0.33 * i / 59, np.array([1 - 0.1 * i / 59, 1, 1 + 0.1 * i / 59], np.float32)
            play.go(1 / FPS, WHEEL, STICK)
            self.assertNotIn(None, play.eyes.found)
        for hand, rest in zip(play.eyes.found, play.eyes.rest):
            self.assertLess(abs(hs.aside(hand.x, hand.r, rest)), 1.5)

    def test_tc_hnd_8_the_same_picture_again(self) -> None:
        """TC-HND-8: a camera that hangs gives the same picture again and again. That is no new picture: see() says False, and nothing counts as seen."""
        play = Play(PERSONS["bare arms"]).learned()
        img = play.person.picture(play.t, (WHEEL, STICK))
        self.assertTrue(play.eyes.see(img, play.t + 0.03))
        self.assertFalse(play.eyes.see(img, play.t + 0.06))

    def test_tc_hnd_9_markers_in_the_dark(self) -> None:
        """TC-HND-9: nearly dark, and a printed marker in each hand: places and sizes come from the markers, very exactly. Cards that are swapped do not count."""
        play = Play(dict(PERSONS["one small lamp"], light=0.12), cards=True).learned()
        self.assertEqual(["marker", "marker"], play.eyes.ways)
        play.go(0.4, (WHEEL[0] - 6, *WHEEL[1:]), (STICK[0], STICK[1], STICK[2] - 11.0))
        play.stay(0.1)
        wheel, stick = play.eyes.found
        self.assertAlmostEqual(-6, hs.aside(wheel.x, wheel.r, play.eyes.rest[0]), delta=0.6)
        self.assertAlmostEqual(STICK[2] / (STICK[2] - 11.0), stick.r / play.eyes.rest[1].r, delta=0.05)
        play.cards = (2, 1)
        play.stay(0.5)
        self.assertEqual([None, None], play.eyes.found, "the card of the wheel is now in the other hand, and it steers there")

    def test_tc_hnd_27_half_a_hand(self) -> None:
        """TC-HND-27: only a small part of a hand can be seen at the place where it was learned. That once broke off the part that looks for the hands: the learned size is a number of numpy, and it made the
        rays 64 bits long. Now the small part is found and measured (it is too small for a hand, so it does not count)."""
        field = np.full((180, 320), -3.0, np.float32)
        cv2.circle(field, (230, 110), 8, 2.0, -1)
        x, y, r, _ = he.fist(field, 230.0, 110.0, np.float64(16.0), 1.6)
        self.assertLess(math.hypot(x - 230, y - 110), 0.5)
        self.assertAlmostEqual(8.0, r, delta=1.0)


class StickTest(unittest.TestCase):
    """From places to wheel and gear."""

    def test_tc_hnd_10_all_gears(self) -> None:
        """TC-HND-10: the stick hand goes from N to all six gears and R and back, with drawn hands: every gear comes, no other one on the way, and in N there is none. In good light, and with bare arms when there is hardly
        any light: there the hand is as dark as the shirt behind it."""
        for name, person in (("good light", PERSONS["long sleeves"]), ("hardly any light", dict(seed=7, skin="olive", shirt="blue", light=0.15, sleeves=False))):
            play = Play(person).learned()
            for gear, (side, down) in PLACES.items():
                with self.subTest(name, gear=gear):
                    seen = play.shift(0.35, WHEEL, (STICK[0] + side, STICK[1] + down, STICK[2])) + play.shift(0.6, *play.now)
                    self.assertEqual([gear], sorted({q for q in seen if q}))
                    self.assertEqual(gear, seen[-1])
                    self.assertEqual(0, play.shift(0.35, WHEEL, STICK)[-1])

    def test_tc_hnd_11_trembling(self) -> None:
        """TC-HND-11: a hand that trembles exactly at the border between N and a gear does not switch to and fro. The same between two rows of gears."""
        for name, sides, ups in (("N and 3", (0.0, 0.0), (hs.INTO - 0.012, hs.INTO + 0.012)), ("3 and 5", (hs.WIDE / 2 - 0.009, hs.WIDE / 2 + 0.009), (0.115, 0.115))):
            with self.subTest(name):
                stick, gears = hs.Stick(), []
                stick.see(at(0.0, 0.0), 0.0)
                for i in range(120):
                    stick.see(at(sides[i % 2], ups[i // 4 % 2]), (i + 1) / FPS)
                    gears.append(stick.gear)
                self.assertEqual(1, sum(a != b for a, b in zip([0, *gears], gears)), gears)

    def test_tc_hnd_12_closer_is_not_sideways(self) -> None:
        """TC-HND-12: a hand that only comes closer to the camera also moves outwards in the picture. That must neither steer nor bring a gear."""
        wheel, stick = hs.Wheel(), hs.Stick()
        for i in range(40):
            deep = 0.25 * min(i / 10, 1.0)
            stick.see(place(0.0, deep), i / FPS)
            wheel.see(place(0.0, 0.3 * deep), REST, i / FPS)
        self.assertGreater(place(0.0, 0.25).x - REST.x, 0.05, "this test shows nothing: the hand does not move in the picture")
        self.assertEqual(0, stick.gear)
        self.assertEqual(0.0, wheel.turn)

    def test_tc_hnd_13_wheel(self) -> None:
        """TC-HND-13: 10 cm to the left = wheels all the way left at the car, 10 cm to the right = all the way right. Half the way is about a third: small turns are gentle. A little beside the middle is still straight on."""
        for side, turn, low, high in ((-10.5, 1.0, LEFT_END, LEFT_END), (10.5, -1.0, RIGHT_END, RIGHT_END), (0.6, 0.0, OFF - STRAIGHT, OFF + STRAIGHT), (-5.0, 0.33, 0x20, 0x76), (5.0, -0.33, 0x8A, 0xE0)):
            with self.subTest(side):
                you = Driver()
                you.hold(0.5)
                you.hold(1.0, side=side)
                self.assertAlmostEqual(turn, you.driver.wheel, delta=0.06)
                self.assertLessEqual(low, you.driver.steer)
                self.assertLessEqual(you.driver.steer, high)


class SafeTest(unittest.TestCase):
    """The car must stop, whatever happens. Here the real thread of Manual Car gets its keys from the hands, and the test moves the clock."""

    def test_tc_hnd_14_hands_not_seen(self) -> None:
        """TC-HND-14: the hands are not seen any more: 0.3 s later throttle off and wheels straight. Until then the car goes on, so one bad picture does not brake it."""
        you = Driver().drives()
        you.hold(0.25, seen=False, side=-6.0, gear=3)
        self.assertGreater(you.driver.gas, 0x88)
        you.hold(0.06, seen=False)
        self.assertEqual(OFF, you.driver.gas)
        you.hold(0.2, seen=False)
        self.assertAlmostEqual(OFF, you.driver.steer, delta=STRAIGHT)

    def test_tc_hnd_15_n_first(self) -> None:
        """TC-HND-15: at the start, and after the hands were gone, the car stands until the stick was in N once. A hand that comes back in a gear does not make it jump off."""
        you = Driver()
        you.hold(1.0, gear=3)
        self.assertEqual(OFF, you.driver.gas, "it drives off although the stick was never in N")
        you.drives()
        you.hold(0.5, seen=False)
        you.hold(1.0, gear=3)
        self.assertEqual(OFF, you.driver.gas, "it jumped off when the hand came back")
        you.drives()

    def test_tc_hnd_30_new_middle(self) -> None:
        """TC-HND-30: the person sits closer and further to the left than while the hands were learned (28 Dec). N is N at once, because the boxes stay where they are. Both hands held still for 1.5 s: here the wheel
        stands straight now. While the hands drive, the middle never moves."""
        camera, far = quiet_camera(), [he.Place(0.29, 0.345, 0.053, "hand"), he.Place(0.71, 0.345, 0.053, "hand")]
        near = [he.Place(0.20, 0.36, 0.066, "hand"), he.Place(0.66, 0.37, 0.080, "hand")]
        camera.on = True

        def show(hands: list, begin: float, seconds: float) -> float:
            """The camera sees the hands there for so long."""
            for i in range(round(seconds * FPS)):
                camera.eyes.found = hands
                with mock.patch.object(camera.eyes, "see", return_value=True):
                    camera.take(np.full((360, 640, 3), 90, np.uint8), begin + i / FPS)
            return begin + seconds

        camera.eyes.state, camera.eyes.rest = "FOLLOW", list(far)
        t = show(near, 10.0, 1.2)
        self.assertEqual((0, True), camera.order(t)[1:], "N never comes")
        self.assertNotEqual(0.0, camera.wheel.turn, "this test shows nothing: the wheel already stands straight")
        t = show(near, t, 1.0)
        self.assertEqual(0.0, camera.wheel.turn, "there is no new middle")
        t = show([near[0], near[1]._replace(y=0.23)], t, 0.5)
        self.assertGreater(camera.stick.gear, 0)
        camera.locked = False
        rest = list(camera.eyes.rest)
        show([near[0]._replace(x=0.25), near[1]._replace(y=0.23)], t, 3.0)
        self.assertEqual(rest, camera.eyes.rest, "the middle moved while the hands drove")

    def test_tc_hnd_32_the_hand_of_29_december(self) -> None:
        """TC-HND-32: places of the stick hand from the log of a real try on 29 Dec 2026. The person went up, down and to the side, and the gear stayed 0 in 10 of 12 lines, because only the size of the hand counted.
        Now every place that is clearly over or under N is a gear, and the places in the middle are N."""
        for x, y, r, gear in ((0.610, 0.472, 0.058, 2), (0.600, 0.501, 0.054, 2), (0.642, 0.526, 0.045, 2), (0.624, 0.276, 0.054, 1), (0.713, 0.446, 0.051, 4), (0.727, 0.341, 0.046, 0), (0.610, 0.323, 0.052, 0)):
            with self.subTest(x=x, y=y):
                stick = hs.Stick()
                for i in range(20):
                    stick.see(he.Place(0.71, 0.345, r, "hand") if i < 8 else he.Place(x, y, r, "hand"), i / FPS)
                self.assertEqual(gear, stick.gear)

    def test_tc_hnd_33_reverse(self) -> None:
        """TC-HND-33: R drives backwards with the slowest gear and steers. From 6 the hand slides over to R: the car does not go from forwards to backwards, the throttle is off until the hand was in N. The same from R to 6."""
        you = Driver().drives()
        you.hold(0.4)
        you.hold(0.5, gear=hs.R, side=-10.5)
        self.assertEqual((mc.BACK[0], LEFT_END), (you.driver.gas, you.driver.steer))
        for first, second in ((6, hs.R), (hs.R, 6)):
            with self.subTest(first=first):
                you.hold(0.4)
                you.hold(0.5, gear=first)
                self.assertNotEqual(OFF, you.driver.gas)
                you.hold(1.5, gear=second)
                self.assertEqual(OFF, you.driver.gas, "from one direction into the other while it drives")
                you.hold(0.4)
                you.hold(0.5, gear=second)
                self.assertNotEqual(OFF, you.driver.gas)

    def test_tc_hnd_16_keys_win(self) -> None:
        """TC-HND-16: a real key always wins: "arrow down" while the hands drive forwards drives backwards at once. After the key was let go the car stands, until the stick was in N."""
        you = Driver().drives()
        you.hold(0.02, mc.DOWN, gear=3)
        self.assertLess(you.driver.gas, 0x78)
        you.hold(0.02, mc.RIGHT, gear=3, side=-8.0)
        self.assertGreater(you.driver.steer, 0x50, "the hand steers against the key")
        self.assertEqual(OFF, you.driver.gas)
        you.hold(1.0, gear=3)
        self.assertEqual(OFF, you.driver.gas, "nobody presses a key any more, and it drives on")
        you.drives()

    def test_tc_hnd_17_space(self) -> None:
        """TC-HND-17: SPACE stops at the next look at the keys (0.01 s), also while the stick is in a gear, and the car stays where it is until the stick was in N."""
        you = Driver().drives()
        you.hold(0.01, mc.SPACE, gear=3)
        self.assertEqual((OFF, 1), (you.driver.gas, you.driver.stops))
        you.hold(1.5, gear=3)
        self.assertEqual(OFF, you.driver.gas)
        you.drives()

    def test_tc_hnd_18_nobody_looks(self) -> None:
        """TC-HND-18: another window lies in front, or the car's picture is older than 0.45 s: the hands do not drive. Then N first again."""
        for name, how in (("another window", dict(front=False)), ("no picture from the car", dict(road=False))):
            with self.subTest(name):
                you = Driver().drives()
                you.hold(0.48, gear=3, **how)
                self.assertEqual(OFF, you.driver.gas)
                you.hold(1.0, gear=3)
                self.assertEqual(OFF, you.driver.gas)
                you.drives()

    def test_tc_hnd_19_mistake_in_the_program(self) -> None:
        """TC-HND-19: the part that looks for the hands makes a mistake in the middle of a drive: no hands are seen any more, so the car stops. The mistake stands in the window, and the keys still drive."""
        play = Play(PERSONS["long sleeves"])
        camera, film = hcam.HandCamera("a film"), Camera(play, 40)
        with mock.patch.object(hc.cv2, "VideoCapture", return_value=film), mock.patch.object(camera.eyes, "see", side_effect=[True] * 5 + [ValueError("broken")]):
            camera.switch()
            self.assertTrue(wait(lambda: not camera.on), "it does not notice the mistake")
        self.assertIn("ValueError: broken", camera.word)
        self.assertIsNone(camera.order(time.perf_counter()))
        self.assertTrue(film.closed)
        camera.alive = False

    def test_tc_hnd_24_hands_go_somewhere_else(self) -> None:
        """TC-HND-24: in the middle of a drive both hands go down, only one goes down, or both go to the head: 0.5 s later the car stands, and it does not drive off again while they are away. At the head the
        camera still sees them, but a hand that is more than 10 cm higher has let go of the wheel."""
        for name, person, left, right in (("both down", "bare arms", None, None), ("one down", "dark skin", WHEEL, None), ("to the head", "long sleeves", (-6.0, -8.0, 50.0), (6.0, -8.0, 50.0))):
            with self.subTest(name):
                play, camera = Play(PERSONS[person]).learned(), quiet_camera()
                camera.eyes, camera.on = play.eyes, True
                you, drives = Driver(camera), []
                play.eyes = SimpleNamespace(see=camera.take)

                def look(play=play, you=you, drives=drives) -> None:
                    """Do the hands drive now?"""
                    with mock.patch.object(time, "perf_counter", lambda: play.t):
                        you.keys.front()
                    drives.append(you.keys.free and you.keys.gear > 0)
                play.go(0.5, WHEEL, STICK, look)
                play.go(0.4, WHEEL, (STICK[0], STICK[1] + LIFTED, STICK[2]), look)
                play.go(0.3, *play.now, look)
                self.assertTrue(drives[-1], "this test shows nothing: the hands did not drive")
                play.go(0.3, left or (-20.0, 45.0, 60.0), right or (20.0, 45.0, 60.0), look)
                play.go(0.5, left, right, look)
                drives.clear()
                play.go(2.5, left, right, look)
                self.assertEqual(0, sum(drives), f"it drives in {sum(drives)} of {len(drives)} pictures")


class ProgramTest(unittest.TestCase):
    """The camera of the laptop, the recording, and the whole program."""

    def test_tc_hnd_20_no_camera_without_the_button(self) -> None:
        """TC-HND-20: the camera of the laptop is not opened before the person says so, with C or with a click on the button. A click beside it does nothing. The next C closes it."""
        for name in ("key", "click"):
            with self.subTest(name), mock.patch.object(hc.cv2, "VideoCapture") as opened:
                film = opened.return_value = Camera(Play(PERSONS["long sleeves"]), 100000)
                camera = hcam.HandCamera("a film")
                you = Driver(camera)
                window = hc.Window(camera, you.keys)
                x0, y0, _, y1 = hv.BUTTON
                window.click(cv2.EVENT_LBUTTONDOWN, x0 + 20, y1 + 30)
                window.click(cv2.EVENT_MOUSEMOVE, x0 + 20, y0 + 20)
                you.look(0.2)
                time.sleep(0.15)
                opened.assert_not_called()
                if name == "key":
                    you.look(0.2, hc.KEY_C)              # held for a while: it counts once
                else:
                    window.click(cv2.EVENT_LBUTTONDOWN, x0 + 20, y0 + 20)
                self.assertTrue(wait(lambda: opened.called and camera.view is not None))
                self.assertFalse(film.closed)
                you.look(0.1)
                you.look(0.1, hc.KEY_C)
                self.assertTrue(wait(lambda: film.closed), "the camera stays on")
                camera.alive = False

    def test_tc_hnd_21_two_ways_to_the_camera(self) -> None:
        """TC-HND-21: Windows has two ways to a camera. When the first one gives no picture, the second one is tried; when none does, the program says so, closes the camera and goes on with the keys."""
        for good, word in ((cv2.CAP_DSHOW, ""), (cv2.CAP_MSMF, ""), (None, "NO PICTURE FROM THE LAPTOP'S CAMERA")):
            with self.subTest(good):
                made = []

                def way_to(_, way: int, good=good, made=made) -> mock.Mock:
                    """Takes the place of cv2.VideoCapture: only one way gives pictures."""
                    film = mock.Mock(way=way)
                    film.isOpened.return_value, film.read.return_value = True, (way == good, np.full((720, 1280, 3), 99, np.uint8))
                    made.append(film)
                    return film
                with mock.patch.object(hc.cv2, "VideoCapture", way_to), mock.patch.object(hcam, "WAIT_S", 0.1):
                    camera = quiet_camera()
                    camera.source = 0
                    camera.on = True
                    cap = camera.open()
                    self.assertEqual(good, cap and cap.way)
                    self.assertTrue(all(film.release.called for film in made if film is not cap), "a camera that is not used stays open")
                    if not good:
                        camera.look()
                        self.assertIn(word, camera.word)
                        self.assertFalse(camera.on)

    def test_tc_hnd_22_no_person_in_the_film(self) -> None:
        """TC-HND-22: the window shows the person, the saved film does not: whatever the laptop's camera sees, the saved picture stays exactly the same. While the hands are learned, while they drive, and when they are
        gone. The table says who drove and where the hands were."""
        play, camera = Play(PERSONS["long sleeves"]).learned(), quiet_camera()
        camera.eyes, camera.on = play.eyes, True
        keys = SimpleNamespace(free=True, gear=0, road=True, driver=None)
        window, saved, img = hc.Window(camera, keys), [], np.full((360, 640, 3), 90, np.uint8)
        for state, ago in (("HOLD", -60), ("FOLLOW", -60), ("FOLLOW", 60)):
            with self.subTest(state, ago=ago):
                camera.eyes.state, camera.t_seen, pictures = state, time.perf_counter() - ago, []
                for view in (play.eyes.view, np.random.default_rng(3).integers(0, 255, (360, 640, 3), np.uint8)):
                    camera.view = view
                    window.hud = None                    # its hands move by themselves
                    shown = window.draw(img, "READY", (255, 255, 255), ())
                    with mock.patch.multiple(hc.Film, camera=camera, keys=keys, window=window, __init__=lambda *_: None), mock.patch.object(hc.rc.Recording, "add", lambda _, img, clean, row: saved.append((clean, row))):
                        hc.Film().add(img, shown, ["kick=0", 0, 0, 0])
                    pictures.append((shown, saved[-1][0]))
                (one, clean), (two, clean_too) = pictures
                self.assertGreater((one != two).any(2).mean(), 0.03, "this test shows nothing: there is no person in the window")
                self.assertTrue(np.array_equal(clean, clean_too), "something of the person is in the film")
        self.assertRegex(saved[0][1][0], r"who=hands wheel_cm=\S+ stick_x=\S+ stick_up=\S+ stick=0")

    def test_tc_hnd_34_big_enough_for_a_hand(self) -> None:
        """TC-HND-34: a real fist fits into every box of the gears: the fists of the log of 29 Dec 2026 were 0.08 to 0.11 of the picture wide. All boxes lie inside the window, none over another one, and the wheel is
        bigger than a third of the window."""
        boxes = [[*hv.at(*q[:2]), *hv.at(*q[2:])] for q in (hs.box(*place_) for place_ in hs.ROWS)]
        for x0, y0, x1, y1 in boxes:
            self.assertGreaterEqual(min(x1 - x0, y1 - y0), 0.108 * hv.W)
            self.assertTrue(x0 >= hv.W / 2 and y0 >= 0 and x1 <= hv.W and y1 <= hv.H)
        for i, a in enumerate(boxes):
            for b in boxes[:i]:
                self.assertFalse(a[0] < b[2] - 0.01 and b[0] < a[2] - 0.01 and a[1] < b[3] - 0.01 and b[1] < a[3] - 0.01)
        self.assertGreater(2 * hv.WHEEL, hv.W / 3)

    def test_tc_hnd_36_says_what_the_car_sees(self) -> None:
        """TC-HND-36: a drive of the virtual car towards the cone and the person: both get their name before the car is there, at about the right distance. An empty road gets no name at all, and when
        the eyes fail the window goes on without names."""
        sys.path.append(str(HERE.parent / "virtual_car"))
        import car_view
        import game

        def drive(plan, i, second, speed=16.0):
            c, sees, said = game.Game(plan).cars[0], hand_sees.Sees(mc.ln.LENS, start=False), []
            eye = car_view.Eye(plan, 0)
            for n, cm in enumerate(np.arange(44, 14, -speed * hand_sees.EVERY_S)):      # just as often as the program itself looks
                c.put((i - round(cm / c.board.step)) % c.board.n)
                sees.put(cv2.imdecode(np.frombuffer(eye.see(second, c.pose()), np.uint8), cv2.IMREAD_COLOR), hand_sees.EVERY_S * n, speed)
                sees.next_look()
                said += [(word, far, cm) for word, far in sees.things(hand_sees.EVERY_S * n)]
            return sees, said

        plan = game.Plan(shape="bean", number=7, what="objects")
        places = dict(plan.signs())
        for name, word, second in (("cone", "CONE", 0.0), ("person", "PERSON", game.WAIT_S + game.WALK_S / 2)):
            with self.subTest(name):
                for speed in (16.0, 25.0):
                    _, said = drive(plan, places[name], second, speed)
                    right = [(far, cm) for w, far, cm in said if w == word]
                    self.assertLessEqual({w for w, _, _ in said}, {word, "OBJECT"})      # nothing gets a wrong name
                    self.assertGreater(max((cm for _, cm in right), default=0), 19)
                    self.assertLess(max(abs(far - cm) for far, cm in right), 12.0)
        for color, yes in (((30, 170, 235), True), ((150, 150, 155), False), ((40, 35, 35), False)):      # a yellow car; a grey shoe and a black one
            img = np.full((360, 640, 3), 225, np.uint8)
            cv2.rectangle(img, (300, 150), (380, 260), color, -1)
            self.assertEqual(yes, bool(hand_sees.painted(img, (300, 130, 380, 262))))
        empty = game.Plan(shape="bean", number=7)
        sees, said = drive(empty, places["cone"], 0.0)
        self.assertEqual([], said)
        with mock.patch.object(sees.reader, "read", side_effect=ValueError), mock.patch.object(sees.others, "look", side_effect=ValueError), mock.patch("builtins.print"):
            sees.look(*sees.new)
        self.assertEqual((None, None), (sees.reader, sees.others))
        sees.look(*sees.new)

    def test_tc_hnd_37_mirror(self) -> None:
        """TC-HND-37: the mirror at the top shows the person with a ring and a word at each hand, below it the names of what the car sees, the nearest first, and the word of the instruments. In the film that is
        saved the mirror is dark: only the rings."""
        play, you = Play(PERSONS["long sleeves"]).learned(), Driver()
        camera = you.camera
        you.hold(0.5, side=-4.0, gear=3)
        camera.eyes, camera.view, camera.t_seen = play.eyes, play.eyes.view, you.now
        camera.on = True
        x, y, w, h = hv.cockpit.MIRROR
        shown, person = {}, camera.view
        for photo in (True, False):
            for view in (person, np.zeros_like(person)):
                camera.view, out = view, np.zeros((hv.H, hv.W, 3), np.uint8)
                with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
                    hv.draw(out, camera, True, True, 20.0, photo, things=[("STOP", 31.0), ("CONE", 12.4)], word="HANDS DRIVE")
                words = [str(call.args[1]) for call in written.call_args_list]
                shown[photo, bool(view.any())] = out[y + 8:y + h - 8, x + 8:x + w - 8].copy()
                for word in ("WHEEL", "CONE", "12 cm", "STOP", "31 cm", "HANDS DRIVE"):
                    self.assertIn(word, words)
                self.assertLess(words.index("CONE"), words.index("STOP"))
        self.assertTrue((shown[False, True] == shown[False, False]).all())
        self.assertFalse((shown[True, True] == shown[True, False]).all())

    def test_tc_hnd_38_nothing_over_the_mirror(self) -> None:
        """TC-HND-38: without a picture of the car the word for it stands below the mirror and not over it, and before the hands are learned, when there is no mirror yet, the instruments write their word themselves."""
        play, you = Play(PERSONS["long sleeves"]).learned(), Driver()
        you.hold(0.5, road=False, side=-4.0)
        camera = you.camera
        camera.eyes, camera.view, camera.on = play.eyes, play.eyes.view, True
        window = hc.Window(camera, you.keys)
        with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
            window.draw(np.zeros((360, 640, 3), np.uint8), "NO PICTURE FROM THE CAR", (0, 0, 255), ())
        places = [call.args[3] for call in written.call_args_list if call.args[1] == "NO PICTURE FROM THE CAR"]
        self.assertEqual(1, len(places))
        self.assertGreater(places[0], hv.cockpit.MIRROR[1] + hv.cockpit.MIRROR[3])
        for eyes, seen, there in ((play.eyes, camera.view, True), (play.eyes, None, False), (SimpleNamespace(state="HOLD"), camera.view, False)):
            camera.eyes, camera.view = eyes, seen
            word = window.values("YOU DRIVE 3.0 s 0.5 laps", None)["word"]
            self.assertEqual((there, not there), (hv.mirrored(camera), bool(word)))

    def test_tc_hnd_28_practise_without_the_car(self) -> None:
        """TC-HND-28: no car is there, so no picture comes from it. The hands do not drive and the window says so, but wheel and gear stick follow the hands: the person can practise at home."""
        play, you = Play(PERSONS["long sleeves"]).learned(), Driver()
        you.hold(0.5, road=False, side=-4.0)
        you.hold(0.5, road=False, side=-4.0, gear=3)
        self.assertEqual((OFF, False), (you.driver.gas, you.keys.free))
        camera = you.camera
        camera.eyes, camera.view = play.eyes, play.eyes.view
        with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
            hc.Window(camera, you.keys).draw(np.zeros((360, 640, 3), np.uint8), "NO PICTURE", (0, 0, 255), ())
        said = " ".join(str(call.args[1]) for call in written.call_args_list)
        self.assertEqual(3, camera.stick.gear)
        for part in ("LEFT ", "THE HANDS DO NOT DRIVE", "you can practise"):
            self.assertIn(part, said)

    def test_tc_hnd_29_numbers_for_later(self) -> None:
        """TC-HND-29: with a real camera hands.txt says in numbers what happened: when the hands were learned, or why not, and how often both were seen. Only this file is written, no picture. A folder in which
        nothing may be written does no harm."""
        with tempfile.TemporaryDirectory() as folder:
            for name, home in (("good folder", Path(folder)), ("no such folder", Path(folder) / "nothing")):
                with self.subTest(name), mock.patch.object(hcam, "HERE", home):
                    play, camera = Play(PERSONS["long sleeves"]).learned(), quiet_camera()
                    camera.eyes, camera.on, camera.source = play.eyes, True, 0
                    play.eyes = SimpleNamespace(see=camera.take)
                    play.stay(2.5)
                    play.go(2.5, WHEEL, None)
                    self.assertGreater(camera.all, 0)
            self.assertEqual(["hands.txt"], [q.name for q in Path(folder).iterdir()])
            lines = (Path(folder) / "hands.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(3, len(lines), lines)
        self.assertRegex(lines[1], r"FOLLOW .* learned as hand/hand, .* both hands in (4\d) of \1 pictures")
        self.assertNotRegex(lines[2], r"both hands in (\d+) of \1 pictures")

    def test_tc_hnd_23_whole_program(self) -> None:
        """TC-HND-23: the program from the start to its end, only its window is played. C, hands down, fists into the circles, gear 3, wheel to the left: the car hears throttle and "left". The hands leave the picture:
        0.6 s later the throttle is off and stays off. Q: the end, the camera is closed. Every command that the car hears is a right one."""
        seen = whole_program()
        self.assertTrue(all(helpers.is_right(q.packet) for q in seen.car.heard), "a command with a mistake")
        before, driving, after = seen.car.between(0.0, seen.gear), seen.car.between(seen.gear, seen.gone), seen.car.between(seen.gone + 0.6)
        self.assertEqual({OFF}, {q.gas for q in before + after})
        self.assertGreater(max(q.gas for q in driving), 0x88)
        self.assertLess(min(q.steer for q in driving), 0x40)
        self.assertGreater(len(after), 20)
        self.assertTrue(seen.closed)
        self.assertIn("Saved: Drives", seen.said)

    def test_tc_hnd_25_printed_cards(self) -> None:
        """TC-HND-25: markers.png is ready to be printed: both cards are read, WHEEL on the left and GEAR STICK on the right, and on paper a marker is 6 cm wide."""
        sheet = cv2.imread(str(HERE / "markers.png"))
        self.assertIn(b"pHYs" + (11811).to_bytes(4, "big") * 2, (HERE / "markers.png").read_bytes(), "the file does not say that it has 300 dots per inch")
        wheel, stick = he.HandEyes().find_markers(sheet)
        self.assertLess(1 - wheel.x, 1 - stick.x, "the wrong name stands on the cards")
        for card in (wheel, stick):
            self.assertAlmostEqual(6.0, card.r / he.MARKER_R * sheet.shape[1] / 300 * 2.54, delta=0.05)

    def test_tc_hnd_26_other_cameras(self) -> None:
        """TC-HND-26: cameras with other pictures, 640 x 480 (higher than usual) and 1920 x 1080: the hands are learned, gear 3 comes, and the lifted hand is seen at the same height as in the usual picture."""
        usual = Play(PERSONS["long sleeves"]).learned()
        usual.go(0.4, WHEEL, (STICK[0], STICK[1] + LIFTED, STICK[2])).stay(0.3)
        for name, other in (("640 x 480", lambda img: cv2.copyMakeBorder(img, 0, 120, 0, 0, cv2.BORDER_REPLICATE)), ("1920 x 1080", lambda img: cv2.resize(img, (1920, 1080)))):
            with self.subTest(name):
                play = Play(PERSONS["long sleeves"])
                play.picture = lambda old=(None, None), real=play.picture, other=other: other(real(old))
                play.up()
                self.assertEqual("FOLLOW", play.eyes.state, play.eyes.hint)
                self.assertEqual(3, (play.shift(0.4, WHEEL, (STICK[0], STICK[1] + LIFTED, STICK[2])) + play.shift(0.3, *play.now))[-1])
                self.assertLess(abs(play.eyes.found[1].y - usual.eyes.found[1].y), 0.02, "the lifted hand is seen at another height")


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
REST = he.Place(0.71, 0.345, 0.052, "hand")              # a hand at rest, for the tests without pictures


def place(side: float, deep: float) -> he.Place:
    """Returns where a hand is in the picture that moved so many cm to the right and came closer (deep: logarithm of its size)."""
    r = REST.r * math.exp(deep)
    return he.Place(0.5 + ((REST.x - 0.5) / REST.r + side / hs.FIST) * r, REST.y, r, "hand")


def at(side: float, up: float) -> he.Place:
    """Returns where the stick hand is: so far to the right of the column of gear 3 and over the middle of N, in shares of the width of the picture."""
    return he.Place(hs.COLUMNS[1] + side, hs.N_AT - up, REST.r, "hand")


def wait(what, seconds: float = 8.0) -> bool:
    """Waits until what() is true. Returns False when it never was."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if what():
            return True
        time.sleep(0.01)
    return False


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

    def shift(self, seconds: float, left: tuple, right: tuple) -> list[int]:
        """Like go, and returns the gear after every picture."""
        self.stick, gears = getattr(self, "stick", None) or hs.Stick(), []

        def look() -> None:
            if self.eyes.found[1]:
                self.stick.see(self.eyes.found[1], self.t)
            gears.append(self.stick.gear)
        self.go(seconds, left, right, look)
        return gears


class Camera:
    """Takes the place of cv2.VideoCapture: gives the pictures of a Play. script(play, seconds since the first picture) moves the hands."""

    def __init__(self, play: Play, most: int, script=lambda play, t: None) -> None:
        """most: after so many pictures it gives no more."""
        self.play, self.left, self.script, self.closed, self.begin = play, most, script, False, None

    def isOpened(self) -> bool:  # noqa: N802
        """Is it on?"""
        return not self.closed

    def read(self) -> tuple[bool, np.ndarray | None]:
        """The next picture."""
        now = time.perf_counter()
        self.begin = now if self.begin is None else self.begin
        self.left -= 1
        self.play.t = now - self.begin
        old = self.play.now
        self.script(self.play, self.play.t)
        return (True, self.play.picture(old)) if self.left >= 0 else (False, None)

    def release(self) -> None:
        """Switches it off."""
        self.closed = True


def quiet_camera() -> hcam.HandCamera:
    """Returns the part that looks after the camera, without its thread."""
    with mock.patch.object(hcam.HandCamera, "start"):
        return hcam.HandCamera("no camera")


class Driver:
    """The real thread of Manual Car with the hands as its keyboard, but without running: the test holds hands and keys and moves the clock."""

    def __init__(self, camera: hcam.HandCamera | None = None) -> None:
        """The car stands, no key is held, the hands are not up."""
        self.camera, self.now, self.codes, self.window, self.road = camera or quiet_camera(), 100.0, set(), True, 100.0
        self.camera.t_seen = -9.0 if camera is None else self.camera.t_seen
        with mock.patch.object(mc.Hands, "start"), mock.patch.object(hc.HandKeys, "camera", self.camera, create=True):
            self.keys = hc.HandKeys()
            self.keys.camera = self.camera
            self.driver = hc.Driver(self.keys)
        self.driver.sock.close()
        self.keys.user = SimpleNamespace(GetAsyncKeyState=lambda k: 0x8000 if k in self.codes else 0, GetForegroundWindow=lambda: 1, GetWindowThreadProcessId=self.whose)

    def whose(self, _, number) -> None:
        """Which program owns the window in front? Ours, or number 0."""
        number._obj.value = os.getpid() if self.window else 0

    def hold(self, seconds: float, *keys: tuple, side: float = 0.0, gear: int = 0, seen: bool = True, front: bool = True, road: bool = True) -> "Driver":
        """Holds hands and keys like this for so long: side = the wheel hand, cm to the right; gear = where the stick is. Every third step the camera gives a picture."""
        self.codes, self.window = {code for key in keys for code in key}, front
        self.camera.on = True
        for i in range(round(seconds * 100)):
            self.now += 0.01
            if seen and i % 3 == 0:
                if self.now - self.camera.t_seen > hcam.GONE_S:
                    self.camera.wheel, self.camera.stick, self.camera.n_since = hs.Wheel(), hs.Stick(), None
                rest = he.Place(0.29, 0.345, 0.052, "hand")
                self.camera.wheel.see(he.Place(0.5 + ((rest.x - 0.5) / rest.r + side / hs.FIST) * rest.r, rest.y, rest.r, "hand"), rest, self.now)
                across, down = PLACES.get(gear, (0, 0))
                self.camera.stick.see(at(across * CM, -down * CM), self.now)
                self.camera.n_since = None if self.camera.stick.row else self.now if self.camera.n_since is None else self.camera.n_since
                self.camera.t_seen = self.now
            if road:
                self.driver.picture = 1, self.now
            with mock.patch.object(time, "perf_counter", lambda: self.now):
                self.driver.think(self.now, 0.01)
        return self

    def look(self, seconds: float, *keys: tuple) -> None:
        """Only the keys, the hands do nothing."""
        self.codes = {code for key in keys for code in key}
        for _ in range(round(seconds * 100)):
            self.keys.front()
        self.codes = set()

    def drives(self) -> "Driver":
        """N, then gear 3: now the hands must drive. Returns itself."""
        self.hold(0.5)
        self.hold(0.5, gear=3)
        assert self.driver.gas > 0x88, "the hands do not drive"
        return self


class Floor:
    """Takes the place of the car's camera: 25 pictures a second, always the same floor, so the car seems to stand."""

    def __init__(self) -> None:
        """Some paper with a pattern on it."""
        self.begin, self.on, self.ended = time.perf_counter(), True, False
        self.img = np.repeat(np.random.default_rng(1).integers(90, 200, (360, 640, 1), np.uint8), 3, axis=2)

    @property
    def n(self) -> int:
        """Returns the number of the newest picture."""
        return 1 + int((time.perf_counter() - self.begin) / 0.04)

    @property
    def t(self) -> float:
        """Returns when it came."""
        return self.begin + (self.n - 1) * 0.04


def whole_program() -> SimpleNamespace:
    """Runs main() with a played window, a played camera and a fake car. Returns what the car heard and when the hands did what."""
    from multiprocessing import shared_memory

    seen = SimpleNamespace(car=helpers.FakeCar(), gear=float("inf"), gone=float("inf"), closed=False, said="")
    memory, begin, play = shared_memory.SharedMemory(create=True, size=256), time.perf_counter(), Play(PERSONS["long sleeves"])

    def script(play: Play, t: float) -> None:
        """What the person does: hands down, up, into the circles until they are learned, then gear 3 and to the left, then away."""
        now = time.perf_counter()
        if camera().eyes.state != "FOLLOW":
            play.now = (None, None) if camera().eyes.state == "EMPTY" else (WHEEL, STICK)
            script.since = now
        elif now - script.since < 0.8:
            play.now = WHEEL, STICK
        elif now - script.since < 2.8:
            seen.gear = min(seen.gear, now)
            u = min((now - script.since - 0.8) / 0.4, 1.0)
            play.now = (WHEEL[0] - 11.0 * u, *WHEEL[1:]), (STICK[0], STICK[1] + LIFTED * u, STICK[2])
        else:
            seen.gone = min(seen.gone, now)
            play.now = None, None

    def camera() -> hcam.HandCamera:
        """The camera part of the running program."""
        return hc.HandKeys.camera

    def key(_: int) -> int:
        """Takes the place of cv2.waitKey, and holds the key C for a moment."""
        now = time.perf_counter()
        key.first = getattr(key, "first", now)
        memory.buf[hc.KEY_C[0]] = 0.5 < now - key.first < 0.7
        return ord("q") if now - seen.gone > 2.0 or now - begin > 60 else 255

    film = Camera(play, 100000, script)
    arguments = [sys.argv[0], "no camera", *map(str, seen.car.address), memory.name, "a film"]
    nothing = dict(on_screen=lambda: None, first_in_line=lambda *_: None, only_one=lambda: None, told_to_close=lambda _: False, when_black_window_closes=lambda _: None)
    kept = {name: getattr(mc, name) for name in ("TITLE", "Keys", "Hands", "arrows")}, {name: getattr(mc.rc, name) for name in ("TITLE", "HERE", "draw", "Recording", "WIDE", "HIGH")}
    try:
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys, "argv", arguments), mock.patch("builtins.print") as said, mock.patch.object(hc, "HERE", Path(folder)), \
                mock.patch.multiple(mc.rc, CAR=seen.car.address, Camera=lambda *_: Floor(), Doctor=lambda _: SimpleNamespace(text=("NO PICTURE", ""), on=True), **nothing), \
                mock.patch.multiple(mc.cv2, VideoCapture=lambda *_: film, waitKey=key, imshow=lambda *_: None, setMouseCallback=lambda *_: None, getWindowProperty=lambda *_: 1.0, destroyAllWindows=lambda: None):
            hc.main()
            seen.said = " ".join(str(q.args[0]) for q in said.call_args_list)
        seen.closed = film.closed
    finally:
        for place_, names in zip((mc, mc.rc), kept):     # main() has put its own parts into Manual Car
            vars(place_).update(names)
        memory.close()
        memory.unlink()
        time.sleep(0.1)
        seen.car.close()
    return seen


if __name__ == "__main__":
    unittest.main()
