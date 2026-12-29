"""Steering with the hands (TC-HND): hand_eyes.py, hand_stick.py and hand_car.py. No window opens, no camera is opened, and nothing is ever sent to a real car.

The hands are drawn (drawn.py): a person with a face, arms and a shirt, in good and in bad light, with the noise of a cheap camera. Where the hands are is known, so it can be measured
how well they are found. THESE ARE NOT REAL HANDS: a real person in a real room is still to be tried. A drawn fist looks smaller to the networks than a real one (SEEN), so it moves less far here.

Run only this file:  python -m unittest discover -s hand_steering -v
"""

import math
import os
import re
import shutil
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
import hand_points as hp  # noqa: E402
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
SEEN = 0.65                         # the networks see a drawn fist so much smaller than it is drawn (measured)
UP, STEP = 8.0, 8.5                 # so far (cm) a person lifts the stick hand for a gear, and moves it to the next column
SPOTS = {0: (0, 0), **{gear: (STEP * (column - 1), UP * row) for (column, row), gear in hs.ROWS.items()}}      # where the stick hand goes for every gear: cm to the right and up, from N

# =====================================================================
# PUBLIC
# =====================================================================


class EyesTest(unittest.TestCase):
    """The hands are found in the picture, and each is known."""

    def test_tc_hnd_1_finds_both_hands(self) -> None:
        """TC-HND-1: nothing is learned first, and both hands are found while they move: with sleeves and bare arms, light and dark skin, wood behind them. On average 1 cm beside their place at most; in the light of
        one small lamp still in every fourth picture."""
        for name, person in PERSONS.items():
            with self.subTest(name):
                play, both, off = Play(person), [], []
                for i in range(40):
                    a = 2 * math.pi * i / 40
                    left, right = (WHEEL[0] + 8 * math.sin(a), *WHEEL[1:]), (STICK[0] + 8 * math.cos(a), STICK[1] + 9 * math.sin(a), STICK[2])
                    play.now = left, right
                    play.go(1 / FPS, left, right)
                    found = play.camera.eyes.found
                    both.append(None not in found)
                    off += [((q.x - 0.5) / CM - h[0], (q.y - drawn.H / drawn.W / 2) / CM - h[1]) for q, h in zip(found, play.now) if q]
                self.assertGreaterEqual(np.mean(both), 0.25 if name == "one small lamp" else 0.65)
                self.assertLess(np.std(off, axis=0).max(), 1.0)
                self.assertEqual((21, 2), next(q for q in play.camera.eyes.found if q).points.shape)

    def test_tc_hnd_2_takes_hold_anywhere(self) -> None:
        """TC-HND-2: both hands take hold where they are held still, wherever that is: wheel straight, stick in N, in less than a second. A hand that still moves takes
        hold of nothing. With one hand alone nothing begins, and the window says which one is missing."""
        wheel = hs.Wheel()
        self.assertFalse(any(wheel.see(place(1.0 * i), i / FPS) for i in range(20)), "it took hold while the hand moved")
        for left, right in ((WHEEL, STICK), ((-22.0, -6.0, 55.0), (8.0, 9.0, 55.0)), ((-12.0, 8.0, 48.0), (20.0, -4.0, 60.0))):
            with self.subTest(left=left):
                play = Play(PERSONS["long sleeves"])
                play.now = left, right
                play.stay(0.8)
                self.assertEqual("FOLLOW", play.camera.eyes.state)
                turn, gear = play.camera.order(play.t)[:2]
                self.assertLess(abs(turn), 0.05)
                self.assertEqual(0, gear)
        for left, right, missing in ((WHEEL, None, "RIGHT"), (None, STICK, "LEFT")):
            with self.subTest(missing=missing):
                play = Play(PERSONS["long sleeves"])
                play.now = left, right
                play.stay(1.5)
                self.assertEqual("LOOK", play.camera.eyes.state)
                self.assertIsNone(play.camera.order(play.t))
                self.assertIn(missing, hv.advice(play.camera)[0])

    def test_tc_hnd_5_a_hand_goes_away(self) -> None:
        """TC-HND-5: a hand leaves the picture: it is not seen any more, and the other hand is not taken for it, also when that one has gone a little over the middle of the picture."""
        for gone in (0, 1):
            with self.subTest(gone=gone):
                play = Play(PERSONS["bare arms"]).ready()
                near = [(3.0, 5.0, 55.0), (-3.0, 5.0, 55.0)]      # over the middle, on the side of the other one
                near[gone] = play.now[gone]
                play.go(0.6, *near)
                near[gone] = None
                play.go(0.8, *near)
                self.assertIsNone(play.camera.eyes.found[gone])
                self.assertIsNotNone(play.camera.eyes.found[1 - gone])

    def test_tc_hnd_35_never_the_face(self) -> None:
        """TC-HND-35: a face is no hand. The videos of 29 Dec: the stick jumped from the hand to the face. Here nobody holds a hand up, and the person leans over and comes closer: nothing is ever found."""
        for name, person in PERSONS.items():
            with self.subTest(name):
                play = Play(person)
                for i in range(20):
                    play.person.lean, play.person.near = (3.0 * i, 0.0), 1.0 + 0.02 * i
                    play.go(1 / FPS, None, None)
                    self.assertEqual([None, None], play.camera.eyes.found)

    def test_tc_hnd_6_somebody_far_behind(self) -> None:
        """TC-HND-6: a very small hand belongs to somebody far behind: it does not count."""
        eyes = he.HandEyes()
        hands = [hand.points * 640 for hand in (spread(0.3, 0.3, 0.05), spread(0.7, 0.3, 0.008))]
        eyes.points = SimpleNamespace(look=lambda _: [SimpleNamespace(at=q) for q in hands])
        eyes.see(np.full((360, 640, 3), 90, np.uint8), 0.0)
        self.assertIsNotNone(eyes.found[0])
        self.assertIsNone(eyes.found[1])

    def test_tc_hnd_7_light_changes(self) -> None:
        """TC-HND-7: the camera makes the picture a third darker and warmer while somebody drives: both hands are still found where they are."""
        play = Play(PERSONS["long sleeves"]).ready()
        old = play.camera.eyes.found
        play.person.gain, play.person.white = 0.66, np.float32([0.85, 1.0, 1.12])
        play.stay(0.5)
        for a, b in zip(old, play.camera.eyes.found):
            self.assertLess(math.dist(a[:2], b[:2]) / CM, 1.5)

    def test_tc_hnd_8_the_same_picture_again(self) -> None:
        """TC-HND-8: a camera that hangs gives the same picture again and again. That is no new picture: see() says False, and nothing counts as seen."""
        play = Play(PERSONS["long sleeves"]).ready()
        img = play.picture()
        self.assertTrue(play.camera.eyes.see(img, play.t + 0.05))
        self.assertFalse(play.camera.eyes.see(img, play.t + 0.10))
        play.camera.take(img, play.t + 5.0)
        self.assertIsNone(play.camera.order(play.t + 5.0))

    def test_tc_hnd_39_the_two_networks(self) -> None:
        """TC-HND-39: both files lie in the project with their licence, and they are read in a folder with a Hebrew name too."""
        self.assertIn("Apache License", (hp.MODELS / "LICENSE").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder) / "\u05d9\u05d3\u05d9\u05d9\u05dd"
            shutil.copytree(hp.MODELS, home)
            self.assertEqual([], hp.HandPoints(home).look(np.full((360, 640, 3), 90, np.uint8)))


class StickTest(unittest.TestCase):
    """From places to wheel and gear."""

    def test_tc_hnd_10_all_gears(self) -> None:
        """TC-HND-10: the stick hand goes from N to all six gears and R and back, with drawn hands: every gear comes, no other one on the way, and in N there is none. With bare arms three of them, that saves time."""
        for name in ("long sleeves", "bare arms"):
            play = Play(PERSONS[name]).ready()
            for gear, (side, up) in SPOTS.items() if name == "long sleeves" else ((2, SPOTS[2]), (5, SPOTS[5]), (hs.R, SPOTS[hs.R])):
                with self.subTest(name, gear=gear):
                    seen = play.shift(side, 0) + play.shift(side, up)
                    self.assertEqual([gear] if gear else [], sorted({q for q in seen if q}))
                    self.assertEqual(gear, seen[-1])
                    self.assertEqual(0, (play.shift(side, 0) + play.shift(0, 0))[-1])

    def test_tc_hnd_11_trembling(self) -> None:
        """TC-HND-11: a hand that trembles exactly at the border between N and a gear does not switch to and fro. The same between two columns of gears."""
        for name, sides, ups in (("N and 3", (0.0, 0.0), (hs.INTO - 0.4, hs.INTO + 0.4)), ("3 and 5", (STEP / 2 - 0.4, STEP / 2 + 0.4), (UP, UP))):
            with self.subTest(name):
                stick, gears = taken(hs.Stick()), []
                for i in range(120):
                    gears.append(stick.see(place(sides[i % 2], ups[i // 4 % 2]), 1.0 + i / FPS))
                self.assertLessEqual(sum(a != b for a, b in zip([0, *gears], gears)), 1, gears)

    def test_tc_hnd_12_closer_is_not_sideways(self) -> None:
        """TC-HND-12: a hand that only comes closer to the camera also moves outwards in the picture. That must neither steer nor bring a gear."""
        wheel, stick = taken(hs.Wheel()), taken(hs.Stick())
        for i in range(60):
            deep = 0.25 * min(i / 30, 1.0)
            stick.see(place(deep=deep), 1.0 + i / FPS)
            wheel.see(place(deep=0.3 * deep), 1.0 + i / FPS)
        self.assertGreater(place(deep=0.25).x - REST.x, 0.05, "this test shows nothing: the hand does not move in the picture")
        self.assertEqual(0, stick.gear)
        self.assertEqual(0.0, wheel.turn)

    def test_tc_hnd_13_wheel(self) -> None:
        """TC-HND-13: 10 cm to the left = wheels all the way left at the car, 10 cm to the right = all the way right. Half the way is about a third: small turns are gentle. A little beside the middle is still straight on."""
        for side, turn, low, high in ((-10.5, 1.0, LEFT_END, LEFT_END), (10.5, -1.0, RIGHT_END, RIGHT_END), (0.6, 0.0, OFF - STRAIGHT, OFF + STRAIGHT), (-5.0, 0.33, 0x20, 0x76), (5.0, -0.33, 0x8A, 0xE0)):
            with self.subTest(side):
                you = Driver()
                you.hold(0.7)
                you.hold(1.0, side=side)
                self.assertAlmostEqual(turn, you.driver.wheel, delta=0.06)
                self.assertLessEqual(low, you.driver.steer)
                self.assertLessEqual(you.driver.steer, high)

    def test_tc_hnd_32_the_gear_stays(self) -> None:
        """TC-HND-32: a stick stays where it was left (wish of 29 Dec 2026). In gear 3 the stick hand is taken away, goes quickly down, or comes back somewhere else: the gear stays 3. From the new place it is moved as before."""
        for name, away in (("not seen", None), ("goes down", place(3.0, -22.0))):
            with self.subTest(name):
                stick, t = taken(hs.Stick()), 1.0
                for i in range(12):
                    stick.see(place(0.0, UP), t + i / FPS)
                self.assertEqual(3, stick.gear)
                t += 0.6
                for i in range(40):
                    if away:
                        stick.see(away, t + i / FPS)
                    self.assertEqual(3, stick.gear)
                t += 3.0
                for i in range(20):                      # back, 12 cm beside and 5 cm lower than before
                    self.assertEqual(3, stick.see(place(12.0, UP - 5.0), t + i / FPS))
                for i in range(20):                      # and from there the usual way down to N
                    stick.see(place(12.0, UP - 5.0 - 0.75 * hs.DEEP), t + 1.0 + i / FPS)
                self.assertEqual(0, stick.gear)


class SafeTest(unittest.TestCase):
    """The car must stop, whatever happens. Here the real thread of Manual Car gets its keys from the hands, and the test moves the clock."""

    def test_tc_hnd_14_wheel_hand_not_seen(self) -> None:
        """TC-HND-14: the wheel hand is not seen any more: 0.4 s later throttle off and wheels straight. Until then the car goes on, so one bad picture does not brake it. Without the stick hand it drives on in its gear."""
        you = Driver().drives()
        you.hold(3.0, gear=3, stick=False)
        self.assertGreater(you.driver.gas, 0x88, "it stopped although the left hand holds the wheel")
        you.hold(0.35, seen=False)
        self.assertGreater(you.driver.gas, 0x88)
        you.hold(0.10, seen=False)
        self.assertEqual(OFF, you.driver.gas)
        you.hold(0.2, seen=False)
        self.assertAlmostEqual(OFF, you.driver.steer, delta=STRAIGHT)

    def test_tc_hnd_15_after_a_pause(self) -> None:
        """TC-HND-15: the hands were gone for a second: held still again, the car goes on in its gear. After more than 3 s it stands until the stick was in N once: it never jumps off by surprise."""
        you = Driver().drives()
        you.hold(1.0, seen=False)
        self.assertEqual(OFF, you.driver.gas)
        you.hold(0.2, gear=3)
        self.assertEqual(OFF, you.driver.gas, "the hand has not taken hold yet")
        you.hold(0.5, gear=3)
        self.assertGreater(you.driver.gas, 0x88)
        you.hold(4.0, seen=False)
        you.hold(1.0, gear=3)
        self.assertEqual(OFF, you.driver.gas, "it jumped off when the hand came back")
        you.hold(0.6)
        you.hold(0.5, gear=3)
        self.assertGreater(you.driver.gas, 0x88)

    def test_tc_hnd_33_reverse(self) -> None:
        """TC-HND-33: R drives backwards with the slowest gear and steers. From 6 the hand slides over to R: the car does not go from forwards to backwards, the throttle is off until the hand was in N. The same from R to 6."""
        you = Driver().drives()
        you.hold(0.4)
        you.hold(0.3, over=hs.R)
        you.hold(0.6, gear=hs.R, side=-10.5)
        self.assertEqual((mc.BACK[0], LEFT_END), (you.driver.gas, you.driver.steer))
        for first, second in ((6, hs.R), (hs.R, 6)):
            with self.subTest(first=first):
                you.hold(0.4, over=first)
                you.hold(0.5, gear=first)
                self.assertNotEqual(OFF, you.driver.gas)
                you.hold(1.5, gear=second)
                self.assertEqual(OFF, you.driver.gas, "from one direction into the other while it drives")
                you.hold(0.4, over=second)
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
        """TC-HND-24: in the middle of a drive both hands go down, only the wheel hand goes down, or both go to the head: 0.7 s later the car stands, and it does not drive off again while they are away. At the head the
        camera still sees them, but a hand that is so much higher has let go of the wheel."""
        for name, left, right in (("both down", None, None), ("the wheel hand down", None, STICK), ("to the head", (-6.0, -10.0, 50.0), (6.0, -10.0, 50.0))):
            with self.subTest(name):
                play = Play(PERSONS["long sleeves"]).ready()
                you, drives = Driver(play.camera), []

                def look(play=play, you=you, drives=drives) -> None:
                    """Do the hands drive now?"""
                    with mock.patch.object(time, "perf_counter", lambda: play.t):
                        you.keys.front()
                    drives.append(you.keys.free and you.keys.gear > 0)
                play.stay(0.4, look)
                play.shift(0, UP, look)
                self.assertTrue(drives[-1], "this test shows nothing: the hands did not drive")
                play.go(0.2, left or (-20.0, 45.0, 60.0), right or (20.0, 45.0, 60.0), look)
                play.go(0.5, left, right, look)
                drives.clear()
                play.go(0.25 if name == "to the head" else 2.0, left, right, look)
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
        """TC-HND-22: the window shows the person, the saved film does not: whatever the laptop's camera sees, the saved picture stays exactly the same. Before the hands have taken hold, while they drive, and when they
        are gone. The table says who drove and where the hands were."""
        you = Driver()
        you.hold(0.7)
        camera, keys, saved, img = you.camera, SimpleNamespace(free=True, gear=0, road=True, driver=None), [], np.full((360, 640, 3), 90, np.uint8)
        window = hc.Window(camera, keys)
        person = Play(PERSONS["long sleeves"]).ready().camera.view
        for state, ago in (("LOOK", 0), ("FOLLOW", 0), ("FOLLOW", 60)):
            with self.subTest(state, ago=ago):
                camera.eyes.state, pictures = state, []
                for view in (person, np.random.default_rng(3).integers(0, 255, (360, 640, 3), np.uint8)):
                    camera.view = view
                    window.hud = None                    # its hands move by themselves
                    with mock.patch.object(time, "perf_counter", lambda ago=ago: camera.t_seen + ago):
                        shown = window.draw(img, "READY", (255, 255, 255), ())
                        with mock.patch.multiple(hc.Film, camera=camera, keys=keys, window=window, __init__=lambda *_: None), mock.patch.object(hc.rc.Recording, "add", lambda _, img, clean, row: saved.append((clean, row))):
                            hc.Film().add(img, shown, ["kick=0", 0, 0, 0])
                    pictures.append((shown, saved[-1][0]))
                (one, clean), (two, clean_too) = pictures
                self.assertGreater((one != two).any(2).mean(), 0.03, "this test shows nothing: there is no person in the window")
                self.assertTrue(np.array_equal(clean, clean_too), "something of the person is in the film")
        self.assertRegex(saved[0][1][0], r"who=hands wheel_cm=\S+ stick_x=\S+ stick_up=\S+ stick=0")

    def test_tc_hnd_34_the_road_stays_free(self) -> None:
        """TC-HND-34: while the hands drive, wheel, gears and mirror cover less than a sixth of the window, and nothing of the middle, where the road is (wish of 29 Dec 2026: "it hides half of the screen")."""
        you = Driver()
        you.hold(0.7)
        you.hold(0.5, gear=3)
        empty = np.full((hv.H, hv.W, 3), 90, np.uint8)
        with mock.patch.object(time, "perf_counter", lambda: you.now):
            covered = (hv.draw(empty.copy(), you.camera, True, True, 20.0) != empty).any(2)
        self.assertLess(covered.mean(), 1 / 6)
        self.assertFalse(covered[200:, 350:950].any())
        spots, middle = hv.cockpit.lanes()
        self.assertEqual({1, 2, 3, 4, 5, 6, hs.R}, set(spots))
        self.assertTrue(covered[int(middle), int(spots[1][0])] and covered[hv.WHEEL_AT[1], hv.WHEEL_AT[0]])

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
        """TC-HND-37: the mirror at the top shows the person with the points and a word at each hand, below it the names of what the car sees, the nearest first, and the word of the instruments. In the film that is
        saved the mirror is dark: only the points."""
        you = Driver()
        you.hold(0.7)
        you.hold(0.5, side=-4.0, gear=3)
        x, y, w, h = hv.cockpit.MIRROR
        shown, person = {}, Play(PERSONS["long sleeves"]).ready().camera.view
        for photo in (True, False):
            for view in (person, np.zeros_like(person)):
                you.camera.view, out = view, np.zeros((hv.H, hv.W, 3), np.uint8)
                with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
                    hv.draw(out, you.camera, True, True, 20.0, photo, things=[("STOP", 31.0), ("CONE", 12.4)], word="HANDS DRIVE")
                words = [str(call.args[1]) for call in written.call_args_list]
                shown[photo, bool(view.any())] = out[y + 8:y + h - 8, x + 8:x + w - 8].copy()
                for word in ("WHEEL", "GEAR 3", "CONE", "12 cm", "STOP", "31 cm", "HANDS DRIVE"):
                    self.assertIn(word, words)
                self.assertLess(words.index("CONE"), words.index("STOP"))
        self.assertTrue((shown[False, True] == shown[False, False]).all())
        self.assertFalse((shown[True, True] == shown[True, False]).all())

    def test_tc_hnd_38_nothing_over_the_mirror(self) -> None:
        """TC-HND-38: without a picture of the car the word for it stands below the mirror and not over it, and before the hands have taken hold, when there is no mirror yet, the instruments write their word themselves."""
        you = Driver()
        you.hold(0.7, road=False)
        camera, window = you.camera, hc.Window(you.camera, you.keys)
        with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
            window.draw(np.zeros((360, 640, 3), np.uint8), "NO PICTURE FROM THE CAR", (0, 0, 255), ())
        places = [call.args[3] for call in written.call_args_list if call.args[1] == "NO PICTURE FROM THE CAR"]
        self.assertEqual(1, len(places))
        self.assertGreater(places[0], hv.cockpit.MIRROR[1] + hv.cockpit.MIRROR[3])
        view = camera.view
        for state, seen, there in (("FOLLOW", view, True), ("FOLLOW", None, False), ("LOOK", view, False)):
            camera.eyes.state, camera.view = state, seen
            word = window.values("YOU DRIVE 3.0 s 0.5 laps", None)["word"]
            self.assertEqual((there, not there), (hv.mirrored(camera), bool(word)))

    def test_tc_hnd_28_practise_without_the_car(self) -> None:
        """TC-HND-28: no car is there, so no picture comes from it. The hands do not drive and the window says so, but wheel and gear stick follow the hands: the person can practise at home."""
        you = Driver()
        you.hold(0.7, road=False)
        you.hold(0.5, road=False, side=-6.0, gear=3)
        self.assertEqual((OFF, False), (you.driver.gas, you.keys.free))
        with mock.patch.object(time, "perf_counter", lambda: you.now), mock.patch.object(hv.ui, "text", wraps=hv.ui.text) as written:
            hc.Window(you.camera, you.keys).draw(np.zeros((360, 640, 3), np.uint8), "NO PICTURE", (0, 0, 255), ())
        said = " ".join(str(call.args[1]) for call in written.call_args_list)
        self.assertEqual(3, you.camera.stick.gear)
        for part in ("LEFT ", "THE HANDS DO NOT DRIVE", "you can practise"):
            self.assertIn(part, said)

    def test_tc_hnd_29_numbers_for_later(self) -> None:
        """TC-HND-29: with a real camera hands.txt says in numbers what happened: when the hands took hold and how often both were seen. Only this file is written, no picture. A folder in which nothing may be written
        does no harm."""
        with tempfile.TemporaryDirectory() as folder:
            for name, home in (("good folder", Path(folder)), ("no such folder", Path(folder) / "nothing")):
                with self.subTest(name), mock.patch.object(hcam, "HERE", home):
                    you = Driver()
                    you.camera.source = 0
                    you.hold(3.0)
                    you.hold(2.5, stick=False)
            self.assertEqual(["hands.txt"], [q.name for q in Path(folder).iterdir()])
            lines = (Path(folder) / "hands.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(4, len(lines), lines)
        self.assertRegex(lines[2], r"FOLLOW .* both hands in (\d+) of \1 pictures")
        self.assertNotRegex(lines[3], r"both hands in (\d+) of \1 pictures")

    def test_tc_hnd_23_whole_program(self) -> None:
        """TC-HND-23: the program from the start to its end, only its window is played. C, both fists up, gear 3, wheel to the left: the car hears throttle and "left". The hands leave the picture:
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

    def test_tc_hnd_26_other_cameras(self) -> None:
        """TC-HND-26: cameras with other pictures, 640 x 480 (higher than usual) and 1920 x 1080: both hands take hold, and gear 3 comes."""
        for name, other in (("640 x 480", lambda img: cv2.copyMakeBorder(img, 0, 120, 0, 0, cv2.BORDER_REPLICATE)), ("1920 x 1080", lambda img: cv2.resize(img, (1920, 1080)))):
            with self.subTest(name):
                play = Play(PERSONS["long sleeves"])
                play.picture = lambda old=(None, None), real=play.picture, other=other: other(real(old))
                play.ready()
                self.assertEqual(3, play.shift(0, UP)[-1])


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
REST = he.Place(0.71, 0.345, 0.052, None)              # a hand at rest, for the tests without pictures


def spread(x: float, y: float, r: float) -> he.Place:
    """Returns a hand with 21 points, its middle there and half as wide as r: shares of the width of the picture."""
    fingers = [(0.0, 1.2)] + [((k - 2) * 0.45, 0.2 - 0.4 * n) for k in range(5) for n in range(1, 5)]
    at = np.float32(fingers)
    at -= (at[0] + at[list(hp.KNUCKLES)].mean(0)) / 2
    return he.Place(x, y, r, np.float32([x, y]) + at * r / hp.middle(at)[2])


def place(side: float = 0.0, up: float = 0.0, deep: float = 0.0, rest: he.Place = REST) -> he.Place:
    """Returns where a hand is in the picture that moved so many cm to the right and up and came closer (deep: logarithm of its size)."""
    r = rest.r * math.exp(deep)
    return he.Place(0.5 + ((rest.x - 0.5) / rest.r + side / hs.FIST) * r, rest.y - up / hs.FIST * r, r)


def taken(what):
    """Returns this wheel or stick, held by a hand at rest since second 0; now it is second 1."""
    for i in range(round(FPS)):
        what.see(REST, i / FPS)
    return what


def wait(what, seconds: float = 8.0) -> bool:
    """Waits until what() is true. Returns False when it never was."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        if what():
            return True
        time.sleep(0.01)
    return False


class Play:
    """A drawn person who does what the test says, and the program's camera part that looks at it."""

    def __init__(self, person: dict) -> None:
        """The hands are down."""
        self.person, self.camera, self.t, self.now = drawn.Person(**person), quiet_camera(), 0.0, (None, None)
        self.camera.on = True

    def go(self, seconds: float, left: tuple | None, right: tuple | None, each=lambda: None) -> "Play":
        """Moves both hands to these places, and shows every picture on the way to the camera part. None = out of the picture, at once. Returns itself."""
        begin, n = self.now, max(round(seconds * FPS), 1)
        for i in range(1, n + 1):
            u = i / n
            u = u * u * (3 - 2 * u)
            old, self.now = self.now, tuple(None if b is None else b if a is None else tuple(p + (q - p) * u for p, q in zip(a, b)) for a, b in zip(begin, (left, right)))
            self.t += 1 / FPS
            self.camera.take(self.picture(old), self.t)
            each()
        return self

    def picture(self, old: tuple = (None, None)) -> np.ndarray:
        """Returns what the camera sees now. old: where the hands were one picture before, for the motion blur."""
        return self.person.picture(self.t, self.now, tuple(drawn.pixel_way(a, b, 0.35) for a, b in zip(old, self.now)))

    def stay(self, seconds: float, each=lambda: None) -> "Play":
        """The hands stay where they are."""
        return self.go(seconds, *self.now, each)

    def ready(self) -> "Play":
        """Both hands up and still until they have taken hold."""
        self.now = WHEEL, STICK
        self.stay(1.0)
        assert self.camera.eyes.state == "FOLLOW", "the hands were not found"
        return self

    def shift(self, side: float, up: float, each=lambda: None) -> list[int]:
        """The stick hand goes so many cm to the right of N and over it, and stays for a moment. Returns the gear after every picture."""
        gears = []

        def look() -> None:
            gears.append(self.camera.stick.gear)
            each()
        self.go(0.4, self.now[0], (STICK[0] + side * SEEN, STICK[1] - up * SEEN, STICK[2]), look)
        self.stay(0.4, look)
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
        """The car stands, no key is held, the hands are not up. Without a camera part it gets one that sees what hold() says."""
        self.camera, self.now, self.codes, self.window, self.road = camera or quiet_camera(), 100.0, set(), True, 100.0
        if camera is None:
            self.camera.eyes = SimpleNamespace(state="LOOK", found=[None, None], view=np.full((360, 640, 3), 90, np.uint8), see=lambda *_: True, forget=lambda: None)
        with mock.patch.object(mc.Hands, "start"), mock.patch.object(hc.HandKeys, "camera", self.camera, create=True):
            self.keys = hc.HandKeys()
            self.keys.camera = self.camera
            self.driver = hc.Driver(self.keys)
        self.driver.sock.close()
        self.keys.user = SimpleNamespace(GetAsyncKeyState=lambda k: 0x8000 if k in self.codes else 0, GetForegroundWindow=lambda: 1, GetWindowThreadProcessId=self.whose)

    def whose(self, _, number) -> None:
        """Which program owns the window in front? Ours, or number 0."""
        number._obj.value = os.getpid() if self.window else 0

    def hold(self, seconds: float, *keys: tuple, side: float = 0.0, gear: int = 0, over: int = 0, seen: bool = True, stick: bool = True, front: bool = True, road: bool = True) -> "Driver":
        """Holds hands and keys like this for so long: side = the wheel hand, cm to the right; gear = where the stick is, over = in N, but at the column of this gear; stick = is that hand seen?
        Every third step the camera gives a picture."""
        self.codes, self.window = {code for key in keys for code in key}, front
        self.camera.on = True
        across, up = SPOTS[over or gear]
        hands = place(side, rest=REST._replace(x=1 - REST.x)), place(across, 0.0 if over else up)
        for i in range(round(seconds * 100)):
            self.now += 0.01
            if i % 3 == 0:
                self.camera.eyes.found = [q and spread(*q[:3]) for q in (hands[0] if seen else None, hands[1] if seen and stick else None)]
                self.camera.take(self.camera.eyes.view, self.now)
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
        self.hold(0.7)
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
        """What the person does: both hands up until they have taken hold, then gear 3 and to the left, then away."""
        now = time.perf_counter()
        if camera().eyes.state != "FOLLOW":
            play.now = WHEEL, STICK
            script.since = now
        elif now - script.since < 0.8:
            play.now = WHEEL, STICK
        elif now - script.since < 2.8:
            seen.gear = min(seen.gear, now)
            u = min((now - script.since - 0.8) / 0.4, 1.0)
            play.now = (WHEEL[0] - 11.0 * u, *WHEEL[1:]), (STICK[0], STICK[1] - UP * SEEN * u, STICK[2])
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
