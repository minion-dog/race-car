"""The hook into the race program (sign_driver.py). It needs the folder of the race program beside the folder signs. No car, no window, no network. Run: python -m unittest discover -s signs/tests"""
import ast
import math
import sys
import os
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

SIGNS = Path(__file__).resolve().parents[1]
PROGRAM = next((q for q in (SIGNS.parent / "race_car", SIGNS.parent / "prog") if (q / "race_driver.py").exists()), None)
if PROGRAM is None:
    raise unittest.SkipTest("the race program does not lie beside the folder signs")
sys.path[:0] = [str(q) for q in (PROGRAM, SIGNS, SIGNS / "tests") if str(q) not in sys.path]
import places  # noqa: E402
import race_driver  # noqa: E402
import rules  # noqa: E402
import sign_driver  # noqa: E402
import test_signs  # noqa: E402


class Straight:
    """The planned way: straight on"""

    def steer(self, *_):
        return 0.0


def road(n=200):
    """A straight road along x as the driver keeps it in the first lap: a point every half cm, and how much of it is known (cm)"""
    x = np.arange(n) * 0.5
    return dict(x=x, y=0 * x, th=0 * x, k=0 * x, s0=0.0, way=Straight(), ring=None, at=0.0, known=95.0), 50.0, 95.0, 50.0


def straight(half):
    """What places.road_ahead gives for a straight road"""
    x = np.arange(places.FIRST, 90.0, places.STEP)
    return [np.stack([x, 0 * x + d], 1) for d in (0.0, half, -half)]


class OnTheRoad(sign_driver.SignDriver):
    """A driver that stands on a straight road and has not driven yet"""

    def __init__(self):
        super().__init__(auto=True)
        self.start()
        self.lane.X[:5] = 0.0
        self.road = road()
        self.lane.quality = 1.0


class Driver(unittest.TestCase):
    def test_tc_sgn_21_the_race_does_not_know_signs(self):
        """TC-SGN-21: no file of the race program loads a file of the signs, and the sign driver is a class of its own: who starts the race program gets the race program."""
        mine = {q.stem for q in SIGNS.glob("*.py")}
        for file in PROGRAM.glob("*.py"):
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                names = [q.name for q in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
                self.assertFalse(mine & set(names), "%s loads %s" % (file.name, names))
        self.assertIsNot(race_driver.RaceDriver, sign_driver.SignDriver)
        self.assertNotIsInstance(race_driver.RaceDriver.__dict__.get("note"), property)

    def test_tc_sgn_47_places_stay(self):
        """TC-SGN-47: where signs stood in the warm-up lap is still known in the race that begins after it, although the race counts its way from 0. With a new road it is forgotten."""
        D = OnTheRoad()
        D.places.see(300.0, [("light_red", 30.0)])
        D.cm = 420.0
        D.forget(road=False)
        self.assertEqual((D.cm, D.places.at), (0.0, [-90.0]))
        self.assertIs(D.rules.places, D.places)
        for cm, most in ((280.0, rules.READY), (200.0, None), (320.0, None)):          # one lap is 400 cm: it comes again after 310
            D.rules.see(0.0, cm, 50.0, [], 400.0)
            self.assertEqual(D.rules.most, most, "after %.0f cm" % cm)
        D.forget()
        self.assertEqual(D.places.at, [])

    def test_tc_sgn_48_known_place(self):
        """TC-SGN-48: a small red light just behind a bend is in the picture for only 0.3 s, too short to measure how big it is. In the first lap it does not count yet. Where the car remembers a sign it knows how far away it is: it counts after three looks,
        at the right place, and the car stands. A light that would have to be as big as a house for that place is another one."""
        rng, light = np.random.default_rng(5), test_signs.cards.sign("light_red", 36 + sign_driver.AHEAD, 11.0, math.pi, 4.2, back="phone")
        img = test_signs.film(test_signs.EYE.put(test_signs.room(rng), (0.0, 0.0, 0.0), [light])[0], rng)
        for at, stands in (([], False), ([43.0], True), ([250.0], False), ([11.5], False)):
            D = OnTheRoad()
            D.lane.ring, D.places.at, D.lane.X[3] = 400.0, list(at), 0.0
            with mock.patch.object(sign_driver, "road_ahead", lambda driver, turn, gone, half: straight(half)):
                for i in range(4):
                    D.obey(img, 1.0 + i / 30)
            self.assertEqual(D.rules.stops, stands, at)
            self.assertEqual([q[0] for q in D.signs], ["light_red"] * stands, at)
            if stands:
                self.assertLess(abs(D.signs[0][1] - 43.0), 2.0)
                self.assertLess(abs(D.cards[0].size - 4.2), 0.6)

    def test_tc_sgn_22_no_sign_no_change(self):
        """TC-SGN-22: without a sign the note for the throttle is the very same object, and the picture too."""
        D = OnTheRoad()
        note = (1.0, D.lane.X.copy(), D.road[0], 40.0, "LEARN", 45.0)
        D.note = note
        self.assertIs(D.note, note)
        img = test_signs.room(np.random.default_rng(1))
        self.assertIs(D.obey(img, 1.0), img)
        self.assertEqual(D.rules.signs, [])

    def test_tc_sgn_23_stand_and_limit(self):
        """TC-SGN-23: at a sign where it has to stand the throttle gets the speed 0 and the road is marked like behind a standing car; with a limit no speed of the plan is above it."""
        D, X, plan = OnTheRoad(), np.zeros(8), np.array([20.0, 45.0, 80.0, 33.0])
        track = dict(v=plan, way=None)
        D.rules.most, D.rules.stops = 0.0, True
        for note in ((1.0, X, track, 60.0, "RACE", 70.0, 0.9), (1.0, X, track, 40.0, "LEARN", 45.0)):
            D.note = note
            self.assertEqual((D.note[3], D.note[5], D.note[4], len(D.note)), (0.0, 0.0, note[4], len(note)))
            self.assertTrue(D.note[2]["behind"])
        self.assertIsNone((D.note + (None,))[6])
        D.rules.most, D.rules.stops = 30.0, False
        D.note = (1.0, X, track, 60.0, "RACE", 70.0, 0.9)
        self.assertEqual((D.note[3], D.note[5], D.note[6]), (30.0, 30.0, 0.9))
        self.assertLessEqual(D.note[2]["v"].max(), 30.0)
        self.assertEqual(plan.max(), 80.0)                 # the plan itself stays as it is
        self.assertFalse(D.note[2]["behind"])

    def test_tc_sgn_24_no_road(self):
        """TC-SGN-24: at a red light the car also stands still if it does not see its road at that moment (without a sign it would go on slowly to look for it)."""
        D = OnTheRoad()
        lost = (1.0, np.zeros(8), None, None, "NO LINE")
        D.note = lost
        self.assertIs(D.note, lost)
        D.rules.most = 0.0
        D.note = lost
        self.assertEqual(D.act(1.05)[1], 0x80)
        self.assertEqual(D.act(1.05)[2], "STOPPING")

    def test_tc_sgn_25_beside_our_road(self):
        """TC-SGN-25: a sign beside our road counts, with the right cm along it; one that stands far away from it does not."""
        for left, counts in ((10.0, True), (-11.0, True), (31.0, False)):
            D = OnTheRoad()
            img, _ = test_signs.shot("stop", 34, left, turned=0.6 if left > 20 else 0.0)      # the far one is turned towards the car, else nobody could read it
            D.obey(img, 1.0)
            self.assertEqual([q.name for q in D.reader.read(img)], ["stop"], "%.0f cm to the left" % left)
            self.assertEqual([q[0] for q in D.signs], ["stop"] * counts, "%.0f cm to the left" % left)
            if counts:
                self.assertLess(abs(D.signs[0][1] - 37.0), 3.0)

    def test_tc_sgn_26_painted_over(self):
        """TC-SGN-26: the race driver gets the picture without the sign and its phone, the picture of the camera itself stays as it is, and the word for the screen is there after three pictures."""
        D = OnTheRoad()
        img, box = test_signs.shot("stop", 34, 10.0)
        before = img.copy()
        for i in range(3):
            self.assertEqual(D.info.get("car"), None)
            clean = D.obey(img, 1.0 + i / 30)
        self.assertTrue((img == before).all())
        self.assertEqual(D.reader.read(clean), [])
        a, b, w, h = (int(q) for q in box[:4])
        colors = clean[b - h // 12:b + h + h // 12, a - w // 12:a + w + w // 12].astype(int)
        self.assertLess((colors.max(2) - colors.min(2)).max(), 40)      # nothing red is left
        self.assertGreater(colors.min(), 60)                            # and nothing of the black phone
        self.assertEqual(D.info["car"], "STOP SIGN: stands 2 s")
        self.assertEqual(D.info["sign"], "stop")

    @unittest.skipUnless((PROGRAM / "other.py").exists(), "this race program has no eyes for other cars")
    def test_tc_sgn_28_no_other_car(self):
        """TC-SGN-28: a sign close to the line is no other car. The eyes of the race program for other cars do find something there if nobody paints the sign over, and nothing if it is painted over, also in a smeared picture in which nobody can read it."""
        from other import near_road
        from rival import Further
        sharp, _ = test_signs.shot("stop", 28, 4.0)
        smeared = cv2.blur(sharp, (25, 1))
        found = {}
        for hide in (False, True):
            with mock.patch.dict(os.environ, RACE_OTHERS="1"):          # from Race Car 20 on it only looks for other cars with the start file for two cars
                D = OnTheRoad()
            self.assertEqual(D.reader.read(smeared), [])
            found[hide] = 0
            for i in range(12):
                img = sharp if i % 4 < 2 else smeared
                clean = D.obey(img, 1.0 + i / 30)
                found[hide] += bool(D.others.look(clean if hide else img, 1.0 + i / 30, sign_driver.LENS, near_road(Further(D), 0.0, 0.0, race_driver.HALF)))
        self.assertGreater(found[False], 3)
        self.assertEqual(found[True], 0)

    def test_tc_sgn_29_on_the_road(self):
        """TC-SGN-29: a sign in the middle of the road is painted over while the car has to stand at it. When it may go on, the race driver has to see that something stands in its way."""
        D = OnTheRoad()
        img, _ = test_signs.shot("stop", 34, 0.0)
        for i in range(6):
            clean = D.obey(img, 1.0 + i / 30)
        self.assertEqual([q[0] for q in D.signs], ["stop"])
        self.assertTrue(D.rules.stops)
        self.assertEqual(D.reader.read(clean), [])
        D.rules.see = lambda *_: None
        D.rules.stops = False                              # as after its 2 seconds
        self.assertIs(D.obey(img, 1.3), img)

    def test_tc_sgn_30_older_programs(self):
        """TC-SGN-30: the race program before version 19 cannot stand behind a car: it gives a little throttle even for the speed 0. With the signs the throttle is off all the same, and the screen says why."""
        old = dict(CUT_BEHIND=1e9, CRAWL=-1.0) if sign_driver.STANDS else {}
        with mock.patch.dict(vars(race_driver), old), mock.patch.object(sign_driver, "STANDS", False):
            D = OnTheRoad()
            note = (1.0, D.lane.X.copy(), D.road[0], 40.0, "LEARN", 40.0)
            D.note = note
            self.assertGreater(D.act(1.02)[1], 0x80)
            D.rules.most, D.rules.stops, D.rules.word = 0.0, True, "NO ENTRY: stands"
            D.note = note
            self.assertGreater(race_driver.RaceDriver.act(D, 1.05)[1], 0x80)
            self.assertEqual(D.act(1.08)[1:], (0x80, "NO ENTRY: stands"))
            self.assertEqual(D.lane.car.cmd[-1][2], 0x80)

    def test_tc_sgn_36_place_on_a_bend(self):
        """TC-SGN-36: how far along the road and how far beside its line a place is, is also right on a bend and when the car stands crooked on its road (to half a cm)."""
        r, D = 60.0, OnTheRoad()
        a = np.arange(260) * 0.5 / r                        # a bend to the left with a radius of 60 cm, the car stands turned on it
        D.road = dict(D.road[0], x=r * np.sin(a), y=r - r * np.cos(a), th=a, k=0 * a + 1 / r), 50.0, 95.0, 50.0
        D.lane.X[:3] = 1.0, 0.5, 0.2
        road = places.road_ahead(D, 0.0, 0.0, 4.5)
        for s, out in ((20.0, 10.0), (45.0, -9.0), (60.0, 2.0)):       # so many cm along the road, so many to its left
            x, y = (r - out) * math.sin(s / r) - 1.0, r - (r - out) * math.cos(s / r) - 0.5
            along, beside = places.beside_road(road, math.cos(0.2) * x + math.sin(0.2) * y, math.cos(0.2) * y - math.sin(0.2) * x)
            self.assertLess(abs(along - s), 0.5)
            self.assertLess(abs(beside - (abs(out) - 4.5)), 0.5)

    def test_tc_sgn_27_new_drive(self):
        """TC-SGN-27: a new start forgets the signs and the speed limit of the drive before."""
        D = OnTheRoad()
        D.rules.limit = "limit_30"
        D.start()
        self.assertIsNone(D.rules.limit)


if __name__ == "__main__":
    unittest.main()
