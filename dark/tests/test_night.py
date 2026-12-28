"""Night eyes with drawn boards in darkened pictures (TC-DRK-12 to TC-DRK-18 and TC-DRK-21). SIMULATION: nobody has driven the real car in the dark yet.

Run only this file:  python -m unittest discover -s dark/tests -p test_night.py -v
"""
import csv
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "tests"), str(ROOT / "race_car"), str(ROOT / "sim")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import add_night  # noqa: E402
import eyes  # noqa: E402
import helpers  # noqa: E402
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

    def test_tc_drk_21_its_own_lamps_do_not_make_a_room_bright(self):
        """TC-DRK-21: a dark room, and the blue lamps of the car light the floor right before it. The night eyes switch on all the same, and with them the middle line is found in many pictures, without them in none.

        On 28 Dec the real car stood in a dark room with its lamps on, and the picture stayed dark: the blue light counted as a bright room.
        """
        for bright, own, share in ((12, 100, 0.4), (25, 170, 0.7), (25, 220, 0.6)):
            with self.subTest(room=bright, lamps=own):
                eyes_, room = night.Night(), DarkRoom(bright, own=own)
                for q in self.light + self.light:
                    eyes_.lift(room.picture(q))
                self.assertTrue(eyes_.on)
                self.assertEqual(self.found(DarkRoom(bright, own=own), lambda q: q), 0)
                self.assertGreaterEqual(self.found(DarkRoom(bright, own=own), eyes_.lift) / self.seen, share)

    def test_tc_drk_16_nothing_is_made_up(self):
        """TC-DRK-16: an empty floor in a black or nearly black room, only the noise of the camera: the night eyes make no middle line out of it, and hardly ever a dash."""
        grey = np.full((360, 640, 3), 160, np.uint8)
        for bright in (2, 3, 5, 7, 9, 12):
            with self.subTest(bright=bright):
                room, eyes_ = DarkRoom(bright, of=160), awake()
                seen = [eyes_.lift(room.picture(grey)) for _ in range(30)]
                self.assertEqual([k for k, q in enumerate(seen) if eyes.middle_line(q)], [])
                self.assertLessEqual(sum(q[4] < 0.75 for img in seen for q in eyes.dashes(img)[0]), 6)


class HookTest(unittest.TestCase):
    """The option in the race program"""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="night_"))
        for q in [*helpers.PROGRAM.glob("*.py"), *helpers.PROGRAM.glob("*.bat")]:
            shutil.copyfile(q, self.folder / q.name)

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_tc_drk_17_only_added_never_changed(self):
        """TC-DRK-17: the hook takes no line out of race_car.py but one, and that one does the same as before when the option is off. An unknown version is left alone."""
        old = (self.folder / "race_car.py").read_text(encoding="utf-8")
        start = add_night.add(self.folder)
        new = (self.folder / "race_car.py").read_text(encoding="utf-8")
        compile(new, "race_car.py", "exec")
        gone = [q for q in old.splitlines() if q not in new.splitlines()]
        self.assertEqual(gone, [add_night.LOOK.rstrip("\n")])
        self.assertIn("night.lift(img) if night else img", new)
        self.assertIn('Night() if os.environ.get("RACE_NIGHT") else None', new)
        words = (self.folder / start).read_text()
        self.assertIn('set "RACE_NIGHT=1"', words)
        self.assertTrue((self.folder / words.split('%~dp0')[1].split('"')[0]).exists())
        for wrong in (new, old.replace("brain.see if driving", "brain.look if driving")):      # it is in there already; another version
            (self.folder / "race_car.py").write_text(wrong, encoding="utf-8")
            with self.assertRaises(ValueError):
                add_night.add(self.folder)
            self.assertEqual((self.folder / "race_car.py").read_text(encoding="utf-8"), wrong)

    def test_tc_drk_18_the_whole_program_in_the_dark(self):
        """TC-DRK-18: the whole race program, hidden, with a dark film instead of the camera. Started as usual it sees no dash in any picture. With the night start file it switches the night eyes on and sees three dashes or more in most pictures."""
        add_night.add(self.folder)
        film = self.folder / "dark.mp4"
        make_dark_film(film, 30)
        rows = self.drive(film, False)
        self.assertGreater(len(rows), 30)
        self.assertEqual(max(int(q["dashes"]) for q in rows), 0)
        self.assertNotIn("night", " ".join(q["more"] for q in rows))
        rows = self.drive(film, True)
        self.assertGreater(len(rows), 30)
        self.assertGreater(sum(int(q["dashes"]) >= 3 for q in rows) / len(rows), 0.7)
        self.assertTrue(all("night=1" in q["more"] for q in rows))

    def drive(self, film, on):
        """Starts it, presses G, lets it drive for 5 seconds. Returns drive.csv, one line for every picture"""
        place, car = Path(tempfile.mkdtemp(prefix="night_run_")), helpers.FakeCar()
        with mock.patch.object(helpers, "PROGRAM", self.folder), mock.patch.dict(os.environ):
            os.environ.pop("RACE_NIGHT", None)
            if on:
                os.environ["RACE_NIGHT"] = "1"
            program = helpers.Program(place, film, car, helpers.free_port())
        try:
            self.assertTrue(car.wait_for(40, lambda q: True), program.said())
            time.sleep(3.0)                                     # it looks at the dark picture for a while: that switches the night eyes on
            program.press("G")
            time.sleep(5.0)
            program.press("space")
            time.sleep(1.5)
            program.press("q")
            self.assertTrue(program.ended(20), program.said())
            self.assertTrue(all(helpers.is_right(q.packet) for q in car.heard))
            with open(next(place.glob("Drives/*/drive.csv")), encoding="utf-8") as f:
                return list(csv.DictReader(f))
        finally:
            program.close()
            car.close()
            time.sleep(0.3)
            shutil.rmtree(place, ignore_errors=True)


def make_dark_film(file, bright, seconds=16.0):
    """A film as the camera would make it on a drive along the middle of the road, with the light turned down"""
    day = file.with_name("day.mp4")
    sim.make_film(day, sim.Board(5301, "oval"), seconds)
    cap, room = cv2.VideoCapture(str(day)), DarkRoom(bright)
    out = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), 26, (640, 360))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out.write(room.picture(img))
    out.release()
    cap.release()


if __name__ == "__main__":
    unittest.main()
