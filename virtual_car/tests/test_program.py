"""The window of the virtual cars, who can drive, and the whole way with a race program.
Run: python -m unittest discover -s virtual_car/tests       With its windows, for half a minute: EX4_WINDOW=1"""
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2
import numpy as np  # noqa: E402
import game  # noqa: E402
import virtual_car as vc  # noqa: E402


class PageTest(unittest.TestCase):
    """The first page and the list of programs"""

    def test_tc_vir_16_who_can_drive(self):
        """TC-VIR-16: the list has every Race Car from 9 on that lies beside this folder, the newest first and each only once, and nothing that cannot be plugged in."""
        keep = vc.HERE
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            text = 'TITLE = "Race Car %d"\nIS_FILE = 1\ndef only_one():\n    pass\n'
            for name, inside in (("Race_Car_8", text % 8), ("Race_Car_12", text % 12), ("Race_Car_25", text % 25), ("Race_Car_25_Full/race_car", text % 25), ("Race_Car_31", "something else"), ("Mine/race_car", text % 27)):
                (root / name).mkdir(parents=True)
                (root / name / "race_car.py").write_text(inside, encoding="utf-8")
            try:
                vc.HERE = root / "Mine" / "virtual_car"
                got = vc.drivers()
            finally:
                vc.HERE = keep
            self.assertEqual([d.name for d in got], ["Race Car 27", "Race Car 25", "Race Car 12", vc.SLOW, "Another PC"])
            self.assertEqual(got[1].file.parent.name, "Race_Car_25")

    def test_tc_vir_17_first_page(self):
        """TC-VIR-17: keys and mouse change what they point at, START needs a driver, and Q ends the program."""
        menu = vc.Menu([vc.Driver("Race Car 27", Path("a")), vc.Driver("Race Car 25", Path("b")), vc.GUEST])
        menu.draw()
        self.assertEqual([d.name for d in menu.plan()[1]], ["Race Car 27", "Race Car 25"])
        menu.key(2621440), menu.key(2555904)                                       # down, right
        self.assertTrue(menu.plan()[0].race)
        spot = next(q for q, row, by in menu.spots if row == 2 and by == 1)
        menu.mouse(cv2.EVENT_LBUTTONDOWN, spot[0] + 5, spot[1] + 5)
        self.assertTrue(menu.plan()[0].night)
        for row in (4, 5):
            menu.rows[row][2] = 0
        menu.draw()
        start = next(q for q, row, _ in menu.spots if row is None)
        menu.mouse(cv2.EVENT_LBUTTONDOWN, start[0] + 5, start[1] + 5)
        self.assertFalse(menu.done)
        menu.rows[6][2] = 3
        menu.key(13)
        self.assertTrue(menu.done)
        self.assertEqual((menu.plan()[0].cars, menu.plan()[1]), (1, [vc.GUEST]))
        self.assertFalse(menu.key(ord("q")))

    def test_tc_vir_18_words(self):
        """TC-VIR-18: a start without the first page understands its words, and says which program is missing."""
        can = [vc.Driver("Race Car 27"), vc.Driver("You, with the arrow keys"), vc.GUEST]
        plan, who = vc.from_words(["shape=L", "number=5", "race", "night", "signs", "27", "manual", "guest"], can)
        self.assertEqual((plan.shape, plan.number, plan.race, plan.night, plan.what, plan.cars), ("L", 5, True, True, "signs", 3))
        self.assertEqual([d.name for d in who], ["Race Car 27", "You, with the arrow keys", "Another PC"])
        with self.assertRaises(SystemExit) as e:
            vc.from_words(["19"], can)
        self.assertIn("Race Car 19", str(e.exception))

    def test_tc_vir_20_order(self):
        """TC-VIR-20: the order is by the laps that count, and the gap is in seconds. What a car drives after its 60 seconds changes nothing."""
        def car(laps, s, laps60=None):
            return dict(laps=laps, s=s, laps60=laps60)
        cars = [car(9.0, 45.0), car(10.0, 45.0), car(8.0, 45.0)]
        self.assertEqual([vc.place_of(cars, i)[0] for i in range(3)], [2, 1, 3])
        self.assertAlmostEqual(vc.place_of(cars, 0)[1], 4.5)
        cars = [car(14.0, 70.0, 11.0), car(12.5, 70.0, 12.0)]
        self.assertEqual([vc.place_of(cars, i)[0] for i in range(2)], [2, 1])
        self.assertAlmostEqual(vc.place_of(cars, 0)[1], 5.0)
        self.assertEqual(vc.place_of([car(0.0, 0.0)], 0), (1, 0.0))

    def test_tc_vir_21_told(self):
        """TC-VIR-21: at night every program gets the night eyes, unless the night without them was chosen. In a race it knows that there are other cars."""
        def of(**more):
            return vc.told(game.Plan(**more), vc.Driver("Signs", None, dict(RACE_SMALL="1")), 0.5, (3, 4))
        self.assertEqual(of(), dict(VIRTUAL_SIZE="0.50", VIRTUAL_PLACE="3,4", RACE_SMALL="1"))
        self.assertEqual([of(night=True).get("VIRTUAL_NIGHT"), of(night=True, night_eyes=False).get("VIRTUAL_NIGHT")], ["1", None])
        self.assertEqual([of(race=True).get("RACE_OTHERS"), of().get("RACE_OTHERS")], ["1", None])

    def test_tc_vir_24_cards_need_their_driver(self):
        """TC-VIR-24: with QR cards the first page puts QR Bridges into car 1 and nobody else, and with a road the usual drivers come back."""
        menu = vc.Menu([vc.Driver("Race Car 27"), vc.Driver("Race Car 25"), vc.Driver(vc.BRIDGES), vc.GUEST])
        got = []
        for _ in range(3):
            menu.change(3, 1)
            menu.draw()
            plan, who = menu.plan()
            got.append((plan.what, [d.name for d in who]))
        both = ["Race Car 27", "Race Car 25"]
        self.assertEqual(got, [("signs", both), ("qr", ["QR Bridges"]), ("", both)])
        menu.change(2, 1), menu.change(2, 1)
        self.assertEqual((menu.plan()[0].night, menu.plan()[0].night_eyes), (True, False))


class KeysTest(unittest.TestCase):
    """The keys of the game's window go to all programs"""

    def test_tc_vir_29_slow_car(self):
        """TC-VIR-29: the slow car is the newest Race Car in its slowest gear: that key comes before every W and G, and only to this car."""
        can = [vc.Driver("Race Car 27", Path("a")), vc.Driver("Race Car 25", Path("b"))]
        slow = vc.slow_car(can)
        self.assertEqual((slow.file, slow.key), (Path("a"), "1"))
        self.assertIsNone(vc.slow_car([]))
        self.assertEqual([d.name for d in vc.from_words(["race", "slow", "27"], [*can, slow])[1]], [slow.name, "Race Car 27"])
        sent = []

        class Mouth:
            def sendto(self, what, where):
                sent.append((where[1] - vc.KEYS_FROM, what.decode()))
        table = vc.Table.__new__(vc.Table)
        table.who, table.running, table.mouth = [slow, can[0], vc.GUEST], ["runs", "runs", None], Mouth()
        for q in "wg q":
            table.press(q)
        self.assertEqual(sent, [(1, "1"), (1, "w"), (2, "w"), (1, "1"), (1, "g"), (2, "g"), (1, " "), (2, " "), (1, "q"), (2, "q")])


class JoinTest(unittest.TestCase):
    """A program that is started for a virtual car"""

    PROGRAM = """
import sys
SOURCE, CAR, IS_FILE, TITLE, HERE = "real", ("172.16.11.1", 23458), False, "Race Car 99", None
class Camera:
    pass
class RaceDriver:
    def see(self, img):
        return self.eyes(img)
    eyes = None
def main():
    print(SOURCE, CAR, TITLE, HERE.name)
    for _ in range(3):
        try:
            RaceDriver().see(1)
        except TypeError:
            print("drives on")
"""

    def test_tc_vir_26_mistake(self):
        """TC-VIR-26: a program gets the address of its virtual car and says SIMULATION. A mistake in its driver is told once, with the line where it happened, and the program goes on as it would at the real car."""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "race_car.py").write_text(self.PROGRAM, encoding="utf-8")
            r = subprocess.run([sys.executable, str(HERE.parent / "join.py"), "127.0.0.9", "8", str(Path(folder) / "race_car.py")], capture_output=True, text=True, timeout=60, env={**os.environ, "VIRTUAL_DRIVES": folder})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), ["rtsp://127.0.0.9/live/ch00_1 ('127.0.0.9', 23458) Race Car 99 (car 8, SIMULATION) Race_Car_99_car_8"] + ["drives on"] * 3)
        self.assertEqual(r.stderr.count("A MISTAKE IN THE DRIVER"), 1)
        self.assertIn("return self.eyes(img)", r.stderr)


@unittest.skipUnless(os.environ.get("EX4_WINDOW"), "opens windows: EX4_WINDOW=1")
class WholeTest(unittest.TestCase):
    """The race program itself, over the network"""

    def test_tc_vir_19_race_program(self):
        """TC-VIR-19: the race program, with no line changed, finds the virtual car, learns the road with W and drives laps with G. A window that is open for the real car stays open, and no drive is saved in the folder of the race program."""
        race = HERE.parents[1] / "race_car"
        door = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            door.bind(("127.0.0.1", 47123))                                        # as an open race window has it
        except OSError:                                                            # there is a real one: then this must stay open
            door = None
        else:
            door.setblocking(False)
            self.addCleanup(door.close)
        before = sorted((race / "Drives").glob("*")) if (race / "Drives").exists() else []
        with tempfile.TemporaryDirectory() as folder:
            os.environ["VIRTUAL_DRIVES"] = folder
            self.addCleanup(os.environ.pop, "VIRTUAL_DRIVES", None)
            table = vc.Table(game.Plan(shape="oval", number=4101), [vc.Driver("Race Car", race / "race_car.py")], [(0.3, (0, 0))])
            try:
                self.until(lambda s: s["watched"][0], table, 30)
                time.sleep(3)
                table.press("w")
                self.until(lambda s: s["cars"][0]["laps"] > 0.9 and not s["cars"][0]["moving"], table, 45)
                table.tell("run"), table.press("g")
                s = self.until(lambda s: s["cars"][0]["moving"] and s["cars"][0]["laps"] > 2, table, 25)
                self.assertEqual(s["cars"][0]["outs"], 0)
            finally:
                table.close()
            self.assertEqual(len(list(Path(folder).glob("*/Drives/*.zip"))), 2)
        self.assertEqual(sorted((race / "Drives").glob("*")) if (race / "Drives").exists() else [], before)
        if door:
            with self.assertRaises(BlockingIOError):                               # nobody knocked
                door.recv(16)

    HAND = """
import sys
sys.path.insert(0, %r)
import manual_car as m
keys = m.Keys
m.Keys = lambda test=None: keys(%r)
TITLE, main = m.TITLE, m.main
"""

    def test_tc_vir_27_by_hand(self):
        """TC-VIR-27: "You, with the arrow keys": the car drives as long as UP is held, LEFT turns it to the left and RIGHT to the right, with no key it stands, and the drive is saved. W and G for all cars do nothing to it."""
        keys = shared_memory.SharedMemory(create=True, size=256)
        self.addCleanup(lambda: (keys.close(), keys.unlink()))
        keys.buf[:256] = bytes(256)
        up, left, right = 0x26, 0x25, 0x27
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(HERE.parents[1] / "race_car", root / "race_car", ignore=shutil.ignore_patterns("Drives", "__pycache__"))
            (root / "manual_car").mkdir()
            (root / "manual_car" / "hand.py").write_text(self.HAND % (str(HERE.parents[1] / "manual_car"), keys.name), encoding="utf-8")
            os.environ["VIRTUAL_DRIVES"] = str(root / "drives")
            self.addCleanup(os.environ.pop, "VIRTUAL_DRIVES", None)
            table = vc.Table(game.Plan(shape="oval", number=4101), [vc.Driver("You, with the arrow keys", root / "manual_car" / "hand.py")], [(0.3, (0, 0))])
            try:
                self.until(lambda s: s["watched"][0], table, 30)
                time.sleep(2)
                table.press("w"), table.press("g")
                time.sleep(1)
                start = self.until(lambda s: True, table, 1)["cars"][0]
                self.assertFalse(start["moving"])
                keys.buf[up] = 1
                self.until(lambda s: s["cars"][0]["driven"] - start["driven"] > 15, table, 5)
                for key, sign in ((left, 1), (right, -1)):
                    before = self.until(lambda s: True, table, 1)["cars"][0]["th"]
                    keys.buf[key] = 1
                    self.until(lambda s: sign * (s["cars"][0]["th"] - before) > 0.3, table, 4)
                    keys.buf[key] = 0
                keys.buf[up] = 0
                self.until(lambda s: abs(s["cars"][0]["v"]) < 1, table, 3)
            finally:
                keys.buf[:256] = bytes(256)
                table.close()
            self.assertEqual(len(list((root / "drives").glob("*/Drives/*.zip"))), 1)

    def until(self, what, table, seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            s = table.news()
            if s and what(s):
                return s
            time.sleep(0.05)
        self.fail("not within %d s: %s\n%s" % (seconds, s, (vc.HERE / "logs" / "car_1.txt").read_text(errors="replace")[-800:]))



class LookTest(unittest.TestCase):
    """Both pages in the look of the simulator. Until 29 Dec they were plain white paper, and the user saw it at once."""

    def setUp(self):
        self.words, real = [], vc.paint.text

        def text(img, words, x, y, size=22, color=vc.paint.TEXT, weight=500, align="left", face=vc.paint.SANS):
            wide = real(img, words, x, y, size, color, weight, align, face)
            left = x - wide / 2 if align == "center" else x - wide if align == "right" else x
            self.words.append((words, left, left + wide, y))
            return wide

        patch = mock.patch.object(vc.paint, "text", text)
        patch.start()
        self.addCleanup(patch.stop)

    def check(self, img, places):
        """places: (from, to, lowest) columns: a word that begins there also ends there"""
        self.assertEqual(img.shape, (vc.H, vc.W, 3))
        self.assertLess(np.mean(img.min(2) > 225), 0.12, "white paper")
        for words, left, right, y in self.words:
            self.assertTrue(0 <= left and right <= vc.W and 0 < y < vc.H, words)
            for a, b, low in places:
                if a <= left < b and y < low:
                    self.assertLessEqual(right, b, words)
        self.words.clear()

    def test_tc_vir_42_one_look(self):
        """TC-VIR-42: the first page and the page of the race have the paint of the simulator, nothing on them is white paper, and every word stays on its plate: every choice of the first page, and four cars with the longest names."""
        repo = Path(vc.__file__).resolve().parents[1]
        self.assertEqual(len({(repo / q).read_text(encoding="utf-8") for q in ("virtual_car/paint.py", "menu/ui.py", "simulator/ui.py")}), 1, "one paint for all")
        can = [vc.Driver("Race Car 27"), vc.Driver("Race Car that obeys signs"), vc.Driver(vc.PHONE), vc.Driver(vc.BRIDGES), vc.Driver(vc.SLOW), vc.Driver("You, with the arrow keys"), vc.GUEST]
        menu = vc.Menu(can)
        for row, (_, choices, _) in enumerate(menu.rows):
            for _ in choices:
                self.check(menu.draw(), [(738, 922, 540), (944, 1230, 540)])
                menu.change(row, 1)
        for what, race, night in (("signs", True, True), ("", False, False), ("qr", True, False)):
            plan = game.Plan(shape="bean", number=7, race=race, night=night, night_eyes=False, what=what, cars=4)
            who = [can[1], can[5], can[4], vc.GUEST]
            car = dict(x=40.0, y=40.0, th=1.0, v=50.0, moving=True, out=True, outs=12, laps=12.34, laps60=None, s=59.0, best=14.25, hits=11, passed=12, obeyed=18, missed=19)
            state = dict(cars=[dict(car, x=40.0 + 6 * i, laps=12.3 - i) for i in range(4)], watched=[True, False, True, False], ready=True, trouble=["127.0.0.2:23458"])
            sheet = vc.Sheet(plan, vc.W - vc.SIDE - 28, vc.H - vc.FOOT - 124, 20, 72)
            note = "60 seconds: " + "    ".join("%d. %s 12.34 laps" % (i + 1, vc.short(q.name)) for i, q in enumerate(who))
            self.check(vc.show_game(plan, who, sheet, state, [[(40.0, 40.0), (44.0, 46.0)]] * 4, note), [(20, vc.W - vc.SIDE, 668), (vc.W - vc.SIDE + 8, vc.W - 14, 668)])


if __name__ == "__main__":
    unittest.main()
