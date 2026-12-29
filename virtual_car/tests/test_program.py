"""The window of the virtual cars, who can drive, and the whole way with a race program.
Run: python -m unittest discover -s virtual_car/tests       With its windows, for half a minute: EX4_WINDOW=1"""
import json
import math
import multiprocessing as mp
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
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
        menu.key(2621440), menu.key(2621440), menu.key(2555904)                    # twice down, right
        self.assertTrue(menu.plan()[0].race)
        spot = next(q for q, row, by in menu.spots if row == vc.LIGHT and by == 1)
        menu.mouse(cv2.EVENT_LBUTTONDOWN, spot[0] + 5, spot[1] + 5)
        self.assertTrue(menu.plan()[0].night)
        for row in (vc.CAR, vc.CAR + 1):
            menu.rows[row][2] = 0
        menu.draw()
        start = next(q for q, row, _ in menu.spots if row is None)
        menu.mouse(cv2.EVENT_LBUTTONDOWN, start[0] + 5, start[1] + 5)
        self.assertFalse(menu.done)
        menu.rows[vc.CAR + 2][2] = 3
        menu.key(13)
        self.assertTrue(menu.done)
        self.assertEqual((menu.plan()[0].cars, menu.plan()[1]), (1, [vc.GUEST]))
        self.assertFalse(menu.key(ord("q")))

    def test_tc_vir_18_words(self):
        """TC-VIR-18: a start without the first page understands its words, and says which program is missing."""
        can = [vc.Driver("Race Car 27"), vc.Driver("You, with the arrow keys"), vc.GUEST]
        plan, who = vc.from_words(["shape=L", "number=5", "race", "night", "signs", "27", "manual", "guest"], can)
        self.assertEqual((plan.shape, plan.number, plan.race, plan.night, plan.what, plan.cars), ("L", 5, True, True, "signs", 3))
        plan, more = vc.from_words(["signs", "road", "objects", "reverse", "car"], can)
        self.assertEqual((plan.what, plan.reverse, [d.name for d in more]), ("signs+road+objects", True, ["Race Car 27"]))
        self.assertEqual([d.name for d in who], ["Race Car 27", "You, with the arrow keys", "Another PC"])
        with self.assertRaises(SystemExit) as e:
            vc.from_words(["19"], can)
        self.assertIn("Race Car 19", str(e.exception))

    def test_tc_vir_56_opened_by_the_simulator(self):
        """TC-VIR-56: the buttons of the simulator open the first page with their choice made. Nothing starts by itself, and what is not there is left out."""
        can = [vc.Driver("Race Car 27"), vc.Driver(vc.SLOW), vc.Driver(vc.PHONE), vc.Driver(vc.OBEYS), vc.GUEST]
        got = {}
        for words in (("race", "slow"), ("signs",), ("objects",), ("race", "guest"), ("race", "phone"), ("night", "road")):
            menu = vc.Menu(can).preset(words)
            menu.draw()
            plan, who = menu.plan()
            got[words[-1]] = plan.race, plan.night, plan.what, [d.name for d in who]
            self.assertFalse(menu.done)
        self.assertEqual(got, dict(slow=(True, False, "", [vc.SLOW, "Race Car 27"]), signs=(False, False, "signs", [vc.OBEYS]), objects=(False, False, "objects", ["Race Car 27"]), guest=(True, False, "", ["Race Car 27", "Another PC"]),
                                   phone=(True, False, "", ["Race Car 27", vc.PHONE]), road=(False, True, "road", [vc.OBEYS])))
        self.assertEqual([d.name for d in vc.Menu([vc.Driver("Race Car 27"), vc.GUEST]).preset(("race", "phone")).plan()[1]], ["Race Car 27", "Race Car 27"])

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
        self.assertEqual(of(), dict(VIRTUAL_SIZE="0.50", VIRTUAL_PLACE="3,4", RACE_SMALL="1"))      # nobody starts here, so nothing is hidden
        shown = {d: "VIRTUAL_HIDDEN" in vc.told(game.Plan(), vc.Driver(d, Path("a")), 0.5, (3, 4)) for d in ("Race Car 27", vc.OBEYS, vc.HANDS, vc.PHONE)}
        self.assertEqual(shown, {"Race Car 27": True, vc.OBEYS: True, vc.HANDS: False, vc.PHONE: False}, "only who has to see something there has a window")
        self.assertEqual([of(night=True).get("VIRTUAL_NIGHT"), of(night=True, night_eyes=False).get("VIRTUAL_NIGHT")], ["1", None])
        self.assertEqual([vc.told(game.Plan(what=q), vc.Driver("Race Car 27"), 0.5, (3, 4)).get("RACE_SMALL") for q in ("objects", "signs")], ["1", None])
        self.assertEqual(vc.told(game.Plan(race=True, what="signs+objects"), vc.Driver(vc.OBEYS, None, dict(RACE_OTHERS="1", RACE_SMALL="1")), 0.5, (3, 4))["RACE_OTHERS"], "1", "the same word twice was a mistake that ended the game")
        self.assertEqual([of(race=True).get("RACE_OTHERS"), of().get("RACE_OTHERS")], ["1", None])

    def test_tc_vir_24_cards_need_their_driver(self):
        """TC-VIR-24: with QR cards the first page puts QR Bridges into car 1 and nobody else, and with a road the usual drivers come back."""
        menu = vc.Menu([vc.Driver("Race Car 27"), vc.Driver("Race Car 25"), vc.Driver(vc.BRIDGES), vc.GUEST])
        got = []
        for _ in range(3):
            menu.change(vc.THING, 1)
            menu.draw()
            plan, who = menu.plan()
            got.append((plan.what, [d.name for d in who]))
        both = ["Race Car 27", "Race Car 25"]
        self.assertEqual(got, [("objects", both), ("qr", ["QR Bridges"]), ("", both)])
        menu.change(vc.LIGHT, 1), menu.change(vc.LIGHT, 1)
        self.assertEqual((menu.plan()[0].night, menu.plan()[0].night_eyes), (True, False))


class TogetherTest(unittest.TestCase):
    """What was missing on 29 Dec: my own map, everything at once, one window, one press"""

    def test_tc_vir_60_everything_together(self):
        """TC-VIR-60: signs, cone, person, other cars and the night can be chosen together. Signs bring the driver that obeys them, and without signs the usual one is back. After a game the page still shows its choice."""
        can = [vc.Driver("Race Car 27"), vc.Driver(vc.SLOW), vc.Driver(vc.OBEYS), vc.GUEST]
        menu = vc.Menu(can).preset(("race", "slow"))
        for row, by in ((vc.SIGN, 3), (vc.THING, 1), (vc.LIGHT, 1), (vc.WAY, 1)):
            menu.change(row, by)
        plan, who = menu.plan()
        self.assertEqual((plan.what, plan.race, plan.night, plan.reverse, [d.name for d in who]), ("signs+road+objects", True, True, True, [vc.SLOW, vc.OBEYS]))
        again = vc.Menu(can).take(plan, who)
        self.assertEqual((again.plan()[0], [d.name for d in again.plan()[1]]), (plan, [vc.SLOW, vc.OBEYS]))
        menu.change(vc.SIGN, 1)
        self.assertEqual([d.name for d in menu.plan()[1]], [vc.SLOW, "Race Car 27"])

    def test_tc_vir_61_all_things_stand_and_count(self):
        """TC-VIR-61: with everything together all eight things stand at places of their own, each is drawn by the camera, and each counts by its own rule."""
        plan = game.Plan(shape="bean", number=7, what="signs+road+objects")
        places = dict(plan.signs())
        self.assertEqual(set(places), {"cone", "person", "stop", "light", *game.ROAD})
        self.assertEqual(len(set(places.values())), 8)
        self.assertEqual({thing(0.0).name for thing in plan.things()} - {"light_red", "light_yellow", "light_green"}, {"cone", "person", "stop", *game.ROAD})
        car = game.Car(plan, 0)
        car.touched.add("cone")
        car.touch()
        self.assertEqual(set(car.signs), set(places))

    def test_tc_vir_62_maps_of_the_simulator(self):
        """TC-VIR-62: the simulator hands over its maps: they come first, a race is on exactly this map, in its world, and the other way round if wanted. Garbage changes nothing."""
        file = HERE.parents[1] / "simulator" / "maps" / "practice" / "new02.npz"
        with mock.patch.dict(os.environ, VIRTUAL_MAPS=json.dumps([["Practice 2", str(file), "GARAGE"]])):
            maps = vc.maps_of_the_simulator()
        self.assertEqual((maps[0][0], maps[1][0]), ("Practice 2", "Oval"))
        plan, back = game.Plan(**maps[0][1]), game.Plan(**maps[0][1], reverse=True)
        with np.load(file) as z:
            size = z["size"]
        self.assertTrue(np.allclose(plan.board().size, size))
        self.assertTrue(np.allclose(plan.board().mid[::-1], back.board().mid))
        self.assertEqual(vc.stage.PLACES[plan.shape], "GARAGE")
        with mock.patch.dict(os.environ, VIRTUAL_MAPS="[1, 2"):
            self.assertEqual(vc.maps_of_the_simulator(), vc.BOARDS)

    def test_tc_vir_63_one_press(self):
        """TC-VIR-63: G before the programs have a picture is kept and sent when all have one, once. START of the simulator: warm-up first, and the race when all stand after it. SPACE ends both."""
        who = [vc.Driver("Race Car 27", Path("a")), vc.Driver(vc.SLOW, Path("a"), key="1"), vc.GUEST]
        state = lambda seen, laps=0.0, moving=False: dict(ready=True, watched=[seen, True, False], cars=[dict(laps=laps, moving=moving)] * 3)
        q = vc.Starter(who)
        q.ask("g")
        got = [q.go(state(t > 3), t) for t in np.arange(0.0, 9.0, 0.5)]
        self.assertEqual("".join(got), "g")
        self.assertGreater(got.index("g") * 0.5, 3 + vc.READY_S)
        q = vc.Starter(who, True)
        self.assertEqual("".join(q.go(state(True), t) for t in (0.0, 1.0, 2.0)), "w")
        self.assertEqual("".join(q.go(state(True, 0.5, True), t) for t in (3.0, 12.0)), "")
        self.assertEqual("".join(q.go(state(True, 1.1), t) for t in (13.0, 15.0, 18.0, 25.0)), "g")
        q = vc.Starter(who, True)
        q.stop()
        self.assertEqual("".join(q.go(state(True, 1.1), t) for t in (0.0, 5.0, 60.0)), "")

    def test_tc_vir_64_names(self):
        """TC-VIR-64: beside its number a car has no version, unless two different versions drive."""
        q = {n: vc.Driver(n) for n in ("Race Car 27", "Race Car 21", vc.SLOW, vc.OBEYS)}
        self.assertEqual(vc.called([q["Race Car 27"], q["Race Car 27"], q[vc.SLOW]]), ["Race car", "Race car", "Slow car"])
        self.assertEqual(vc.called([q["Race Car 27"], q["Race Car 21"], q[vc.OBEYS]]), ["Race Car 27", "Race Car 21", "Race car"])

    def test_tc_vir_65_the_small_map(self):
        """TC-VIR-65: a click on the small round map opens the whole one."""
        look = vc.Look(2, mock.Mock())
        look.go(1)
        self.assertEqual((look.view, look.me), ("behind", 1))
        look.mouse(cv2.EVENT_LBUTTONDOWN, 1142, 136)
        self.assertEqual(look.view, "above")


class StageTest(unittest.TestCase):
    """The 3D world of the simulator around the virtual cars. Only pictures: nothing here moves a car"""

    @classmethod
    def setUpClass(cls):
        world = vc.stage.world3d
        if not vc.stage.ready():
            raise unittest.SkipTest("the folder simulator/ is not there")
        world.load()
        while not world.prepare(1.0):
            pass
        if "broken" in world._state:
            raise unittest.SkipTest("no graphics card with OpenGL 3.3")
        cls.who = [vc.Driver("Race Car 27"), vc.Driver("Race Car 25"), vc.Driver(vc.SLOW), vc.Driver(vc.HANDS)]

    def setUp(self):
        self.plan = game.Plan(shape="bean", number=7, race=True, what="signs", cars=4)
        self.game = game.Game(self.plan)
        self.world = vc.world_of(self.plan)
        self.look = vc.Look(4, self.world)

    def state(self, me=None):
        s = self.game.state()
        s.update(watched=[True] * 4, ready=True, trouble=[], broken=[], seen=None)
        if me is not None:
            c = self.game.cars[me]
            eye = vc.stage.car_view.Eye(self.plan, me)
            jpeg = eye.see(self.game.t, c.pose(), self.game.seen_by(c))
            s["seen"] = jpeg, eye.over[:vc.stage.car_view.UPPER].tobytes() if eye.over is not None and eye.over.any() else None
        return s

    def picture(self, view, me=0, times=4):
        """The card gives the picture of a few draws before, so it is drawn until it stands still"""
        self.look.view, self.look.me = view, me
        s = self.state(me if view == "camera" else None)
        for _ in range(times):
            if view == "above":
                out = vc.show_game(self.plan, self.who, None, s, [[]] * 4, "", (self.world, s["cars"]))
                self.look.find_spots(s["cars"])
            else:
                out = self.look.draw(self.plan, self.who, s, s["cars"], [[]] * 4, "", "RACE", 0.0)
        return out, s

    def test_tc_vir_43_from_above(self):
        """TC-VIR-43: from above every car stands in the 3D picture where the game has it, in its own paint, no part of the road lies under the tables, and no sign covers a car."""
        img, s = self.picture("above")
        self.assertEqual(img.shape, (vc.H, vc.W, 3))
        found = []
        for i, q in enumerate(s["cars"]):
            (u, v), _ = self.world.dot(q["x"], q["y"], 2.0)
            part = img[int(v) - 16:int(v) + 17, int(u) - 24:int(u) + 25].reshape(-1, 3).astype(int)
            b, g, r = part.T
            found.append([int(q.sum()) for q in ((r > 150) & (g > 110) & (b < 90), (r > 130) & (g < 80) & (b < 80), (b > 130) & (r < 90))])
        self.assertGreater(found[0][0], 60)
        self.assertGreater(found[1][1], 60)
        self.assertGreater(found[2][2], 60)
        self.assertLess(max(found[0][1], found[1][0], found[3][0], found[3][1], found[3][2]), 40)
        board = self.plan.board()
        for side in (board.left, board.right):
            at = np.array([self.world.dot(*p)[0] for p in side[::15]])
            self.assertTrue((at[:, 0] > 0).all() and (at[:, 0] < vc.W - vc.SIDE).all() and (at[:, 1] > 66).all() and (at[:, 1] < vc.H - vc.FOOT).all())

    def test_tc_vir_44_click(self):
        """TC-VIR-44: a click on a car shows it from behind, a click on its table too; the buttons change the view and the car, 0 goes round, and nothing else is clicked by accident."""
        _, s = self.picture("above")
        click = lambda x, y: self.look.mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y))
        (u, v), _ = self.world.dot(s["cars"][2]["x"], s["cars"][2]["y"], 1.5)
        click(400, 330)
        self.assertEqual(self.look.view, "above")
        click(u, v)
        self.assertEqual((self.look.view, self.look.me), ("behind", 2))
        click(470, 694)
        self.assertEqual(self.look.view, "camera")
        click(658, 694)
        self.assertEqual((self.look.view, self.look.me), ("camera", 0))
        click(570, 694)
        self.assertEqual(self.look.view, "above")
        click(vc.W - 100, 26 + 158 + 60)
        self.assertEqual((self.look.view, self.look.me), ("behind", 1))
        got = []
        for _ in range(3):
            self.look.key(ord("0"))
            got.append(self.look.view)
        self.assertEqual(got, ["camera", "above", "behind"])
        self.look.key(ord("4"))
        self.assertEqual(self.look.me, 3)
        small = vc.Look(2, self.world)
        small.key(ord("4"))
        self.assertEqual((small.view, small.me), ("above", 0))
        name = self.world.name
        self.look.key(ord("v"))
        self.assertNotEqual(self.world.name, name)

    def test_tc_vir_45_behind(self):
        """TC-VIR-45: from behind one sees one's own car in its paint and the car in front of it, with the instruments of the simulator."""
        for c in self.game.cars:
            c.put((400 - round(24 * c.number / self.plan.board().step)) % self.plan.board().n)
        img, _ = self.picture("behind", 1)
        b, g, r = (img[480:630, 550:740].reshape(-1, 3).astype(int)).T
        self.assertGreater(int(((r > 150) & (g < 90) & (b < 90)).sum()), 2000)
        b, g, r = (img[240:480, 400:900].reshape(-1, 3).astype(int)).T
        self.assertGreater(int(((r > 170) & (g > 130) & (b < 90)).sum()), 150)
        self.assertIsNotNone(self.world.hud)

    def test_tc_vir_46_camera(self):
        """TC-VIR-46: the camera view is the picture that the program of the car really gets: the other car is where the camera has it. Without a picture yet it is dark, not wrong. It may also be the very first picture of a board: the 3D world stays on."""
        for c in self.game.cars:
            c.put((400 - round(24 * c.number / self.plan.board().step)) % self.plan.board().n)
        q = self.state(1)
        true = cv2.imdecode(np.frombuffer(q["seen"][0], np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(q["seen"][1])
        out = self.world.camera(q["cars"][1], q["seen"])
        there = np.frombuffer(q["seen"][1], np.uint8).reshape(-1, true.shape[1]) > 250
        there = cv2.erode(there.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        self.assertGreater(int(there.sum()), 200)
        small = cv2.resize(out, (true.shape[1], true.shape[0]), interpolation=cv2.INTER_AREA)[:there.shape[0]]
        want = cv2.LUT(true, self.world.tint)[:there.shape[0]]
        self.assertLess(float(np.abs(small[there].astype(int) - want[there]).mean()), 8)
        self.assertEqual(len(np.unique(self.world.camera(q["cars"][1], None))), 1)
        self.assertNotIn("broken", vc.stage.world3d._state)

    def test_tc_vir_52_solid_signs(self):
        """TC-VIR-52: every sign is a solid thing: it stands on the floor, its face is as large and as high as the one that the camera of the car sees, and it shows to the front. Of the traffic light the top lamp shines at red, the middle one at yellow, the bottom one at green."""
        lamp = {}
        for name in vc.traffic.cards.NAMES:
            with self.subTest(name):
                wide = 4.0
                v, order, unit = vc.traffic.solid(name, wide)
                P, N = v["pos"][:, :3] / 32767 * unit, v["normal"][:, :3] / 127
                self.assertAlmostEqual(float(P[:, 2].min()), 0.0, delta=0.01)
                self.assertLess(int(order.max()), len(v))
                plate = vc.traffic.plate(name, 0, 0, 0, wide)
                rows = np.flatnonzero(plate.there.max(1) > 128)
                self.assertAlmostEqual(float(P[:, 2].max()), plate.high * (1 - rows[0] / len(plate.there)), delta=0.1)
                front = (N[:, 0] > 0.9) & (P[:, 0] > 0)
                self.assertGreater(int(front.sum()), 10)
                a, b, c = (P[order.reshape(-1, 3)[:, k]] for k in range(3))
                face = front[order.reshape(-1, 3)].all(1)
                self.assertTrue((np.cross(b - a, c - a)[face][:, 0] > -1e-3).all(), "a triangle that shows to the back")
                if name in vc.traffic.cards.LAMPS:
                    on = v["stuff"][:, 2] == 255
                    lamp[name] = float(P[on, 2].mean())
        self.assertGreater(lamp["light_red"], lamp["light_yellow"] + 0.5)
        self.assertGreater(lamp["light_yellow"], lamp["light_green"] + 0.5)

    def test_tc_vir_53_signs_in_the_picture(self):
        """TC-VIR-53: in the picture from behind the STOP sign stands where the game has it, and in the camera view only as the camera has seen it, not a second time from the 3D room."""
        c, i = self.game.cars[1], dict(self.plan.signs())["stop"]
        c.put((i - round(24 / c.board.step)) % c.board.n)
        for q in (self.game.cars[0], *self.game.cars[2:]):
            q.put((i + c.board.n // 2 + 60 * q.number) % c.board.n)
        red = lambda img: (img[..., 2].astype(int) > 120) & (img[..., 1] < 70) & (img[..., 0] < 80)
        behind, s = self.picture("behind", 1, 6)
        x, y, _ = game.beside(c.board, i)
        (u, v), far = self.world.dot(x, y, vc.traffic.LIFT + game.SIZE / 2)
        self.assertGreater(far, 0)
        self.assertGreater(int(red(behind)[int(v) - 14:int(v) + 15, int(u) - 14:int(u) + 15].sum()), 150)
        self.picture("camera", 1)
        self.assertEqual(self.world.scene.stands, [])

    def test_tc_vir_55_cone_and_person(self):
        """TC-VIR-55: the cone and the person are solid things on the floor, as wide and as high as the race program knows them, and they are in the view from above and in the camera view."""
        for name, (wide, high) in vc.traffic.THINGS.items():
            with self.subTest(name):
                v, order, unit = vc.traffic.solid(name, wide)
                P = v["pos"][:, :3] / 32767 * unit
                self.assertAlmostEqual(float(P[:, 2].min()), 0.0, delta=0.01)
                self.assertAlmostEqual(float(P[:, 2].max()), high, delta=0.1)
                self.assertAlmostEqual(float(np.ptp(P[:, 1])), wide, delta=0.15)
                self.assertLess(int(order.max()), len(v))
        plan = game.Plan(shape="bean", number=7, what="objects")
        world = vc.world_of(plan)
        g = game.Game(plan)
        c, places = g.cars[0], dict(plan.signs())
        c.put((places["cone"] - round(26 / c.board.step)) % c.board.n)
        for _ in range(6):
            world.shot("above", 0, [c.tell()], [[]], 0.0)
        self.assertEqual(len(world.scene.stands), 2)
        eye = vc.stage.car_view.Eye(plan, 0)
        img = cv2.imdecode(np.frombuffer(eye.see(0.0, c.pose()), np.uint8), cv2.IMREAD_COLOR).astype(int)
        red = (img[..., 2] > 1.8 * img[..., 1]) & (img[..., 2] > 1.8 * img[..., 0]) & (img[..., 2] > 60)
        self.assertGreater(int(red.sum()), 60)
        self.assertTrue(eye.over.any())

    def test_tc_vir_57_the_person_walks(self):
        """TC-VIR-57: the person looks to the cars while they wait. When they cross they look the way they go, on the way back too, and their legs move: all eight pictures of two steps are shown, each on the floor."""
        plan = game.Plan(shape="oval", number=7, what="objects")
        i = dict(plan.signs())["person"]
        thing = [q for q in plan.things() if q(0.0).name == "person"][0]
        facing, pose = vc.traffic.walking(thing, 1.0)
        self.assertIsNone(pose)
        self.assertAlmostEqual(math.cos(facing - thing(1.0).facing), 1.0, places=6)
        for begin in (game.WAIT_S, 2 * game.WAIT_S + game.WALK_S):
            poses = set()
            for t in np.linspace(begin + 0.4, begin + game.WALK_S - 0.4, 200):
                facing, pose = vc.traffic.walking(thing, t)
                a, b = thing(t), thing(t + 0.05)
                self.assertGreater(math.cos(facing - math.atan2(b.y - a.y, b.x - a.x)), 0.999)
                poses.add(pose)
            self.assertEqual(poses, set(range(8)))
        for pose in range(8):
            v, order, unit = vc.traffic.solid("person", 2.9, pose=pose)
            self.assertAlmostEqual(float(v["pos"][:, 2].min()) / 32767 * unit, 0.0, delta=0.01)

    def test_tc_vir_47_smooth(self):
        """TC-VIR-47: between two states a car goes on evenly, over the end of the circle too; a car that was put back to the start jumps there at once."""
        smooth, seen = vc.stage.Smooth(), []
        for k in range(20):
            smooth.add(dict(t=k * 0.04, cars=[dict(x=2.0 * k, y=0.0, v=50.0, th=3.1 + 0.01 * k)]), 100 + k * 0.04)
            seen += [smooth.cars(100 + k * 0.04 + d)[0]["x"] for d in (0.0, 0.02)]
        steps = np.diff(seen[10:])
        self.assertLess(steps.max() - steps.min(), 0.2)
        self.assertAlmostEqual(steps.mean(), 1.0, delta=0.05)
        smooth.add(dict(t=0.8, cars=[dict(x=500.0, y=0.0, v=0.0, th=0.0)]), 100.8)
        self.assertEqual(smooth.cars(100.8 + 0.03)[0]["x"], 500.0)
        smooth.add(dict(t=0.0, cars=[dict(x=1.0, y=0.0, v=0.0, th=0.0)]), 101)
        self.assertEqual(smooth.cars(101)[0]["x"], 1.0)

    def test_tc_vir_48_without(self):
        """TC-VIR-48: without the folder of the simulator, or when the card cannot do it, there is the flat board and the game goes on. With QR cards there is no road, and only the camera view."""
        with mock.patch.object(vc.stage, "ready", lambda: False):
            self.assertIsNone(vc.world_of(self.plan))
        with mock.patch.object(vc.stage, "Stage", side_effect=RuntimeError("no")), mock.patch("sys.stderr"):
            self.assertIsNone(vc.world_of(self.plan))
        flat = vc.Look(4, None)
        flat.find_spots(self.state()["cars"])
        flat.mouse(cv2.EVENT_LBUTTONDOWN, vc.W - 100, 60)
        self.assertEqual(flat.view, "above")
        sheet = vc.Sheet(self.plan, vc.W - vc.SIDE - 28, vc.H - vc.FOOT - 124, 20, 72)
        self.assertEqual(vc.show_game(self.plan, self.who, sheet, self.state(), [[]] * 4, "").shape, (vc.H, vc.W, 3))
        cards = game.Plan(what="qr", cars=1)
        world = vc.world_of(cards)
        self.assertIsNone(world.scene)
        q = game.Game(cards).state()
        self.assertEqual(world.follow("behind", 0, q["cars"], [[]], 0.0, None, vc.values(cards, self.who[:1], q["cars"], 0, "RACE", 0.0)).shape, (vc.H, vc.W, 3))

    def test_tc_vir_49_hands(self):
        """TC-VIR-49: the hands in front of the webcam can drive a virtual car: they are in the list, the word for a start is hands, their window is large enough to see oneself, and the instruments say YOU DRIVE."""
        self.assertIn(vc.HANDS, [d.name for d in vc.drivers()])
        file = next(d.file for d in vc.drivers() if d.name == vc.HANDS)
        self.assertEqual((file.name, file.exists()), ("hand_car.py", True))
        plan, who = vc.from_words(["race", "hands", "27"], self.who)
        self.assertEqual([d.name for d in who], [vc.HANDS, "Race Car 27"])
        cars = [dict(q, moving=True) for q in self.state()["cars"]]
        self.assertEqual([vc.values(self.plan, self.who, cars, i, "WARM-UP", 0.0)["word"] for i in (0, 3)], ["WARM-UP", "YOU DRIVE"])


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


class EndTest(unittest.TestCase):
    """What the window does when something ends"""

    def test_tc_vir_58_a_camera_that_ends(self):
        """TC-VIR-58: a camera that ends with a mistake says which one, the game hands it on, and the window shows it instead of waiting."""
        near, far = mp.Pipe()
        with mock.patch.object(vc.car_view, "Eye", side_effect=ModuleNotFoundError("No module named 'dark_room'")), mock.patch("sys.stderr"):
            vc.car_view.watch(None, 0, far)
        its, pipe = mp.Pipe()
        game_ = threading.Thread(target=game.serve, args=(game.Plan(), its, [near], ["127.0.0.77"], (), (23958, 23959)), daemon=True)
        game_.start()
        end, state = time.time() + 20, None
        while time.time() < end and not (state and state["broken"]):
            pipe.send(("state", None))
            state = pipe.recv()
            time.sleep(0.05)
        pipe.send(("quit",))
        game_.join(5)
        self.assertEqual(state["broken"], ["Camera 1 stopped: ModuleNotFoundError: No module named 'dark_room'"])
        self.assertIn("Press M", vc.trouble_of(state))
        self.assertEqual(vc.trouble_of(dict(state, broken=[])), "")

    def test_tc_vir_59_closed_by_its_x(self):
        """TC-VIR-59: the X of the window ends the game without a mistake. (OpenCV does not forgive a call for a window that is gone: the simulator then said "That page had a problem".)"""
        gone = mock.Mock(side_effect=cv2.error("NULL window"))
        first = mock.Mock(side_effect=[None])
        table = mock.Mock(**{"news.return_value": None})
        calls = iter([first, *[gone] * 5])
        with mock.patch.multiple(vc.cv2, setMouseCallback=lambda *a: next(calls)(*a), imshow=mock.Mock(), waitKey=lambda *_: -1, waitKeyEx=lambda *_: -1, getWindowProperty=lambda *_: 0.0), \
             mock.patch.object(vc, "Table", lambda *_: table), mock.patch.object(vc, "world_of", lambda *_: None):
            self.assertFalse(vc.play(game.Plan(), [vc.GUEST]))
        table.close.assert_called_once()

    def test_tc_vir_66_keys_as_buttons(self):
        """TC-VIR-66: every key of the game and of the first page is also a button under the picture. A click there counts once, and the car or board beside it gets nothing of it"""
        for strip, keys in ((vc.KEYS, "wg hm\x1b"), (vc.PICKS, "\x1b\r")):
            did = []
            with mock.patch.multiple(vc.cv2, setMouseCallback=mock.Mock(), waitKeyEx=lambda *_: -1):
                vc.Window.use(strip, lambda *q: did.append(q))
                for i, k in enumerate(keys):
                    vc.Window.mouse(vc.cv2.EVENT_LBUTTONDOWN, int((i + 0.5) * vc.W / len(keys)), vc.H + 20)
                    self.assertEqual(vc.Window.key(1), ord(k))
                    self.assertEqual(vc.Window.key(1), -1)
                self.assertEqual(did, [])
                vc.Window.mouse(vc.cv2.EVENT_LBUTTONDOWN, 300, 200)
                self.assertEqual(len(did), 1)
                self.assertEqual(vc.Window.key(1), -1)
        img = vc.np.full((vc.H, vc.W, 3), 90, vc.np.uint8)
        out = vc.KEYS.under(img)
        self.assertEqual(out.shape, (vc.H + vc.paint.Strip.HIGH, vc.W, 3))
        self.assertTrue((out[:vc.H] == img).all())      # nothing of the picture is covered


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
