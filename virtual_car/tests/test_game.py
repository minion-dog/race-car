"""The game of the virtual cars: how they drive, how they crash, and whether the referee counts right.
Run: python -m unittest discover -s virtual_car/tests"""
import math
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent)]
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import numpy as np  # noqa: E402
import game  # noqa: E402
import sim  # noqa: E402
import toy  # noqa: E402

BOARD = dict(shape="bean", number=7)


def drive(g, seconds, *gas):
    """The cars go straight on, each with its throttle"""
    for _ in range(round(seconds / sim.STEP)):
        for i, q in enumerate(gas):
            g.hear(i, 0x7A, q)
        g.step()


class GameTest(unittest.TestCase):
    """How the cars drive and what the referee says"""

    def test_tc_vir_4_guests(self):
        """TC-VIR-4: other PCs that all use the same address get different cars, always the same one, and no car is given away twice."""
        who = game.Guests([1, 3])
        self.assertEqual([who(q) for q in ("a", "b", "a", "c", "b")], [1, 3, 1, None, 3])

    def test_tc_vir_6_ghosts(self):
        """TC-VIR-6: ghosts stand at the same place, do the same with the same commands, do not see each other and drive through each other."""
        g = game.Game(game.Plan(**BOARD, cars=3))
        self.assertEqual(len({c.middle() for c in g.cars}), 1)
        drive(g, 1.5, 0xA0, 0xA0, 0x80)
        a, b, c = g.cars
        self.assertEqual(a.middle(), b.middle())
        self.assertGreater(a.driven, 20)
        self.assertEqual(c.driven, 0)
        self.assertEqual([g.seen_by(q) for q in g.cars], [[], [], []])
        self.assertEqual([q.hits + q.was_hit for q in g.cars], [0, 0, 0])

    def test_tc_vir_7_crash(self):
        """TC-VIR-7: in a race they start one behind the other and see each other. A car that drives into a standing one gets the hit, once, pushes it on, is slower itself, and never drives through it."""
        g = game.Game(game.Plan(**BOARD, race=True, cars=2))
        front, back = g.cars
        self.assertAlmostEqual(abs(complex(*front.middle()) - complex(*back.middle())), game.GRID, delta=1.5)
        self.assertEqual([q[0] for q in g.seen_by(back)], [0])
        before, fast = front.middle(), 0.0
        for _ in range(600):
            drive(g, sim.STEP, 0x80, 0xA0)
            deep = game.overlap(*(toy.corners(*c.middle(), c.car["th"]) for c in g.cars))
            self.assertTrue(deep is None or deep[0] < 0.5, deep)
            if not back.hits:
                fast = max(fast, back.car["v"])
            elif back.hits == 1 and fast:
                self.assertLess(back.car["v"], 0.7 * fast)
                fast = 0.0
        self.assertEqual((back.hits, back.was_hit, front.hits, front.was_hit), (1, 0, 0, 1))
        self.assertGreater(abs(complex(*front.middle()) - complex(*before)), 1.0)

    def test_tc_vir_28_overtaking(self):
        """TC-VIR-28: who comes from behind and is a car length ahead later has overtaken the other one, once. Side by side nobody has, and also not when they are on opposite sides of the round road."""
        g = game.Game(game.Plan(**BOARD, race=True, cars=2))
        front, back = g.cars
        n, step = front.board.n, front.board.step
        got = []
        for ahead in (-22, -9, -5, 3, 6, -3, 5, 12, 6, -5, 10, 40, 100, 190, -190, -100, -40, -12, 9):        # so many cm the second car is ahead of the first one
            front.place, back.place = 50, round(50 + ahead / step) % n
            g.order(front, back)
            got.append((ahead, front.passed, back.passed))
        self.assertEqual([q[2] for q in got], [0] * 7 + [1] * 11 + [2], got)
        self.assertEqual({q[1] for q in got}, {0}, got)
        front.place, back.place = 50, round(50 - 12 / step) % n
        g.order(front, back)
        self.assertEqual((front.passed, back.passed), (1, 2))

    def test_tc_vir_8_overlap(self):
        """TC-VIR-8: two boxes: how deep they are in each other and in which direction, also when they stand at an angle; None as soon as there is room between them."""
        A = toy.corners(0, 0, 0)
        deep, n = game.overlap(A, toy.corners(6, 0, 0))
        self.assertAlmostEqual(deep, 1.0)
        self.assertAlmostEqual(n, 1 + 0j)
        self.assertAlmostEqual(game.overlap(A, toy.corners(0.5, -3.0, math.pi))[0], 0.3)
        self.assertIsNone(game.overlap(A, toy.corners(7.05, 0, 0)))
        self.assertIsNone(game.overlap(A, toy.corners(6.0, 4.5, math.pi / 4)))                 # the boxes around them would touch, the cars do not
        self.assertIsNotNone(game.overlap(A, toy.corners(4.5, 0, math.pi / 2)))

    def test_tc_vir_9_referee(self):
        """TC-VIR-9: a run begins when the car moves. After 60 seconds its laps are written down and stay, however far it drives on. It ends when the car stands, and the next one begins at zero."""
        g = game.Game(game.Plan(**BOARD))
        c = g.cars[0]
        drive(g, 1.0, 0x80)
        self.assertIsNone(c.run_)
        for k in range(round(62 / sim.STEP)):                                     # a hand carries it round: 50 cm/s along the middle of the road
            at = k * sim.STEP * 50 / c.board.step
            i = int(at) % c.board.n
            c.car.update(x=c.board.mid[i, 0] - sim.MIDDLE * math.cos(c.board.way[i]), y=c.board.mid[i, 1] - sim.MIDDLE * math.sin(c.board.way[i]), th=c.board.way[i], v=50.0)
            g.step()
        q = c.tell()
        right = 60 * 50 / c.board.lap
        self.assertAlmostEqual(q["laps60"], right, delta=0.05)
        self.assertGreater(q["laps"], right + 0.1)
        self.assertAlmostEqual(q["best"], c.board.lap / 50, delta=0.1)
        self.assertEqual((q["outs"], q["hits"]), (0, 0))
        drive(g, 4.0, 0x80)
        self.assertEqual((c.run_, len(c.runs)), (None, 1))
        self.assertAlmostEqual(c.tell()["laps60"], right, delta=0.05)              # still to be seen
        drive(g, 1.0, 0xA0)
        self.assertLess(c.tell()["laps"], 0.3)
        self.assertIsNone(c.tell()["laps60"])

    def test_tc_vir_10_off_the_road(self):
        """TC-VIR-10: straight on in a bend: it is off the road, once, and the referee does not take the car away."""
        g = game.Game(game.Plan(**BOARD))
        drive(g, 4.0, 0xA0)
        q = g.cars[0].tell()
        self.assertTrue(q["out"])
        self.assertEqual(q["outs"], 1)
        g.home()
        self.assertFalse(g.cars[0].tell()["out"])
        self.assertEqual(g.cars[0].car["v"], 0.0)

    def test_tc_vir_11_late(self):
        """TC-VIR-11: a command works at the moment it arrived, not when the game gets to it, and all in all the car answers as late as the simulator of the tests."""
        g = game.Game(game.Plan(**BOARD))
        g.hear(0, 0x7A, 0xB0, t=0.5)
        t = 0.0
        while g.cars[0].car["v"] < 1.0:
            g.step()
            t = g.t
            self.assertLess(t, 2)
        own = g.cars[0].habits["dead_gas"]
        self.assertAlmostEqual(t - 0.5 + game.DRAW_S + sim.MEAN_LATE_S, own, delta=0.05)
        self.assertEqual(sum(g.step() != [] for _ in range(round(12 / sim.STEP))) // 12, 25)     # and its camera takes 25 pictures a second

    def test_tc_vir_22_cards(self):
        """TC-VIR-22: with QR cards there is no road that a car could leave. The next card counts when the car comes near it, any other card does not."""
        plan = game.Plan(what="qr")
        g = game.Game(plan)
        c, (cards, _) = g.cars[0], plan.cards()
        drive(g, 0.5, 0xA0)
        seen = []
        for k in (1, 0, 0, 2, 1, 2, 3, 0):
            _, x, y, facing = cards[k]
            c.car.update(x=x + 38 * math.cos(facing) - sim.MIDDLE * math.cos(facing + math.pi), y=y + 38 * math.sin(facing) - sim.MIDDLE * math.sin(facing + math.pi), th=facing + math.pi, v=10.0)
            g.step()
            seen.append(round(4 * c.tell()["laps"]))
        self.assertEqual(seen, [0, 1, 1, 1, 2, 3, 4, 5])
        self.assertEqual((c.tell()["outs"], c.tell()["out"]), (0, False))
        self.assertIsNotNone(c.tell()["best"])

    def test_tc_vir_25_signs(self):
        """TC-VIR-25: the referee sees whether a car stood at the STOP sign and whether it passed the light at red. A sign counts once a lap, and only in the 60 seconds."""
        def pass_by(g, name, stand, red):
            """Carried past a sign at 40 cm/s. stand: it stands before it for so many seconds"""
            c = g.cars[0]
            i = dict(g.plan.signs())[name]
            step = 40 * sim.STEP / c.board.step
            at, end = i - 50 / c.board.step, i + 12 / c.board.step
            while at < end:
                g.t = c.t = max(c.t, 0.0) if name == "stop" else 3.0 if red else 10.0
                stands = stand > 0 and i - at < 25 / c.board.step
                stand -= sim.STEP if stands else 0
                at += 0 if stands else step
                k = int(at) % c.board.n
                c.car.update(x=c.board.mid[k, 0] - sim.MIDDLE * math.cos(c.board.way[k]), y=c.board.mid[k, 1] - sim.MIDDLE * math.sin(c.board.way[k]), th=c.board.way[k], v=0.0 if stands else 40.0)
                g.step()
            return c.tell()["obeyed"], c.tell()["missed"]
        for name, stand, red, right in (("stop", 1.5, False, (1, 0)), ("stop", 0.0, False, (0, 1)), ("stop", 0.4, False, (0, 1)), ("light", 0.0, False, (1, 0)), ("light", 0.0, True, (0, 1))):
            with self.subTest(name=name, stand=stand, red=red):
                g = game.Game(game.Plan(**BOARD, what="signs"))
                g.cars[0].put(dict(g.plan.signs())[name] - round(50 / g.cars[0].board.step))
                self.assertEqual(pass_by(g, name, stand, red), right)


    def test_tc_vir_51_slow_signs(self):
        """TC-VIR-51: at SPEED 50, people and bump the referee looks how fast the car passes; END allows everything and is not counted."""
        for name, v, right in (("limit_50", 45.0, (1, 0)), ("limit_50", 60.0, (0, 1)), ("people", 30.0, (1, 0)), ("people", 45.0, (0, 1)), ("bump", 26.0, (1, 0)), ("bump", 40.0, (0, 1)), ("end", 90.0, (0, 0))):
            with self.subTest(name=name, v=v):
                g = game.Game(game.Plan(**BOARD, what="road"))
                c, i = g.cars[0], dict(g.plan.signs())[name]
                at, end = i - 20 / c.board.step, i + 12 / c.board.step
                c.put(round(at))
                while at < end:
                    at += v * sim.STEP / c.board.step
                    k = int(at) % c.board.n
                    c.car.update(x=c.board.mid[k, 0] - sim.MIDDLE * math.cos(c.board.way[k]), y=c.board.mid[k, 1] - sim.MIDDLE * math.sin(c.board.way[k]), th=c.board.way[k], v=v)
                    g.step()
                self.assertEqual((c.tell()["obeyed"], c.tell()["missed"]), right)

    def test_tc_vir_54_cone_and_person(self):
        """TC-VIR-54: the person walks from one side of the road to the other and back and waits outside the lines. The referee counts who drives past the cone and the person without touching them, once a lap."""
        plan = game.Plan(**BOARD, what="objects")
        b, places = plan.board(), dict(plan.signs())
        i = places["person"]
        at = [game.across(b, i, t) for t in np.arange(0, 2 * (game.WAIT_S + game.WALK_S), 0.1)]
        self.assertAlmostEqual(max(at), b.half_left[i] + game.WAITS)
        self.assertAlmostEqual(min(at), -b.half_right[i] - game.WAITS)
        self.assertLess(np.abs(np.diff(at)).max(), 0.8)                         # no jumps
        self.assertGreater(game.room_to_wait(b, i), 0.0)
        middle = game.WAIT_S + game.WALK_S / 2                                  # then the person is on the road
        for name, side, t, right in (("cone", 3.0, 0.0, (0, 1)), ("cone", -3.0, 0.0, (1, 0)), ("person", 0.0, 0.0, (1, 0)), ("person", 0.0, middle, (0, 1))):
            with self.subTest(name=name, side=side, t=t):
                g = game.Game(plan)
                c, i = g.cars[0], places[name]
                at, end = i - 25 / b.step, i + 16 / b.step
                c.put(round(at))
                while at < end:
                    at += 40 * sim.STEP / b.step
                    k = int(at) % b.n
                    x, y = b.mid[k] + side * b.normal[k]
                    c.t = t
                    c.car.update(x=x - sim.MIDDLE * math.cos(b.way[k]), y=y - sim.MIDDLE * math.sin(b.way[k]), th=b.way[k], v=40.0)
                    g.step()
                self.assertEqual((c.tell()["obeyed"], c.tell()["missed"]), right)


if __name__ == "__main__":
    unittest.main()
