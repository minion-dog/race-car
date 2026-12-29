"""What the camera of a virtual car sees: other cars, the night, traffic signs.
Run: python -m unittest discover -s virtual_car/tests"""
import math
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "signs")]
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import car_view  # noqa: E402
import game  # noqa: E402
import toy  # noqa: E402

BOARD = dict(shape="bean", number=7)
EYES = {}      # the camera of a plan is made only once, that takes seconds


class PictureTest(unittest.TestCase):
    """What the camera sees"""

    @staticmethod
    def look(plan, number=0, t=0.0, others=None):
        """A picture of this car's camera at the start. others: what it is told about the other cars (None = what the game says)"""
        g = game.Game(plan)
        eye = car_view.Eye(plan, number)
        return cv2.imdecode(np.frombuffer(eye.see(t, g.cars[number].pose(), g.seen_by(g.cars[number]) if others is None else others), np.uint8), 1).astype(int), eye, g

    def test_tc_vir_12_other_car(self):
        """TC-VIR-12: in a race the car behind sees the yellow car in front at the right place in the picture. A ghost sees only the road."""
        for race in (True, False):
            plan = game.Plan(**BOARD, race=race, cars=2)
            (img, eye, g), (road, _, _) = self.look(plan, 1), self.look(plan, 1, others=())
            v, u = np.nonzero(np.abs(img - road).max(2) > 25)
            if not race:
                self.assertEqual(len(v), 0)
                continue
            self.assertGreater(len(v), 800)
            x, y, th = g.cars[1].pose()[:3]
            to = (complex(*g.cars[0].middle()) - complex(x, y)) * complex(math.cos(th), -math.sin(th))
            u0, v0 = toy.project(np.array([to.real]), np.array([to.imag]), np.array([2.0]), eye.camera.lens, eye.camera.mount)
            self.assertAlmostEqual(float(np.median(u)), float(u0[0]), delta=12)
            self.assertAlmostEqual(float(np.median(v)), float(v0[0]), delta=16)
            yellow = [(np.minimum(q[..., 1], q[..., 2]) - q[..., 0] > 20).sum() for q in (img, road)]
            self.assertGreater(yellow[0], 60)
            self.assertLess(yellow[1], 5)

    def test_tc_vir_13_night(self):
        """TC-VIR-13: at night the picture is dark, and the board right before the car is lit by its own blue lamps. The screen of a phone shines by itself: the sign program reads it there too."""
        import signs
        day, night = (self.look(game.Plan(**BOARD, night=q))[0] for q in (False, True))
        self.assertGreater(day[200:].mean(), 80)
        self.assertLess(night[200:260].mean(), 12)
        spot = night[325:355, 20:120].reshape(-1, 3).mean(0)
        self.assertGreater(spot[0], 30)
        self.assertGreater(spot[0], 3 * spot[2])
        plan = game.Plan(**BOARD, night=True, what="signs")
        self.assertIn("stop", self.read(signs, plan, dict(plan.signs())["stop"], 0.0))

    @staticmethod
    def read(signs, plan, which, t):
        """What the reader of the sign program reads on the way to the sign at this point of the road"""
        g, eye = game.Game(plan), EYES.setdefault(id(plan), (plan, None))[1] or car_view.Eye(plan, 0)
        EYES[id(plan)] = plan, eye
        reader, car, out = signs.Reader((*eye.camera.lens, eye.camera.mount[2])), g.cars[0], set()
        for cm in (22, 26, 30, 34):
            car.put(which - round(cm / car.board.step))
            out.update(q.name for q in reader.read(cv2.imdecode(np.frombuffer(eye.see(t, car.pose()), np.uint8), 1)) if q.sure > 0.7)
        return out

    def test_tc_vir_14_signs(self):
        """TC-VIR-14: the signs stand beside the road and not on any piece of it, look at the cars that come, and the reader of the sign program reads them out of the picture."""
        import signs
        for shape in (BOARD, dict(shape="L", number=5), dict(shape="white1"), dict(shape="oval", number=4101)):
            plan = game.Plan(**shape, what="signs")
            b = plan.board()
            for i in game.quiet_places(b, 2):
                x, y, facing = game.beside(b, i)
                self.assertGreater(np.hypot(*(b.mid - (x, y)).T).min(), min(b.half_left.min(), b.half_right.min()) + 2.5, shape)
                self.assertLess(math.cos(facing - b.way[i]), -0.99)
        plan = game.Plan(**BOARD, what="signs")
        self.assertEqual([self.read(signs, plan, dict(plan.signs())[which], t) for which, t in (("stop", 0.0), ("light", 1.0), ("light", 9.0))], [{"stop"}, {"light_red"}, {"light_green"}])

    def test_tc_vir_50_more_signs(self):
        """TC-VIR-50: the second choice of signs: SPEED 50, people, bump and END stand in this order along the road, beside it, and the reader of the sign program reads every one of them, by day and at night."""
        import signs
        for night in (False, True):
            plan = game.Plan(**BOARD, what="road", night=night)
            b, stand = plan.board(), plan.signs()
            self.assertEqual([name for name, _ in stand], ["limit_50", "people", "bump", "end"])
            self.assertEqual([i for _, i in stand], sorted(i for _, i in stand))
            for name, i in stand:
                x, y, _ = game.beside(b, i)
                self.assertGreater(np.hypot(*(b.mid - (x, y)).T).min(), min(b.half_left.min(), b.half_right.min()) + 2.5)
                self.assertIn(name, self.read(signs, plan, i, 0.0), "night" if night else "day")

    def test_tc_vir_15_lights(self):
        """TC-VIR-15: the traffic light goes from red to green to yellow and begins again."""
        t, seen = 0.0, []
        while t < 40:
            if not seen or seen[-1] != game.light(t):
                seen.append(game.light(t))
            t += 0.1
        self.assertEqual(seen[:6], ["light_red", "light_green", "light_yellow"] * 2)

    def test_tc_vir_23_cards(self):
        """TC-VIR-23: where the car starts it sees the first QR card, and the reader of QR Bridges reads it: its number and which card comes next. Nothing of a road is in the picture."""
        import pilot
        plan = game.Plan(what="qr")
        (x, y, way), eye = plan.cards()[1], car_view.Eye(plan, 0)
        img = cv2.imdecode(np.frombuffer(eye.see(0.0, (x + 22 * math.cos(way), y + 22 * math.sin(way), way, 0.0, 0.0, 0.0)), np.uint8), 1)
        cards = pilot.Eyes().look(img)[0]
        self.assertEqual([(q.number, q.next, q.way) for _, q in cards if q], [(1, 2, "LEFT")])
        self.assertAlmostEqual(next(s.far for s, q in cards if q), 65 - 22 - toy.AHEAD, delta=4)
        road = self.look(game.Plan(**BOARD))[0]
        self.assertLess((img[330:] < 60).sum(), 0.2 * (road[230:] < 60).sum())


if __name__ == "__main__":
    unittest.main()
