"""A road that splits in two, with NO ENTRY on one of the paths (forks.py). Drawn pictures and a calculated car are not the real car.
Run: python -m unittest discover -s signs/tests"""
import math
import os
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent, HERE.parents[1] / "sim") if str(q) not in sys.path]
from test_driver import OnTheRoad, sign_driver  # noqa: E402
import forks  # noqa: E402
import rules  # noqa: E402
import two_paths  # noqa: E402

GAP = 5.0                                                  # from one dash to the next (cm)


def bend(r, n, x=0.0):
    """n dashes on a bend to the left with this radius (cm; less than 0: to the right) that begins x cm ahead"""
    a = GAP * np.arange(1, n + 1) / abs(r)
    return np.stack([x + abs(r) * np.sin(a), r * (1 - np.cos(a))], 1)


def ahead(a, b, left=0.0):
    x = np.arange(a, b, GAP)
    return np.stack([x, 0 * x + left], 1)


def place(line, k):
    """The place on this line k cm behind its beginning"""
    size = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    return np.array([np.interp(k, size, line[:, q]) for q in (0, 1)])


def drive(job):
    """A warm-up lap and 12 s of race on the board with two paths: did the lap end, which paths did it take, how far beside the road was it (cm)?"""
    cv2.setNumThreads(1)
    closed, seed, behind, reverse = job
    r = two_paths.Drive(sign_driver.SignDriver(auto=True), seed, closed, behind=behind, reverse=reverse)
    r.start(learn=True)
    r.run(32.0, word="MAP READY")
    done = r.command[2] == "MAP READY"
    if done:
        r.start(stand=0.5)
        r.run(12.0)
    return done, r.where(), r.off()


class Forks(unittest.TestCase):
    def test_tc_sgn_49_two_paths(self):
        """TC-SGN-49: the road goes on straight and also turns off, to the left or to the right, and the sign stands on one of the two. Both paths are found, and which one is closed."""
        rng = np.random.default_rng(1)
        for r in (24.0, -24.0, 32.0, -40.0):
            for before in (18.0, 11.0, 4.0, -1.0):         # so far before the place where they part the car is
                off, on = bend(r, 6, before), ahead(before + 2, before + 32)
                road = ahead(before - GAP * 6 + 2, before + 1)
                road = road[road[:, 0] > 7.5]
                for closed, free in ((on, off), (off, on)):
                    sign = place(np.concatenate([[(before, 0.0)], closed]), 27.0)
                    keep = np.hypot(*(free - sign).T) > 0
                    both = np.concatenate([road, on, off[np.abs(off[:, 1]) > 3.0], ahead(before + 2, before + 3) + 40])[..., :]
                    both, found = both[np.hypot(*(both - sign).T) > 1.5], 0
                    for noise in (0.0, *[0.25] * 10):      # cm. In a noisy picture they may be missed now and then: three of five pictures are enough
                        two = forks.find(both + rng.normal(0, 1, both.shape) * noise, sign)
                        self.assertTrue(noise or two is not None, (r, before, closed is on))
                        if two is not None:
                            found += 1
                            self.assertLess(forks.away(sign, two[0]), 0.1)
                            self.assertGreater(forks.away(sign, two[1]), forks.APART)
                            self.assertLess(forks.away(free[keep][:3], two[1]).max(), 2.5)
                    self.assertGreaterEqual(found, 8, (r, before, closed is on))

    def test_tc_sgn_50_one_road(self):
        """TC-SGN-50: a road without a junction is never taken for two paths: the sign stands beside it or on it, on a straight piece or behind a bend, another lane lies beside it, and there are specks on the paper."""
        rng = np.random.default_rng(2)
        for k in range(300):
            r = rng.choice([1e6, 60.0, -60.0, 30.0, -30.0])
            road = np.concatenate([ahead(8, 14), bend(r, 9, 11.0)])
            i, side = int(rng.integers(4, 9)), rng.choice([-1, 1])
            way = road[i] - road[i - 1]
            normal = np.array([-way[1], way[0]]) / np.hypot(*way)
            lane = road + side * 15.0 * normal             # its middle line, as dashes
            sign = road[i] + (side * rng.uniform(9.0, 12.5) if k % 2 else rng.uniform(-1.5, 1.5)) * normal
            specks = np.stack([rng.uniform(8, 50, 2), rng.uniform(-25, 25, 2)], 1)
            seen = np.concatenate([road, lane, specks]) + rng.normal(0, 0.25, (2 * len(road) + 2, 2))
            all_, line = np.concatenate([seen, [sign, (5.0, 0.0)]]), forks.longer(road, 40.0)

            def blocked(a, b):                             # a solid line lies 6.5 cm beside the road, on both sides
                q = all_[a] + (all_[b] - all_[a]) * np.linspace(0, 1, 15)[:, None]
                far = forks.away(q, line)
                return bool((far > 6.5).any() and (far < 6.5).any())

            self.assertIsNone(forks.find(seen, sign, blocked), (k, r))

    def test_tc_sgn_51_painted_out(self):
        """TC-SGN-51: in the picture that the race program gets, the closed path is gone and the open one is still there. Nothing changes above the floor. Without two paths it is the very same picture."""
        for closed, behind, seed in (("straight", 24.0, 1), ("turn", 29.0, 1), ("straight", 26.0, 2)):
            r = two_paths.Drive(sign_driver.SignDriver(auto=True), seed, closed, behind=behind, reverse=seed == 2)
            r.stand(1.0)
            lane, b, other, plate = r.driver.lane, r.both[closed], r.both[two_paths.PATHS[closed == "straight"]], r.things[0]
            i = (two_paths.parting(b, other) - int(8.0 / b.step)) % b.n
            (x, y), way = b.mid[i], float(b.way[i])
            c, s = math.cos(way), math.sin(way)
            img = r.shot(float(x), float(y), way, 0.0, 0.0, 0.0, 0.0).copy()
            card = sign_driver.Card(float(c * (plate.x - x) + s * (plate.y - y)), float(c * (plate.y - y) - s * (plate.x - x)))
            card.size, card.up = 4.0, plate.up + plate.high / 2
            sign_driver.paint_over(img, card.box())
            f = forks.Forks()
            self.assertIs(f.hide(img, lane, (0.0, 0.0, 0.0), 0.0), img)
            f.look(img, lane, card, (0.0, 0.0, 0.0), 0.0)
            self.assertIsNotNone(f.two)
            new = f.hide(img, lane, (0.0, 0.0, 0.0), 0.0)
            np.testing.assert_array_equal(new[:190], img[:190])

            def own(picture, mine, others):                # dashes in this picture that lie on this path only, not further away than 40 cm
                D = np.array([q[:2] for q in forks.dashes(picture)[0] if q[4] % 1 < 0.7], float).reshape(-1, 2)
                u, v = lane.on_floor(D)
                P = np.stack([x + c * (u + 3) - s * v, y + s * (u + 3) + c * v], 1)[np.hypot(u, v) < 38]
                return sum(np.hypot(*(mine.mid - q).T).min() < 1.8 and np.hypot(*(others.mid - q).T).min() > 2.6 for q in P)

            self.assertGreaterEqual(own(img, b, other), 2, closed)
            self.assertLessEqual(own(new, b, other), 0, closed)
            self.assertEqual(own(new, other, b), own(img, other, b), closed)

    def test_tc_sgn_52_three_of_five(self):
        """TC-SGN-52: one or two pictures with two paths are not enough, three of the last five are. Another sign is judged anew."""
        f, answers, card = forks.Forks(), iter([1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1]), SimpleNamespace(n=1, x=30.0, y=0.0)
        find, line = forks.find, np.array([(10.0, 0.0), (40.0, 0.0)])
        forks.find = lambda *_: (line, line + 9) if next(answers) else None
        try:
            lane, img = OnTheRoad().lane, np.full((360, 640, 3), 170, np.uint8)
            said = [f.look(img, lane, card, (0.0, 0.0, 0.0), 0.0) for _ in range(8)]
            card.n = 2
            said += [f.look(img, lane, card, (0.0, 0.0, 0.0), 0.0) for _ in range(3)]
        finally:
            forks.find = find
        self.assertEqual(said, [False] * 7 + [True] + [False, False, True])

    def test_tc_sgn_53_next_lap(self):
        """TC-SGN-53: in the next lap, and in the race after the warm-up lap, the car knows this sign at once and does not get slower. One at another place is a new one, and one on our own road too."""
        f = forks.Forks()
        f.note(100.0)
        self.assertTrue(f.knows(412.0, 310.0))
        self.assertTrue(f.again(330.0).knows(95.0, 310.0))
        self.assertFalse(f.knows(460.0, 310.0))
        self.assertAlmostEqual(f.ahead(370.0, 310.0), 40.0)
        self.assertEqual([f.ahead(330.0, 310.0), f.ahead(370.0, None)], [None, None])
        import test_signs
        for left, place, stands in ((10.0, 37.0, False), (0.0, 37.0, True), (10.0, 72.0, True)):      # the same sign; on our road; beside our road, long before the other path
            D = OnTheRoad()
            D.lane.ring, D.sizes = 310.0, dict(no_entry=6.0)
            D.forks.look = lambda *_: False
            D.forks.note(place)
            D.places.ahead = lambda *_: None
            D.lane.fine = None
            D.beside_the_road = lambda cards, *_: [(q.x, q.y - 6.5 if q.y > 5 else -6.5) for q in cards]
            img, _ = test_signs.shot("no_entry", 34, left)
            for i in range(6):
                D.obey(img, 1.0 + i / 30)
            self.assertEqual(D.rules.stops, stands, (left, place))

    def test_tc_sgn_59_one_sign_two_cards(self):
        """TC-SGN-59: in a quick turn the car may take one sign for two. That happened on 29 Dec: only one of the two was known to stand on the other path, and the car waited 8 seconds at the other one. Now both are gone, and another sign beside them stays."""
        R = rules.Rules()
        for i in range(5):
            R.see(0.04 * i, 0.0, 40.0, [("no_entry", 40.0, 1, rules.STAND), ("no_entry", 55.0, 2, rules.STAND), ("stop", 45.0, 3, rules.STAND)])
        R.not_ours(1, 40.0)
        R.see(0.2, 0.0, 40.0, [("stop", 45.0, 3, rules.STAND)])
        self.assertEqual([q.name for q in R.signs], ["stop"])
        D = OnTheRoad()
        import test_signs
        img, _ = test_signs.shot("no_entry", 34, 0.0)
        D.beside_the_road = lambda cards, *_: [(q.x, -6.5) for q in cards]
        for i in range(5):
            D.obey(img, 1.0 + i / 30)
        D.forks.note(D.cm + D.cards[0].x)                  # the first of the two is known: it closes another path
        self.assertFalse(D.cards[0].other)
        D.cards.append(sign_driver.Card(D.cards[0].x + 9, 9.0))
        D.cards[-1].name, D.cards[-1].t, D.cards[-1].size, D.cards[-1].big = "no_entry", 1.0 + 4 / 30, 4.0, 40.0
        D.remember = lambda *_: D.cards[-1]
        D.obey(img, 1.0 + 5 / 30)
        self.assertTrue(D.cards[-1].other)

    def test_tc_sgn_61_only_from_this_picture(self):
        """TC-SGN-61: which path is closed says only a sign that is read in this very picture. That happened in the simulation on 29 Dec: the car went by the place that it remembered, that was wrong after a quick turn, the open path was painted out and it took the closed one."""
        D, asked = OnTheRoad(), []
        D.forks.look = lambda *q: asked.append(q)
        old = sign_driver.Card(40.0, -15.0)
        old.name, old.size, old.t, old.big = "no_entry", 4.0, 1.0, 30.0
        D.cards = [old]
        D.other_path(np.zeros((360, 640, 3), np.uint8), 0.0, 1.1)
        self.assertEqual(asked, [])
        old.t = 1.1
        D.other_path(np.zeros((360, 640, 3), np.uint8), 0.0, 1.1)
        self.assertEqual(len(asked), 1)

    def test_tc_sgn_62_late_but_at_once(self):
        """TC-SGN-62: from 60 cm away the car does not know so well where the NO ENTRY of the other path stands: some cm more or less do not make it a new sign. And if it finds out late that it is this one, it goes on at once. In the simulation of 29 Dec it stood 2 to 5 seconds more in 6 of 24 races."""
        f = forks.Forks([100.0])
        self.assertEqual([f.knows(75.0, 310.0, 60.0), f.knows(75.0, 310.0, 5.0), f.knows(60.0, 310.0, 60.0)], [True, False, False])
        D = OnTheRoad()
        D.lane.ring, D.sizes, D.lane.fine = 310.0, dict(no_entry=6.0), None
        D.places.ahead = lambda *_: None
        D.forks.note(72.0)
        import test_signs
        img, _ = test_signs.shot("no_entry", 34, 10.0)
        D.beside_the_road = lambda cards, *_: [(q.x, 4.0) for q in cards]
        for i in range(6):
            D.obey(img, 1.0 + i / 30)
        self.assertTrue(D.rules.stops)                     # it seems to stand 35 cm before the place of the other path
        D.beside_the_road = lambda cards, *_: [(60.0, 4.0) for _ in cards]
        for i in range(6, 8):
            D.obey(img, 1.0 + i / 30)
        self.assertFalse(D.rules.stops)

    @unittest.skipUnless(os.environ.get("EX4_ON_DEMAND") == "1", "simulated drives: EX4_ON_DEMAND=1")
    def test_tc_sgn_57_takes_the_other_path(self):
        """TC-SGN-57: whole drives with the race program: with NO ENTRY on one path the car learns the lap over the other one and races on it, and never leaves the road. Without a sign it goes straight on."""
        jobs = ("straight", 4, 22.0, False), ("turn", 5, 27.0, False), ("straight", 2, 26.0, True), (None, 1, 0.0, False)
        with ProcessPoolExecutor(4) as pool:
            for job, (done, took, off) in zip(jobs, pool.map(drive, jobs)):
                free = "straight" if job[0] != "straight" else "turn"
                self.assertTrue(done, job)
                self.assertGreaterEqual(len(took), 3, job)
                self.assertEqual(set(took), {free}, job)
                self.assertLess(off, 0.0, job)


if __name__ == "__main__":
    unittest.main()
