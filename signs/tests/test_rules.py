"""What the car does at a sign: rules.py alone, with a very simple car (a number for its speed, a number for its way). Run: python -m unittest discover -s signs/tests"""
import random
import sys
import unittest
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rules  # noqa: E402

FAST, PICTURE_S, LATE = 70.0, 1 / 30, 4                    # it wants to drive so fast (cm/s); a picture every so many s; a command works so many pictures later


def drive(show, seconds, wrong=None, fast=FAST, blind=0.0, seed=1, sight=45.0, ring=None):
    """A drive on a straight road. show(t, cm) = [(name, where it stands (cm))]; the camera sees a sign from 45 (sight) to 12 cm before it, and misses the share blind of them. wrong(i) = another name for the i-th look.
    ring = one lap is so long (cm).
    Returns the rules and for every picture (t, cm, speed, most, word)"""
    r, rng, cm, v, out, late, n = rules.Rules(), random.Random(seed), 0.0, fast, [], deque([None] * LATE), 0
    for i in range(int(seconds / PICTURE_S)):
        t, looks = i * PICTURE_S, []
        for name, at in show(t, cm):
            if 12 < at - cm < sight and rng.random() >= blind:
                n += 1
                looks.append(((wrong(n) if wrong else None) or name, at - cm + rng.uniform(-1, 1)))
        r.see(t, cm, v, looks, ring)
        late.append(r.most)
        want = late.popleft()
        want = fast if want is None else min(want, fast)
        v = max(v - 250 * PICTURE_S, want) if v > want else min(v + 100 * PICTURE_S, want)
        cm += v * PICTURE_S
        out.append((t, cm, v, r.most, r.word))
    return r, out


def stands(out):
    """Every time it stood: (from when, how long, where)"""
    found, begin = [], None
    for t, cm, v, _, _ in out + [(out[-1][0] + PICTURE_S, 0.0, 99.0, None, "")]:
        if v < 1 and begin is None:
            begin = t, cm
        if v >= 1 and begin is not None:
            found.append((begin[0], t - begin[0], begin[1]))
            begin = None
    return found


class Rules(unittest.TestCase):
    def test_tc_sgn_1_stop(self):
        """TC-SGN-1: at a STOP sign the car stands about 2 seconds, before the sign, once, and then drives on."""
        for fast in (30, 50, 70):
            _, out = drive(lambda t, cm: [("stop", 100.0)], 12, fast=fast)
            q = stands(out)
            self.assertEqual(len(q), 1, "it stood %d times with %d cm/s" % (len(q), fast))
            self.assertTrue(1.8 < q[0][1] < 2.6, "it stood %.1f s" % q[0][1])
            self.assertTrue(75 < q[0][2] < 95, "it stood at %.0f cm, the sign is at 100" % q[0][2])
            self.assertGreater(out[-1][1], 200)

    def test_tc_sgn_46_remembers_where(self):
        """TC-SGN-46: a STOP sign behind a bend comes into view only 27 cm before the car: without a memory it stands with its nose at the sign in every lap. From the second lap on it knows the place, comes slowly and stands well before the sign.
        Elsewhere it drives as fast as before. A sign that was taken away is forgotten after a lap, and nobody slows down where a speed limit stood."""
        def show(t, cm):
            return [("stop", 100.0 + 400 * k) for k in range(3)] + [("end", 300.0)]
        for ring in (None, 400.0):
            _, out = drive(show, 45, fast=65, sight=27.0, ring=ring)
            before = [100 + 400 * k - q[2] for k, q in enumerate(stands(out))]     # the rear axle; the nose is 5.4 cm ahead of it
            self.assertEqual(len(before), 3)
            if not ring:                                   # it never learns: the nose is at the sign every time
                self.assertLess(max(before), 7, before)
            else:
                self.assertGreater(min(before[1:]), 12, before)
            if ring:
                self.assertEqual([[m for _, cm, _, m, _ in out if a < cm < a + 30] == [None] * len([1 for _, cm, *_ in out if a < cm < a + 30]) for a in (250, 660, 1050, 1420)], [True] * 4)
                self.assertTrue(all(m == rules.READY for _, cm, _, m, _ in out if 1252 < cm < 1295))      # the sign of lap 4 is gone, the car does not know that yet
                self.assertTrue(all(m is None for _, cm, _, m, _ in out if 1640 < cm < 1700))
                self.assertGreater(out[-1][1], 1700)

    def test_tc_sgn_2_stop_again(self):
        """TC-SGN-2: a STOP sign that the car passed does not keep the next one from counting: so the same one counts again in the next lap, and one that stands only 40 cm further on counts by itself."""
        _, out = drive(lambda t, cm: [("stop", 100.0), ("stop", 400.0), ("stop", 440.0)], 20)
        self.assertEqual([round(q[2], -2) for q in stands(out)], [100.0, 400.0, 400.0])

    def test_tc_sgn_3_no_entry(self):
        """TC-SGN-3: at NO ENTRY the car stands as long as the sign is there, drives on when it is gone, and stands again if it comes back while the car is still before it."""
        _, out = drive(lambda t, cm: [("no_entry", 100.0)] * (t < 15), 25)
        q = stands(out)
        self.assertEqual(len(q), 1)
        self.assertTrue(15 < q[0][0] + q[0][1] < 15 + rules.GONE_S + 0.5, "it drove on at %.1f s" % (q[0][0] + q[0][1]))
        r = rules.Rules()
        for i in range(400):                               # taken away for 4 s, then back again: the car has not moved in this test
            r.see(i * PICTURE_S, 82.0, 0.0, [("no_entry", 18.0)] * (not 100 < i < 220))
            if i in (60, 215, 300):
                self.assertEqual(r.most, {60: 0.0, 215: None, 300: 0.0}[i], "picture %d" % i)

    def test_tc_sgn_4_limits(self):
        """TC-SGN-4: a speed limit is so many percent of the top speed of the car (90 cm/s): after SPEED 30 never faster than 27 cm/s until SPEED 50, then not faster than 45 until END; and it has slowed down when it is at the sign. After END and after SPEED 100 it is as fast as before."""
        for last in ("end", "limit_100"):
            _, out = drive(lambda t, cm: [("limit_30", 150.0), ("limit_50", 300.0), (last, 450.0)], 30, fast=85)
            part = lambda a, b: max(v for _, cm, v, _, _ in out if a < cm < b)
            self.assertLess(part(152, 290), 28)
            self.assertLess(part(302, 440), 46)
            self.assertGreater(part(302, 440), 42)
            self.assertGreater(part(470, 700), 84)
            self.assertIn("LIMIT 30 %", {q[4] for q in out})

    def test_tc_sgn_63_every_number(self):
        """TC-SGN-63: every number that can be read has a rule, and the other way round. More percent = faster, 100 % = no limit. The car does not try to drive slower than it can: 20 % is 20 cm/s and not 18."""
        import cards
        self.assertEqual([q for q in rules.LIMITS if q != "end"], list(cards.LIMITS))
        self.assertEqual([rules.LIMITS["limit_%d" % q] for q in (20, 30, 50, 80, 100)], [20.0, 27.0, 45.0, 72.0, None])
        self.assertEqual(rules.SAYS["limit_70"], "LIMIT 70 %")

    def test_tc_sgn_5_light(self):
        """TC-SGN-5: the car stands at the red light and at the yellow one, goes at the green one, and does not even slow down if it is green when it comes."""
        for name in ("light_red", "light_yellow"):
            _, out = drive(lambda t, cm: [(name if t < 10 else "light_green", 100.0)], 20)
            q = stands(out)
            self.assertEqual(len(q), 1, name)
            self.assertTrue(10 < q[0][0] + q[0][1] < 10.5, "%s: it drove on at %.1f s, green came at 10" % (name, q[0][0] + q[0][1]))
            self.assertLess(q[0][2], 95)
        _, out = drive(lambda t, cm: [("light_green", 100.0)], 5)
        self.assertGreater(min(q[2] for q in out), FAST - 1)

    def test_tc_sgn_6_wrong_looks(self):
        """TC-SGN-6: one or two wrong looks change nothing: a green light once taken for a red one does not stop the car, and a STOP sign once taken for NO ENTRY stays a STOP sign."""
        _, out = drive(lambda t, cm: [("light_green", 100.0)], 5, wrong=lambda i: "light_red" if i in (4, 8) else None)
        self.assertGreater(min(q[2] for q in out), FAST - 1)
        _, out = drive(lambda t, cm: [("stop", 100.0)], 12, wrong=lambda i: "no_entry" if i % 5 == 4 else None)
        q = stands(out)
        self.assertEqual(len(q), 1)
        self.assertTrue(1.8 < q[0][1] < 2.6)

    def test_tc_sgn_7_too_late(self):
        """TC-SGN-7: a sign that is seen too late to stop before it does not make the car stand behind it."""
        r = rules.Rules()
        for i in range(5):
            r.see(i * PICTURE_S, i * 2.6, 78.0, [("light_yellow", 25.0 - i * 2.6)])
        self.assertIsNone(r.most)

    def test_tc_sgn_8_half_of_the_pictures(self):
        """TC-SGN-8: it also stops when half of the pictures show no readable sign, and a sign that stays unread for a second at a red light does not send the car off."""
        for seed in range(10):
            _, out = drive(lambda t, cm: [("stop", 100.0)], 12, blind=0.5, seed=seed)
            self.assertEqual(len(stands(out)), 1, "seed %d" % seed)
        _, out = drive(lambda t, cm: [("light_red", 100.0)] * (not 6 < t < 7) if t < 12 else [("light_green", 100.0)], 16)
        q = stands(out)
        self.assertEqual(len(q), 1)
        self.assertTrue(12 < q[0][0] + q[0][1] < 12.5)

    def test_tc_sgn_9_never_for_ever(self):
        """TC-SGN-9: a measured speed that never says zero does not keep the car at a STOP sign for ever: after 5 seconds it drives on."""
        r, t = rules.Rules(), 0.0
        while t < 10:
            r.see(t, 83.0, 4.0, [("stop", 17.0)])          # it stands, and the speed is read as 4 cm/s
            t += PICTURE_S
            if r.most is None and t > 1:
                break
        self.assertTrue(4.5 < t < 5.6, "it waited %.1f s" % t)

    def test_tc_sgn_10_the_place_jumps(self):
        """TC-SGN-10: when the first lap closes, the road is worked out anew, and a sign can suddenly seem 14 cm further away while the car brakes for it: at a STOP sign it stands 2 seconds all the same, not longer."""
        r, cm, v, t, stood = rules.Rules(), 60.0, 40.0, 0.0, 0.0
        while cm < 130 and t < 20:
            r.see(t, cm, v, [("stop", (100.0 if r.most is None or r.most > 0 else 114.0) - cm)])
            v = max(v - 250 * PICTURE_S, 40.0 if r.most is None else min(r.most, 40.0))
            t, cm, stood = t + PICTURE_S, cm + v * PICTURE_S, stood + PICTURE_S * (v < 1)
        self.assertTrue(1.8 < stood < 2.6, "it stood %.1f s" % stood)

    def test_tc_sgn_37_two_signs_side_by_side(self):
        """TC-SGN-37: a STOP sign and a speed limit at the same place, or a few cm apart, are two signs: the car stands about 2 seconds, once, and keeps the limit afterwards. Before, both looks of a picture went to one sign, and the car drove past the STOP sign."""
        for limit, name in ((27.0, "limit_30"), (54.0, "limit_60")):
            for apart in (0, 6, -6, 13, -13):
                r, out = drive(lambda t, cm: [("stop", 100.0), (name, 100.0 + apart)], 14)
                q = stands(out)
                self.assertEqual(len(q), 1, "%s %d cm further on: it stood %d times" % (name, apart, len(q)))
                self.assertTrue(1.8 < q[0][1] < 2.6, "it stood %.1f s" % q[0][1])
                self.assertEqual(r.most, limit)


if __name__ == "__main__":    unittest.main()
