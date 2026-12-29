"""The sign P: near it the car is slow. Without the real car.
Run: python -m unittest discover -s signs/tests"""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent) if str(q) not in sys.path]
import rules  # noqa: E402
from test_rules import drive  # noqa: E402


class Parts(unittest.TestCase):
    def test_tc_sgn_68_slow_near_the_sign(self):
        """TC-SGN-68: near the sign P the car is slow, but it does not stand because of the sign alone. When it has parked, or it was no place for us, the sign has had its turn. In the next lap it counts again."""
        r, out = drive(lambda t, cm: [("parking", 150.0)], 12, fast=60, sight=60.0)
        near = [v for t, cm, v, _, _ in out if 115 < cm < 145]
        self.assertTrue(near and max(near) < rules.PARK_V + 3 and min(near) > 15, "between %.0f and %.0f cm/s before the sign" % (min(near), max(near)))
        self.assertGreater(out[-1][2], 55, "behind it, it is fast again")
        self.assertFalse(r.parking)
        r, n, seen = rules.Rules(), 0, []
        for i in range(500):
            cm = 0.6 * i
            r.see(0.04 * i, cm, 15.0, [("parking", q - cm) for q in (60.0, 260.0) if 8 < q - cm < 50], 200.0)
            if r.parking and 38 < cm % 200 < 42:
                r.parked()
                self.assertFalse(r.parking)
                n += 1
            seen.append((cm, r.parking))
        self.assertEqual(n, 2, "once in every lap")
        self.assertFalse(any(on for cm, on in seen if 45 < cm < 200))


if __name__ == "__main__":
    unittest.main()
