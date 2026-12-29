"""The windows of Manual Car and QR Bridges in the design of the simulator (TC-SKN). No window opens, and nothing is sent to a car.

Run only this file:  python -m unittest discover -s menu -p test_skin.py -v
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BEGIN = """
import sys, types
sys.argv = ["x", "no.mp4", "127.0.0.1", "23999"]
sys.path.insert(0, %r)
import cv2, numpy as np
cv2.imshow = None
grey, black = np.full((360, 640, 3), 120, np.uint8), np.zeros((360, 640, 3), np.uint8)
"""
MANUAL = """
import manual_car as mc
old = mc.rc.draw
mc.dress()
draw, driver = mc.rc.draw, types.SimpleNamespace(v=40.0, wheel=0.5, gas=0xB0, gear=3, go=0, turn=0)
assert draw != old and mc.skin
mc.skin.driver = driver
line = (("GEAR 3 of 6", mc.rc.YELLOW),)
free = draw(grey, "YOU DRIVE   3.0 s   0.1 laps", mc.rc.GREEN, line)
driver.go, driver.turn = 1, 1
held = draw(grey, "YOU DRIVE   3.0 s   0.1 laps", mc.rc.GREEN, line)
start = draw(black, "CONNECTING...", mc.rc.RED, (("Looking for the car", mc.rc.WHITE),))
assert free.shape == held.shape == start.shape == (720, 1280, 3)
for x, y, changed in ((640, 592, True), (590, 642, True), (690, 642, False), (640, 642, False)):       # the held keys look different, the others do not
    a, b = (q[y - 20:y + 20, x - 20:x + 20].astype(int) for q in (free, held))
    assert (abs(a - b).mean() > 20) == changed, (x, y)
assert start[40:200].mean() > 40 and start[40:200, :, 0].mean() > 2 * start[40:200, :, 2].mean(), "not the blue floor"
film = mc.rc.Recording.keywords["size"]
assert film == (640, 360)
"""
CARDS = """
import bridges as b
import pilot as pl
p = pl.Pilot()
p.path, p.sign = [1, 2, 3], "LEFT"
now = types.SimpleNamespace(pilot=p, error=None, trail=[(0, 0), (40, 5)])
assert b.window(grey, [], now, 3.0, 1.0, "").shape == (720, 1440, 3)
b.dress()
assert b.window(grey, [], now, 3.0, 1.0, "").shape == (720, 1280, 3)
now.error = "x"
assert b.window(grey, [], now, 3.0, None, "").shape == (720, 1280, 3)
"""


class SkinTest(unittest.TestCase):
    def check(self, folder: str, words: str) -> None:
        q = subprocess.run([sys.executable, "-X", "utf8", "-c", BEGIN % str(ROOT / folder) + words], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual((0, ""), (q.returncode, q.stderr[-1500:]))
        self.assertNotIn("does not work", q.stdout)

    def test_tc_skn_1_manual_car(self) -> None:
        """TC-SKN-1: Manual Car has the window of the simulator. Held keys are seen, waiting is blue and not black, and the film keeps its shape."""
        self.check("manual_car", MANUAL)

    def test_tc_skn_2_qr_bridges(self) -> None:
        """TC-SKN-2: QR Bridges too, also with an error. Without dress() it stays the old window."""
        self.check("qr_bridges", CARDS)


if __name__ == "__main__":
    unittest.main()
