"""The page with the signs for the phone (page.py, signs.html). Run: python -m unittest discover -s signs/tests"""
import re
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

SIGNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGNS))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import cards  # noqa: E402
import page  # noqa: E402

TEXT = (SIGNS / "signs.html").read_text(encoding="utf-8")


class Tags(HTMLParser):
    """Every tag that is opened has to be closed"""

    def __init__(self):
        super().__init__()
        self.open, self.wrong, self.n = [], [], {}

    def handle_starttag(self, tag, attrs):
        self.n[tag] = self.n.get(tag, 0) + 1
        if tag not in ("meta", "br"):
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.n[tag] = self.n.get(tag, 0) + 1

    def handle_endtag(self, tag):
        if not self.open or self.open.pop() != tag:
            self.wrong.append(tag)


class Page(unittest.TestCase):
    def test_tc_sgn_31_same_as_the_drawings(self):
        """TC-SGN-31: signs.html is what page.py makes today: nobody has changed a drawing and forgotten the page, or the other way round."""
        self.assertEqual(TEXT, page.page())

    def test_tc_sgn_32_words(self):
        """TC-SGN-32: every sign has its name and what the car does as text: nobody has to tell the signs by their colours."""
        for name in cards.NAMES:
            self.assertIn("<b>%s</b>%s" % (cards.WORDS[name], cards.MEANS[name]), TEXT)

    def test_tc_sgn_33_no_internet(self):
        """TC-SGN-33: the page needs no other file and no internet, and it is small enough to send."""
        self.assertEqual([q for q in re.findall(r"https?://[^\"' )]+|<link|src=|@import|url\(", TEXT) if q != "http://www.w3.org/2000/svg"], [])
        self.assertLess(len(TEXT.encode()), 40000)

    def test_tc_sgn_34_well_made(self):
        """TC-SGN-34: every tag is closed, there is one page for every sign and one for the traffic light that changes by itself."""
        q = Tags()
        q.feed(TEXT)
        self.assertEqual((q.open, q.wrong), ([], []))
        self.assertEqual(q.n["section"], len(cards.NAMES) + 1)
        self.assertEqual(q.n["svg"], len(cards.NAMES) + 1)

    def test_tc_sgn_35_the_light_changes(self):
        """TC-SGN-35: in the light that changes by itself at every moment exactly one lamp shines, first the top one, then the bottom one, then the middle one."""
        style = dict(re.findall(r"@keyframes (\w+) \{ (.*?) \}\n", TEXT))
        lamps = {}
        for name, steps in style.items():
            for at, color in re.findall(r"([\d.]+)% \{ fill: (#\w+)", steps):
                lamps.setdefault(name, []).append((float(at), color != cards.DARK))
        order = []
        for i in range(200):
            on = [name for name, q in lamps.items() if [s for at, s in q if at <= i / 2][-1]]
            self.assertEqual(len(on), 1, "at %.1f %%" % (i / 2))
            order += on * (not order or order[-1] != on[0])
        self.assertEqual(order, ["top", "low", "middle"])
        self.assertEqual([TEXT.index('class="%s"' % q) for q in ("top", "middle", "low")], sorted(TEXT.index('class="%s"' % q) for q in ("top", "middle", "low")))

    def test_tc_sgn_75_picture_for_the_readme(self):
        """TC-SGN-75: signs.png in the README shows every sign as it is drawn today, and no name is wider than its field. It showed the signs of the day before, 30 and 60 as the only speed limits, and nobody noticed."""
        there, now = cv2.imdecode(np.frombuffer((SIGNS / "signs.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR), page.picture()
        self.assertEqual(there.shape, now.shape)
        self.assertLess(np.abs(there.astype(int) - now).max(), 3)
        for name in cards.NAMES:
            self.assertLess(cv2.getTextSize(cards.WORDS[name], cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)[0][0], page.WIDE, name)


if __name__ == "__main__":
    unittest.main()
