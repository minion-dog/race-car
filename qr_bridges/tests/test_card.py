"""The cards (TC-QRB-1 to TC-QRB-3): the text in the code, the code itself, and the page to print.

Run all tests of the bridges:  python -m unittest discover -s qr_bridges/tests -v
"""
import json
import re
import unittest
from pathlib import Path

import cv2
import numpy as np

import world  # noqa: F401     comes first: from here on the files of the program are found
import card

PAGE = Path(card.__file__).with_name("cards_to_print.html")


class CardTest(unittest.TestCase):
    """What a card says"""

    def test_tc_qrb_1_text(self) -> None:
        """TC-QRB-1: every card is understood exactly as it was written, people may also write it a bit differently, and a text that is no bridge is refused."""
        for bridge in all_cards():
            self.assertEqual(bridge, card.understand(card.text(bridge)))
        for words, bridge in (("1", (1, None, "", False)), ("bridge 1 to 2 left", (1, 2, "LEFT", False)), ("1>2R", (1, 2, "RIGHT", False)), ("3 straight on", (3, None, "AHEAD", False)), ("B7 end", (7, None, "", True))):
            self.assertEqual(card.Bridge(*bridge), card.understand(words), words)
        for words in ("", " ", "HELLO", "LEFT", "2 TO 2 LEFT", "1 TO 2 UP", "1234", "-1", "1 TO 2 LEFT 3", "HTTP://1", "1\n2\n3", "1.5"):
            self.assertIsNone(card.understand(words), repr(words))

    def test_tc_qrb_2_codes_on_the_page(self) -> None:
        """TC-QRB-2: OpenCV, which did not make the page, reads all 176 codes that the page can print, and each one says what the page thinks it says."""
        codes = json.loads(re.search(r"const CODES = (\{.*?\});", PAGE.read_text(encoding="utf-8"), re.S)[1])
        self.assertEqual({card.text(q) for q in all_cards()}, set(codes))
        for words, digits in codes.items():
            bits = np.array([int(q) for q in bin(int(digits, 16) >> 3)[2:].zfill(card.CELLS ** 2)]).reshape(card.CELLS, card.CELLS)
            big = cv2.copyMakeBorder(cv2.resize(np.where(bits, 0, 255).astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            self.assertEqual(words, cv2.QRCodeDetectorAruco().detectAndDecode(big)[0])

    def test_tc_qrb_3_size(self) -> None:
        """TC-QRB-3: the page that is printed has the sizes that the car expects, it is A4 folded once, and the frame keeps away from the edges where printers do not print."""
        text = PAGE.read_text(encoding="utf-8")
        sizes = json.loads(re.search(r"const S = (\{.*?\});", text)[1])
        self.assertEqual(dict(wide=card.WIDE, high=card.HIGH, frame=card.FRAME, thick=card.THICK, code=card.CODE, cells=card.CELLS, middle=card.MIDDLE), sizes)
        self.assertEqual((21.0, 29.7), (card.WIDE, 2 * card.HIGH))
        self.assertIn("width: 210mm; height: 297mm", text)
        self.assertGreaterEqual(card.MIDDLE - card.FRAME / 2, 1.0)
        self.assertGreaterEqual(card.HIGH - card.MIDDLE - card.FRAME / 2, 0.7)
        self.assertGreaterEqual(card.FRAME / 2 - card.THICK - card.CODE / 2, 3 * card.CODE / card.CELLS, "a code needs a white edge")
        self.assertNotIn("http", text.replace("http://www.w3.org", ""), "the page has to work without internet")


def all_cards() -> list[card.Bridge]:
    """Every card that the page can print"""
    n = range(1, card.MOST + 1)
    return [card.Bridge(a, b, way, False) for a in n for b in n if a != b for way in card.WAYS] + [card.Bridge(a, None, "", True) for a in n]


if __name__ == "__main__":
    unittest.main()
