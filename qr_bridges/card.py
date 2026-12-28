"""What a bridge card is: the text in its QR code, its size in cm, and how it is drawn.

A card is an A4 page folded once in the middle, so it stands on the floor like a tent. Its front shows a thick black frame, that is what the car sees from afar,
and in the frame a QR code, that is what the car reads from near. People can read the big number and the arrow beside it.

    bridge = understand("1 TO 2 LEFT")       Bridge(number=1, next=2, way="LEFT", last=False); None if the text is no bridge
    text(bridge)                             "1 TO 2 LEFT"
    front(bridge, 40)                        the front as a grey picture, 40 pixels a cm

A code can also say only "1": then the car searches the next card on all sides. The frame has to be there, the car looks for it.

    python card.py                           writes cards_to_print.html again (after a change of the sizes)"""
import json
import re
from collections import namedtuple
from pathlib import Path

import cv2
import numpy as np

# =====================================================================
# CONSTANTS (cm)
# =====================================================================

WIDE, HIGH = 21.0, 14.85             # the front: half an A4 page
FRAME, THICK = 13.0, 1.3             # the black frame: its outer side, and how thick it is
CODE, CELLS = 8.0, 21                # the QR code without its white edge, and so many cells a side (version 1, the smallest there is)
MIDDLE = 7.6                         # the middle of the frame is so far above the lower edge: a printer leaves the lowest cm of a page white
FOLD = 15.0                          # a folded card leans back by about so much (degrees)

WAYS = "LEFT", "RIGHT", "AHEAD"      # where the next card is, for somebody who looks at this one
WORDS = {"L": "LEFT", "R": "RIGHT", "A": "AHEAD", "S": "AHEAD", "STRAIGHT": "AHEAD", "STRAIGHT ON": "AHEAD", "FORWARD": "AHEAD"}
LAST = "LAST", "END", "STOP"
SHAPE = re.compile(r"(?:BRIDGE|CARD|B)?[ #]*(\d{1,3})(?:(?: *(?:TO|NEXT|->|>|-|:|/|,) *| +)(\d{1,3}))?(?:[ ,:;/-]*([A-Z][A-Z ]*))?")

Bridge = namedtuple("Bridge", "number next way last")      # next: number or None = any other card; way: one of WAYS or "" = nobody knows

# =====================================================================
# THE TEXT
# =====================================================================


def understand(words: str) -> Bridge | None:
    """Reads the text of a QR code. A number is enough. None: this is no bridge."""
    fit = SHAPE.fullmatch(" ".join(str(words).upper().split()))
    if not fit:
        return None
    number, after, word = int(fit[1]), fit[2] and int(fit[2]), (fit[3] or "").strip()
    word = WORDS.get(word, word)
    if word and word not in WAYS and word not in LAST or after == number:
        return None
    return Bridge(number, None if word in LAST else after, word if word in WAYS else "", word in LAST)


def text(bridge: Bridge) -> str:
    """The text that belongs into the QR code."""
    after = "" if bridge.next is None else " TO %d" % bridge.next
    word = "LAST" if bridge.last else bridge.way
    return ("%d%s %s" % (bridge.number, after, word)).strip()


# =====================================================================
# THE DRAWING
# =====================================================================


def cells(words: str) -> np.ndarray:
    """The QR code as 21 x 21 cells, True = black. A quarter of it may be spoilt and it can still be read."""
    how = cv2.QRCodeEncoder_Params()
    how.version, how.correction_level, how.mode = 1, cv2.QRCODE_ENCODER_CORRECT_LEVEL_Q, cv2.QRCODE_ENCODER_MODE_ALPHANUMERIC
    code = cv2.QRCodeEncoder_create(how).encode(words) == 0
    ink = np.argwhere(code)
    (a, b), (c, d) = ink.min(0), ink.max(0) + 1
    if (c - a, d - b) != (CELLS, CELLS):
        raise ValueError("this text is too long for a card: " + words)
    return code[a:c, b:d]


def arrow(way: str) -> np.ndarray:
    """Corners of an arrow in a square from -1 to 1, y down"""
    left = np.array([(-1, 0), (0, -0.9), (0, -0.35), (1, -0.35), (1, 0.35), (0, 0.35), (0, 0.9)], float)
    return {"LEFT": left, "RIGHT": left * (-1, 1), "AHEAD": left[:, ::-1]}[way]


def front(bridge: Bridge, scale: float) -> np.ndarray:
    """Draws the front in grey (0 = black), scale pixels a cm."""
    out = np.full((round(HIGH * scale), round(WIDE * scale)), 255, np.uint8)
    x, y = WIDE / 2, HIGH - MIDDLE

    def box(cx: float, cy: float, side: float, grey: int) -> None:
        a, b, c, d = (round(q * scale) for q in (cy - side / 2, cy + side / 2, cx - side / 2, cx + side / 2))
        out[a:b, c:d] = grey

    box(x, y, FRAME, 0)
    box(x, y, FRAME - 2 * THICK, 255)
    grid = np.arange(CELLS + 1) * CODE / CELLS - CODE / 2
    rows, columns = (np.round((q + grid) * scale).astype(int) for q in (y, x))
    for i, row in enumerate(cells(text(bridge))):
        for j in np.flatnonzero(row):
            out[rows[i]:rows[i + 1], columns[j]:columns[j + 1]] = 0
    beside = (WIDE - FRAME) / 4                                     # the middle of the white strips left and right of the frame
    write(out, str(bridge.number), beside * scale, y * scale, 2.4 * scale, 3.0 * scale)
    if bridge.way:
        cv2.fillPoly(out, [np.round(((WIDE - beside, y - 1.0) + 1.3 * arrow(bridge.way)) * scale).astype(np.int32)], 0, cv2.LINE_AA)
    if bridge.last or bridge.next is not None:
        write(out, "LAST" if bridge.last else str(bridge.next), (WIDE - beside) * scale, (y + (0 if bridge.last else 1.8)) * scale, 2.6 * scale, 1.6 * scale)
    return out


def write(out: np.ndarray, words: str, x: float, y: float, wide: float, high: float) -> None:
    """Writes words around the place (x, y), as big as the room allows (pixels)."""
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, 1
    (w, h), _ = cv2.getTextSize(words, font, 1.0, thick)
    size = min(wide / w, high / h)
    (w, h), _ = cv2.getTextSize(words, font, size, thick)
    cv2.putText(out, words, (round(x - w / 2), round(y + h / 2)), font, size, 0, max(round(3.2 * size), 1), cv2.LINE_AA)


# =====================================================================
# THE PAGE TO PRINT
# =====================================================================

MOST = 8                             # cards up to this number are on the page


def codes() -> dict[str, str]:
    """Every text that the page can print, and its cells as 111 hex digits: row after row, 1 = black"""
    some = [Bridge(a, b, way, False) for a in range(1, MOST + 1) for b in range(1, MOST + 1) if a != b for way in WAYS] + [Bridge(a, None, "", True) for a in range(1, MOST + 1)]
    return {text(q): "%0111x" % (int("".join("1" if c else "0" for c in cells(text(q)).ravel()), 2) << 3) for q in some}


def page() -> str:
    """The page as HTML. Everything is in it, it needs no internet"""
    sizes = dict(wide=WIDE, high=HIGH, frame=FRAME, thick=THICK, code=CODE, cells=CELLS, middle=MIDDLE)
    return (Path(__file__).with_name("print_page.html").read_text(encoding="utf-8")
            .replace("/*SIZES*/", json.dumps(sizes)).replace("/*ARROWS*/", json.dumps({q: arrow(q).tolist() for q in WAYS})).replace("/*CODES*/", json.dumps(codes(), indent=0)))


if __name__ == "__main__":
    out = Path(__file__).with_name("cards_to_print.html")
    out.write_text(page(), encoding="utf-8", newline="\n")
    print("written:", out.name)
