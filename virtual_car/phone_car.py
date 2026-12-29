"""Phone Car: a phone drives a VIRTUAL car. The window shows a QR code; whoever scans it sees through the camera of the car and drives with two thumbs. No app, no internet.
It is Manual Car with a phone instead of the keyboard: it holds the speed of the gear, learns where "straight" is, and saves every drive.

virtual_car.py starts it (driver "A phone, by QR code"). By hand:  python join.py 127.0.0.2 1 phone_car.py
It refuses the real car: there a phone may only watch and stop (phone/)."""
import functools
import json
import math
import os
import secrets
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "manual_car"), str(HERE.parent / "phone")]
import manual_car as mc  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import paint  # noqa: E402
from phone import LETTERS, Answer, open_at  # noqa: E402
from radio import own_addresses  # noqa: E402

rc = mc.rc
TITLE = rc.TITLE = "Phone Car"
GONE_S, FREE_S = 0.6, 3.0                              # so long without a word from the phone: the car stops; another phone may have it
WAIT_S, MOST, QUALITY = 0.2, 300, 70                   # so long a request waits for a new picture; bytes of a request; of the picture: about 40 kB
NEWS = 47500                                           # + number of the car: here the game tells the numbers of the referee
FILES = {"": HERE / "phone_page" / "index.html", "phone.js": HERE / "phone_page" / "phone.js", **{q: HERE.parent / "web" / q for q in ("style.css", "hands.js", "hud.js")}}      # nothing else leaves this PC
KINDS = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
WORDS = {"CLICK THIS WINDOW, THEN DRIVE": "THE PHONE SAYS NOTHING", "READY: hold the ARROW KEYS (or W A S D) to drive": "READY: hold the right half of the phone to drive",
         "Hold = drive, let go = stop.   1-6 = gear   SPACE = stop and save the drive   Q = quit": "The phone drives this car.   Q = quit"}


def addresses():
    """The addresses of this PC where a phone can find it, the likeliest first: the one of its way into the internet (nothing is sent to learn that)"""
    first = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            first = [s.getsockname()[0]]
        except OSError:
            pass
    return [q for q in dict.fromkeys(first + own_addresses()) if not q.startswith(("127.", "169.254.")) and (q == "172.16.11.1" or not q.startswith("172.16.11."))]      # in the WiFi of the real car there is no phone


class Phone:
    """What the phone says, and what it gets. The threads of its page, of the camera and of the hands meet here"""

    def __init__(self, number=1, board=None):
        self.number, self.board, self.code = number, board, "".join(secrets.choice(LETTERS) for _ in range(6))
        self.who, self.heard, self.wheel, self.way, self.gear = None, -math.inf, 0.0, 0, 2
        self.img, self.n, self.new = None, 0, threading.Condition()
        self.news, self.told = {}, -math.inf
        self.server, self.can, self.at, self.begun = None, [], 0, time.perf_counter()

    def open(self, at=""):
        """The page, at every address of this PC, or only at this one"""
        self.server = open_at(at, self)
        if self.server is None:
            sys.exit("No free port for the page of the phone.")
        self.server.RequestHandlerClass = Page
        self.can = [at] if at else addresses()
        for job in (self.server.serve_forever, self.hear, *(() if at else (self.look_around,))):
            threading.Thread(target=job, daemon=True).start()
        print("PHONE: " + (self.address() or "this PC is in no WiFi yet"), flush=True)

    def look_around(self):
        """This PC may join the WiFi after the window is open"""
        while True:
            time.sleep(3)
            if self.silent() > FREE_S:
                self.can = addresses()

    def hear(self):
        """The numbers of the referee"""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as ear:
            ear.bind(("127.0.0.1", NEWS + self.number))
            while True:
                try:
                    self.news, self.told = dict(json.loads(ear.recv(8192))), time.perf_counter()
                except (ValueError, TypeError):
                    pass

    def address(self):
        """What the QR code says; "" = this PC is in no network"""
        return "http://%s:%d/%s/" % (self.can[self.at % len(self.can)], self.server.server_address[1], self.code) if self.can else ""

    def silent(self):
        return time.perf_counter() - self.heard

    def says(self, me, wheel, way, gear):
        """What the thumbs do, 25 times a second. False = another phone drives this car"""
        with self.new:
            if me != self.who and self.silent() < FREE_S:
                return False
            self.who, self.heard, self.wheel, self.way, self.gear = me, time.perf_counter(), wheel, way, gear
        return True

    def show(self, img):
        with self.new:
            self.img, self.n = img, self.n + 1
            self.new.notify_all()

    def picture(self, has):
        """(its number, the picture as JPEG): one that the phone does not have yet. It waits a moment for it, then the picture is empty"""
        with self.new:
            fresh = self.new.wait_for(lambda: self.img is not None and self.n != has, WAIT_S)
            n, img = self.n, self.img
        return (n, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes()) if fresh else (has, b"")

    def about(self, n):
        return json.dumps(dict(n=n, number=self.number, **(self.news if time.perf_counter() - self.told < 2.0 else {})))


class Page(Answer):
    """What a phone may ask for. It keeps its connection: a new one for each of 25 pictures a second would cost too much"""
    protocol_version, disable_nagle_algorithm, wbufsize = "HTTP/1.1", True, 1 << 17

    def do_GET(self):
        what, phone = self.asked()[0], self.server.phone
        if what == "" and not self.path.partition("?")[0].endswith("/"):       # typed by hand, without the last stroke: the page would look for its files in the wrong place
            self.answer(308, more=(("Location", "/%s/" % phone.code),))
        elif what in FILES:
            self.answer(200, FILES[what].read_bytes(), KINDS[FILES[what].suffix])
        elif what == "board.json" and phone.board:
            self.answer(200, phone.board, "application/json")
        else:
            self.answer(404)

    def do_POST(self):
        """The thumbs come in, the newest picture and the numbers of the referee go out"""
        what, phone = self.asked()[0], self.server.phone
        if what != "drive":
            return self.no(404)
        try:
            size = int(self.headers.get("Content-Length", ""))
            if not 0 < size <= MOST:
                return self.no(413 if size > MOST else 400)
            q = json.loads(self.rfile.read(size))
            me, wheel, way, gear, has = str(q["me"])[:20], float(q["wheel"]), int(q["way"]), int(q["gear"]), int(q["n"])
            if not (abs(wheel) <= 1 and way in (-1, 0, 1) and 0 <= gear < len(mc.GEARS)):
                return self.no(400)
        except (ValueError, KeyError, TypeError, OverflowError):
            return self.no(400)
        if not phone.says(me, wheel, way, gear):
            return self.no(409)
        n, picture = phone.picture(has)
        self.answer(200 if picture else 204, picture, "image/jpeg", (("X-Car", phone.about(n)),))

    def no(self, status):
        """And the connection ends: what was sent with the request may still be in it"""
        self.answer(status, more=(("Connection", "close"),))


class Keys:
    """The phone instead of the keyboard: what manual_car.Hands asks for. The wheel is not only all or nothing here"""

    def __init__(self, phone):
        self.phone = phone

    def front(self):
        return self.phone.silent() < GONE_S

    def held(self, codes):
        p = self.phone
        return {mc.UP: p.way > 0, mc.DOWN: p.way < 0, mc.LEFT: max(p.wheel, 0.0), mc.RIGHT: max(-p.wheel, 0.0)}.get(codes, codes[0] == 0x31 + p.gear)


@functools.lru_cache(4)
def card(address, number, which, of, late, high, wide):
    """The window as long as no phone is there: the code to scan, and what to do"""
    out, edge = cv2.resize(paint.floor(), (wide, high)), high // 24
    if address:
        how = cv2.QRCodeEncoder_Params()
        how.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
        ink = cv2.QRCodeEncoder_create(how).encode(address) == 0
        (a, b), (c, d) = np.argwhere(ink).min(0), np.argwhere(ink).max(0) + 1
        cells = np.pad(ink[a:c, b:d], 4)                # four empty cells around it belong to the code
        k = (high - 2 * edge) // len(cells)
        code = np.where(np.kron(cells, np.ones((k, k), bool)), 0, 255).astype(np.uint8)       # black on white: it has to be scanned
        out[edge:edge + len(code), edge:edge + len(code)] = code[..., None]
        lines = [("1", "Same WiFi as this PC", 44), ("2", "Scan the code", 44), ("3", "Press DRIVE on the phone", 44), ("", "Windows asks? Allow Python.", 40), ("", address, 34)]
        lines += [("", "No page? Press N: address %d of %d" % (which, of), 38)] if of > 1 else [("", "No page? Is it the same WiFi?", 38)] if late else []
    else:
        lines = [("", "THIS PC IS IN NO WIFI", 44), ("", "Turn on the hotspot of the phone,", 40), ("", "then connect this PC to it.", 40)]
    for i, (step, text, size) in enumerate([("", "CAR %d: DRIVE BY PHONE" % number, 54), *lines]):
        x, y = high + 6, 90 + 96 * i
        if step:
            cv2.fillConvexPoly(out, paint.slant(x + 8, x + 52, y - 38, y + 10, 0.2), paint.YELLOW, cv2.LINE_AA, 4)
            paint.text(out, step, x + 26, y, 40, paint.INK, 700, "center")
            x += 70
        long = cv2.getTextSize((wide, high), text, (0, 0), paint.SANS, size, 700)[2]
        paint.text(out, text, x, y, min(size, size * (wide - x - 16) / long), paint.YELLOW if i == 0 else paint.TEXT, 700, "left", paint.ITALIC if i == 0 else paint.SANS)
    return out


def main():
    if not rc.CAR[0].startswith("127."):
        sys.exit("A phone drives only the virtual cars of this PC: start Virtual Car.bat. With the real car a phone may watch and stop: phone/README.md")
    board = Path(os.environ.get("VIRTUAL_BOARD") or HERE / "no such file")
    phone = Phone(int(os.environ.get("VIRTUAL_CAR", "|1|").split("|")[1]), board.read_bytes() if board.exists() else None)
    phone.open(os.environ.get("VIRTUAL_PHONE", ""))
    draw, show, wait = rc.draw, cv2.imshow, cv2.waitKey

    class Eye(rc.Camera):
        """What the program sees, the phone sees too"""

        def put(self, img):
            super().put(img)
            phone.show(self.img)

    def window(title, img):
        there = phone.silent() < FREE_S
        show(title, img if there else card(phone.address(), phone.number, phone.at % max(len(phone.can), 1) + 1, len(phone.can), time.perf_counter() - phone.begun > 20, *img.shape[:2]))

    def key(ms=0):
        k = wait(ms)
        if k & 0xFF in (ord("n"), ord("N"), 0xEE):     # 0xEE = the same key of a Hebrew keyboard
            phone.at += 1
        return k

    rc.Camera, cv2.imshow, cv2.waitKey = Eye, window, key
    rc.draw = lambda img, head, color, second, third="", *more: draw(img, WORDS.get(head, head), color, second, WORDS.get(third, third), *more)
    mc.TITLE, mc.Keys, mc.OUT_S = rc.TITLE, lambda test=None: Keys(phone), 0.10       # the thumb is already smooth
    mc.main()


if __name__ == "__main__":
    main()
