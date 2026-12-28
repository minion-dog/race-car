"""The radio of a virtual car. Who connects finds what the real car has: it hears commands by UDP on port 23458 (16 bytes), and its camera is rtsp://<address>/live/ch00_1 on port 554.

    radio = Radio("127.0.0.2", which, heard)        a car at this address
    radio.send(0, jpeg, 12.34)                      a picture for everybody who watches car 0
    radio.close()

The pictures travel as JPEG over RTP (RFC 2435), by UDP or inside the RTSP connection, whichever the program asks for: OpenCV, ffmpeg and VLC know both.
Only an address of this PC can be opened, and nothing here ever talks to a real car."""
import random
import socket
import struct
import threading

COMMANDS, CAMERA = 23458, 554                          # the ports of the real car


def own_addresses():
    """The addresses of this PC that other PCs may use. 172.16.11.1 is the one of the real car: programs look there by themselves, if this PC has it ("Let Other PCs In.bat")"""
    try:
        more = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        more = []
    out = []
    for q in ("172.16.11.1", "192.168.137.1", *more):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind((q, 0))
            if q not in out and not q.startswith("127."):
                out.append(q)
        except OSError:
            pass
        s.close()
    return out
START = bytes.fromhex("ca47d5")                        # how every command begins
MOST = 1400                                            # so many bytes of a picture fit into one packet
CLOCK = 90000                                          # the time stamps of a video count so many steps a second
TABLES = 255                                           # "the quantisation tables come with every picture"
QUIET_S = 0.5                                          # so often a waiting thread looks whether it shall end


def is_command(p):
    """Is this a command for the car? 16 bytes with the right beginning, and byte 14 is the xor of steering, throttle and trim"""
    return len(p) == 16 and p[:3] == START and p[14] == p[9] ^ p[10] ^ p[11]


def apart(jpeg):
    """A JPEG without its headers, as RTP sends it: (kind, width, height, quantisation tables, data). kind: 0 = colours halved sideways, 1 = halved both ways"""
    at, tables, kind, wide, high = 2, b"", 1, 0, 0
    while at + 4 <= len(jpeg):
        mark, n = jpeg[at + 1], (jpeg[at + 2] << 8) + jpeg[at + 3]
        part = jpeg[at + 4:at + 2 + n]
        if mark == 0xDB:                                # one part may hold several tables of 64 numbers
            while len(part) >= 65:
                tables, part = tables + part[1:65], part[65:]
        elif mark == 0xC0:
            high, wide = struct.unpack(">HH", part[1:5])
            if part[5] != 3 or part[7] not in (0x21, 0x22):
                raise ValueError("a picture for RTP needs three colours, and the second and third halved")
            kind = 1 if part[7] == 0x22 else 0
        elif mark == 0xDA:
            data = jpeg[at + 2 + n:]
            return kind, wide, high, tables, data[:-2] if data[-2:] == b"\xff\xd9" else data
        at += 2 + n
    raise ValueError("not a whole JPEG")


def pieces(jpeg):
    """What the packets of one picture carry, each without its RTP header. The last one ends the picture"""
    kind, wide, high, tables, data = apart(jpeg)
    out, at = [], 0
    while at < len(data):
        head = struct.pack(">BBHBBBB", 0, at >> 16, at & 0xFFFF, kind, TABLES, wide // 8, high // 8)
        if at == 0:
            head += struct.pack(">BBH", 0, 0, len(tables)) + tables
        n = MOST - len(head)
        out.append(head + data[at:at + n])
        at += n
    return out


class Viewer:
    """One program that watches the camera of a car"""

    def __init__(self, car, write):
        """write(packet) brings one packet to it"""
        self.car, self.write, self.n, self.me, self.shown = car, write, random.getrandbits(16), random.getrandbits(32), 0

    def show(self, parts, stamp):
        for i, part in enumerate(parts):
            self.n = (self.n + 1) & 0xFFFF
            self.write(struct.pack(">BBHII", 0x80, 26 | (0x80 if i == len(parts) - 1 else 0), self.n, stamp, self.me) + part)
        self.shown += 1


class Radio:
    """Everything a car sends and hears at one address"""

    def __init__(self, address, which, heard, ports=(COMMANDS, CAMERA)):
        """which(guest) = the number of the car that belongs to the guest with this address, None = there is none for it. heard(car, steer, gas, guest) is called for every command"""
        self.address, self.which, self.heard, self.viewers, self.links, self.on = address, which, heard, [], set(), True
        self.ears, self.door, self.mouth = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), socket.socket(socket.AF_INET, socket.SOCK_STREAM), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for s in (self.ears, self.door):            # Windows would let a second program take the same port
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.ears.bind((address, ports[0]))
            self.door.bind((address, ports[1]))
            self.mouth.bind((address, 0))
        except OSError:
            self.close()
            raise
        self.door.listen(8)
        self.ears.settimeout(QUIET_S)
        self.door.settimeout(QUIET_S)
        self.ports = self.ears.getsockname()[1], self.door.getsockname()[1]
        for job in (self.listen, self.open):
            threading.Thread(target=job, daemon=True).start()

    # ---- the commands
    def listen(self):
        while self.on:
            try:
                p, guest = self.ears.recvfrom(64)
            except (socket.timeout, ConnectionResetError):
                continue
            except OSError:
                return
            car = self.which(guest[0]) if is_command(p) else None
            if car is not None:
                self.heard(car, p[9], p[10], guest[0])

    # ---- the camera
    def send(self, car, jpeg, t):
        """This picture of second t goes to everybody who watches this car"""
        here = [q for q in list(self.viewers) if q.car == car]
        if here:
            parts, stamp = pieces(jpeg), int(t * CLOCK) & 0xFFFFFFFF
            for q in here:
                try:
                    q.show(parts, stamp)
                except OSError:                         # it is gone
                    self.forget(q)

    def watched(self, car):
        return any(q.car == car for q in list(self.viewers))

    def forget(self, viewer):
        if viewer in self.viewers:
            self.viewers.remove(viewer)

    def open(self):
        while self.on:
            try:
                link, guest = self.door.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self.links.add(link)
            threading.Thread(target=self.talk, args=(link, guest[0]), daemon=True).start()

    def talk(self, link, guest):
        """One RTSP connection, until it ends"""
        got, lock, mine, plan = b"", threading.Lock(), None, None
        name = "%08X" % random.getrandbits(32)

        def write(data):
            with lock:                                  # answers and pictures may share this connection
                link.sendall(data)

        try:
            link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while self.on:
                new = link.recv(4096)
                if not new:
                    break
                got += new
                while got:
                    if got[0] == 0x24:                  # "$": a report about the video, sent inside this connection
                        n = 4 + struct.unpack(">H", got[2:4])[0] if len(got) >= 4 else 1 << 30
                        if len(got) < n:
                            break
                        got = got[n:]
                        continue
                    end = got.find(b"\r\n\r\n")
                    if end < 0:
                        break
                    first, *lines = got[:end].decode("latin1").split("\r\n")
                    head = {q.split(":", 1)[0].strip().lower(): q.split(":", 1)[1].strip() for q in lines if ":" in q}
                    got = got[end + 4 + int(head.get("content-length", 0) or 0):]
                    order, url = (first.split() + ["", ""])[:2]
                    more, body, car = [], b"", self.which(guest)
                    code = "200 OK"
                    if car is None:
                        code = "453 Not Enough Bandwidth"                     # every car has its driver already
                    elif order == "OPTIONS":
                        more = ["Public: OPTIONS, DESCRIBE, SETUP, PLAY, PAUSE, TEARDOWN, GET_PARAMETER"]
                    elif order == "DESCRIBE":
                        body = ("v=0\r\no=- 1 1 IN IP4 %s\r\ns=virtual car, SIMULATION\r\nc=IN IP4 0.0.0.0\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 26\r\n"
                                "a=rtpmap:26 JPEG/90000\r\na=framerate:25\r\na=control:track1\r\n" % self.address).encode()
                        more = ["Content-Type: application/sdp", "Content-Base: %s/" % url.rstrip("/")]
                    elif order == "SETUP":
                        way = next((q.strip() for q in head.get("transport", "").split(",") if q.strip()), "")
                        told = dict(q.split("=", 1) for q in way.split(";") if "=" in q)
                        if "TCP" in way.upper():
                            channel = int(told.get("interleaved", "0-1").split("-")[0])
                            plan = lambda p, c=channel: write(struct.pack(">BBH", 0x24, c, len(p)) + p)
                            more = ["Transport: RTP/AVP/TCP;unicast;interleaved=%d-%d" % (channel, channel + 1)]
                        elif "client_port" in told:
                            port, here = int(told["client_port"].split("-")[0]), self.mouth.getsockname()[1]
                            plan = lambda p, to=(guest, port): self.mouth.sendto(p, to)
                            more = ["Transport: RTP/AVP/UDP;unicast;client_port=%d-%d;server_port=%d-%d" % (port, port + 1, here, here + 1)]
                        else:
                            code = "461 Unsupported Transport"
                    elif order == "PLAY" and plan:
                        self.forget(mine)
                        mine = Viewer(car, plan)
                        more = ["Range: npt=0.000-"]
                    elif order in ("PAUSE", "TEARDOWN"):
                        self.forget(mine)
                    elif order not in ("GET_PARAMETER", "SET_PARAMETER"):
                        code = "455 Method Not Valid in This State" if order == "PLAY" else "501 Not Implemented"
                    write(("RTSP/1.0 %s\r\n%s\r\n\r\n" % (code, "\r\n".join(["CSeq: %s" % head.get("cseq", "0"), "Session: %s;timeout=60" % name, *more, "Content-Length: %d" % len(body)]))).encode() + body)
                    if order == "PLAY" and code == "200 OK":
                        self.viewers.append(mine)       # only now: the first packet must come after the answer
                    if order == "TEARDOWN":
                        return
        except (OSError, ValueError, IndexError):       # the program is gone, or it does not speak RTSP
            pass
        finally:
            self.forget(mine)
            self.links.discard(link)
            link.close()

    def close(self):
        self.on = False
        for s in (self.ears, self.door, self.mouth, *list(self.links)):
            s.close()
