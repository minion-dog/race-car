"""What the camera of a virtual car sees: the board and the room of the simulator (sim/), and into it whatever the game puts there: the other cars, traffic signs, QR cards, people, and the dark.

    eye = Eye(plan, 0)                                    the camera of car 0
    jpeg = eye.see(t, pose, others)                       a picture, ready to be sent

Every car has a process of its own for this (watch), because drawing a picture takes about 10 ms."""
import math
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sim"), str(HERE.parent / "signs"), str(HERE.parent / "dark" / "tests")]
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import game  # noqa: E402
import sim  # noqa: E402
import toy  # noqa: E402

LOOKS = "yellow", "red", "blue", "white"               # car 1, 2, 3, 4: also their numbers say which is which
FAR = 260                                              # another car further away than this is smaller than a pixel or two (cm)
QUALITY = [cv2.IMWRITE_JPEG_QUALITY, 45]               # the picture is squeezed only once, the simulator's own pictures (30) twice
ROOM, LAMPS = 4.0, 60.0                                # at night: so bright is the board without the car's own blue lamps, and with them right before the car (of 255)
UPPER = 231                                            # so many rows of a picture reach up into the room behind the board (stage.py lays another room there)
VEIL = 10.0                                            # nothing in the picture is blacker than this


class Eye:
    def __init__(self, plan, number):
        """plan: see game.Plan"""
        import cards                                    # signs/ and dark/ are needed only here
        self.plan, self.number = plan, number
        self.world = sim.Race(plan.board(), None, plan.seed_of(number), **plan.more())
        self.camera = self.world.camera
        paper = float(np.median(self.camera.board[::9, ::9])) * float(self.camera.light.mean())
        self.painters = [toy.Painter(q, light=paper, veil=VEIL) for q in LOOKS]
        further, beside, turned = self.camera.mount
        self.upright = cards.Eye((*self.camera.lens, turned), toy.AHEAD + further, beside)
        self.things, self.bright, self.cards = plan.things(), paper / 215.0, []
        if plan.empty:
            import world                                # of qr_bridges/tests: its cards lean back a little, as folded paper does
            world.FINE = 2                              # quicker: a picture every 40 ms
            self.smear, self.at, self.flat = world.smear, (toy.AHEAD + further, beside), world.Eye((*self.camera.lens, turned))
            self.cards = [p for q, x, y, facing in plan.cards()[0] for p in world.stand(q, x, y, facing)]
            for p in self.cards:
                p.levels = [cv2.convertScaleAbs(q, alpha=self.bright) for q in p.levels]
        self.over = None                                # where another car or a sign stands in the last picture: the window lays its own room behind them (stage.py)
        self.dark = None
        if plan.night:
            from dark_room import DarkRoom
            self.dark = DarkRoom(ROOM, own=LAMPS, of=paper, seed=plan.seed_of(number))

    def see(self, t, pose, others=()):
        """t: second of the game (a traffic light changes). pose: as sim.Race.pose(). others: (number, x, y of its middle, heading, speed) of every car it can see. Returns the JPEG"""
        img = self.board(pose, 1e5 if self.plan.empty else 0.0)
        self.over = np.zeros(img.shape[:2], np.uint8) if others or self.things else None
        if self.cards:
            self.put_cards(img, pose)
        for q in sorted(others, key=lambda q: -math.hypot(q[1] - pose[0], q[2] - pose[1])):
            self.add(img, pose, q)
        now = [q for q in (thing(t) for thing in self.things) if q is not None]
        paper, now = [q for q in now if q.name in game.WIDE], [q for q in now if q.name not in game.WIDE]
        if paper:                                       # the cone and the person: as bright as the board, and dark at night
            before = img.copy()
            img, _ = self.upright.put(img, pose[:3], paper, light=self.bright)
            self.over[cv2.absdiff(img, before).max(2) > 4] = 255
        if self.dark:
            img = self.dark.picture(img)
        else:
            img = cv2.add(img, np.repeat(self.camera.noise[int(self.camera.rng.integers(8))][..., None], 3, 2), dtype=cv2.CV_8U)
        if now:                                         # signs throw back the lamps of the car and the traffic light shines: at night too
            before = img.copy()                         # it may draw into the picture itself
            img, _ = self.upright.put(img, pose[:3], now)
            self.over[cv2.absdiff(img, before).max(2) > 4] = 255
        return cv2.imencode(".jpg", img, QUALITY)[1].tobytes()

    def board(self, pose, away=0.0):
        """The board and the room, as sim.Camera.picture draws them, but before the noise and the JPEG. away: so far beside the board the car is drawn: there is nothing but floor"""
        c, (x, y, way, speed, bend, nod) = self.camera, pose
        walls = self.world.walls.see(x, y, way)
        cm, x = speed * c.shutter, x + away
        turns = min(int(abs(cm * bend) * c.lens[0] / sim.SMEAR_TURN) + 1, sim.SMEAR_MOST)
        far, near = c.floor(self.nods(nod))
        nearer = c.hilly(x, y, way)
        ground = np.concatenate([c.mean(far, nearer[:sim.FAR_ROWS], x, y, way, cm, bend),
                                 c.mean(near * max(1 + sum(abs(cm) > q for q in sim.SMEAR), turns), nearer[sim.FAR_ROWS:], x, y, way, cm, bend)])
        ground = cv2.GaussianBlur(ground, *c.blur)
        if c.pale is not None:
            ground = cv2.add(cv2.multiply(ground, c.pale[0], dtype=cv2.CV_32F), c.pale[1], dtype=cv2.CV_8U)
        ground = cv2.multiply(ground, c.light, dtype=cv2.CV_8U)
        return cv2.cvtColor(np.concatenate([c.room(way + walls, nod), ground]), cv2.COLOR_GRAY2BGR)

    def put_cards(self, img, pose):
        """The QR cards into the picture, as soft and smeared as everything else"""
        x, y, way, speed, bend, _ = pose
        c, s, (ahead, beside) = math.cos(way), math.sin(way), self.at
        lens = x + ahead * c - beside * s, y + ahead * s + beside * c
        before = img[..., 0]                            # until now the picture is grey
        after = before.copy()
        for p in sorted(self.cards, key=lambda p: -math.hypot(p.x - lens[0], p.y - lens[1])):
            if (p.x - lens[0]) * c + (p.y - lens[1]) * s > 1.0:
                self.flat.draw(after, p, lens, c, s)
        x0, y0, wide, high = cv2.boundingRect((after != before).astype(np.uint8))
        if wide:
            part = slice(max(y0 - 9, 0), y0 + high + 9), slice(max(x0 - 9, 0), x0 + wide + 9)
            new = cv2.dilate((after[part] != before[part]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            soft = cv2.GaussianBlur(self.smear(after[part], speed * bend * self.camera.shutter * self.camera.lens[0]), *self.camera.blur)
            img[part][new] = soft[new][:, None]

    @staticmethod
    def nods(nod):
        return min(max(round(nod / sim.NOD_STEP), -sim.NOD_MOST), sim.NOD_MOST)

    def add(self, img, pose, them):
        """Another car into the picture. While the shutter is open both cars move, so it is smeared like everything else"""
        c, (x, y, way, speed, bend, nod), (number, x1, y1, way1, speed1) = self.camera, pose, them
        q = complex(x1 - x, y1 - y) * complex(math.cos(way), -math.sin(way))            # where it is, seen from us
        if q.real < toy.AHEAD - 5.0 or abs(q) > FAR:
            return
        lens = (*c.lens[:4], c.lens[4] + self.nods(nod) * sim.NOD_STEP, *c.lens[5:])
        ours, its = speed * c.shutter, speed1 * c.shutter
        moved = (abs(ours * bend) + abs(ours - its) * 10 / max(abs(q) - 6.0, 3.0) ** 2) * c.lens[0]       # so many pixels it moves in this time
        n = 1 + sum(moved > z for z in (1.0, 3.0, 7.0))
        moments = []
        for i in range(n):
            a, b = ours * ((i + 0.5) / n - 0.5), its * ((i + 0.5) / n - 0.5)
            h = way + bend * a
            moments.append(((x + a * math.cos(h), y + a * math.sin(h), h), (x1 + b * math.cos(way1), y1 + b * math.sin(way1), way1)))
        painter = self.painters[number % len(self.painters)]
        shape = painter.shapes(moments, lens, c.mount)
        if painter.box(shape) is None:
            return
        more, p = c.blur[0][0] + 3, painter.around(shape)
        x0, y0 = (max(int(max(z, 0)) - more, 0) for z in p[:2])
        x1, y1 = (min(int(min(z, most)) + more, most) for z, most in zip(p[2:], (640, 360)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        colour, cover = (cv2.GaussianBlur(z, *c.blur) for z in painter.sprite(shape, x0, y0, x1, y1, 3 if n == 1 or q.real > 40 else 2))
        if self.over is not None:
            self.over[y0:y1, x0:x1] = np.maximum(self.over[y0:y1, x0:x1], np.clip(255 * cover, 0, 255).astype(np.uint8))
        part = img[y0:y1, x0:x1]
        part[:] = np.clip(part * (1 - cover[..., None]) + colour * c.light[0, x0:x1, None], 0, 255).astype(np.uint8)


def watch(plan, number, pipe):
    """The process of one camera: a job (n, t, pose, others) comes in, (n, picture) goes out. None = the end"""
    game.awake()
    cv2.setNumThreads(1)
    try:
        eye = Eye(plan, number)
        pipe.send((-1, b""))                            # ready
        while True:
            job = pipe.recv()
            if job is None:
                return
            pipe.send((job[0], eye.see(*job[1:]), eye.over[:UPPER].tobytes() if eye.over is not None and eye.over[:UPPER].any() else None))
    except (EOFError, BrokenPipeError, ConnectionResetError, KeyboardInterrupt):      # the game is over
        return
    except Exception as e:                              # the window has to say it: without this it would wait for the camera for ever
        traceback.print_exc()
        pipe.send((-2, "%s: %s" % (type(e).__name__, e)))
