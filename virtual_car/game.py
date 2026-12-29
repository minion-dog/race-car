"""The game: one board, up to four virtual cars on it, and the referee. SIMULATION: nothing here is a result of the real car.

    game = Game(Plan(shape="oval", number=4101, cars=2, race=True))
    game.hear(0, 0x80, 0xA0)                    a command for car 0, as it comes by radio
    game.step()                                 5 ms go by
    game.state()                                where everybody is, laps, how often off the road, hits

GHOSTS (race=False): every car has the board for itself, they drive through each other and do not see each other. All get exactly the same car, camera and starting place, so the better program wins.
RACE (race=True): they start one behind the other, see each other and can crash.
How a car drives, its camera and its delays come from sim/ (measured on the real car); the tyres are those of 28 Dec: from about 205 to 245 cm/s2 on they slide."""
import ctypes
import math
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sim"), str(HERE.parent / "signs")]
sys.path += [str(HERE.parent / "qr_bridges"), str(HERE.parent / "qr_bridges" / "tests")]
import numpy as np  # noqa: E402
import boards  # noqa: E402
import sim  # noqa: E402
import toy  # noqa: E402
from radio import CAMERA, COMMANDS, Radio  # noqa: E402

MOST = 4                                               # cars at once
TYRES = 205.0, 245.0                                   # what they hold sideways (cm/s2)
DRAW_S = 0.015                                         # a picture is ready so long after it was taken. The car answers so much sooner, so all in all it is as late as the real one
RACE_S, REST_S, SIGN_S = 60.0, 2.0, 12.0               # a run is measured for 60 s. A car that stood so long has ended its run, with traffic signs on the board only after the second time
GRID = 22.0                                            # from one car to the next at the start of a race (cm)
STRAIGHT = 45.0                                        # so much straight road lies before the first car at the start (cm)
APART = 0.2                                            # two cars that are further apart than twice this may hit each other again (cm)
PASSED = 8.0                                           # who was behind and is so much further than the other one now has overtaken it (cm, from middle to middle)
BEHIND_S = 0.5                                         # the laptop was busy for longer than this: the game goes on from now, it does not hurry after the time
BESIDE = 4.5                                           # a sign stands so far outside the solid line (cm)
SIZE = 3.0                                             # and is so wide (cm)
LIGHT_S = dict(light_red=7.0, light_green=9.0, light_yellow=2.0)
STOOD_S, BEFORE = 1.0, 45.0                             # a STOP sign is obeyed by who stood for so long, at most so far before it (cm)
ROAD = "limit_50", "people", "bump", "end"              # the second choice of signs, in the order in which a car comes to them
FAST = dict(limit_50=0.5 * 90 + 6, people=30.0 + 6, bump=26.0 + 6)      # who passes such a sign is at most so fast (cm/s): what signs/rules.py says, and a little for the speed that no car holds exactly
WIDE = dict(cone=1.6, person=2.9)                      # the cone and the person: so wide (cm), as in tests/test_small.py
CONE_ASIDE = 0.5                                       # the cone stands so far left of the middle line (share of the way to the solid line), so there is room to its right
WALK_S, WAIT_S, WAITS = 5.0, 9.0, 4.0                  # the person crosses the road in so many seconds, then waits for so many, so far outside the solid line (cm)
PAST = 2.0                                             # a car has passed a thing when its tail is so far behind it (cm)
CARDS, FLOOR, FOUND = 90.0, 240.0, 45.0                # the four QR cards stand on a square of this size, in the middle of so much free floor. A car that comes so near to the next card has found it (cm)


@dataclass
class Plan:
    """Everything that is chosen before a game"""
    shape: str = "oval"                                # oval, rectangle, triangle, bean, deep bean, L, S, free, or a board of the lab: long, pink, white1, or a map of the simulator: its file with the whole way, without .npz
    number: int = 4101                                 # which of the made-up boards of this shape
    reverse: bool = False
    race: bool = False                                 # False = ghosts
    night: bool = False
    night_eyes: bool = True                            # and then every program gets the night eyes of dark/night.py (join.py)
    what: str = ""                                     # "" = only the road, "signs" = a STOP sign and a traffic light beside it, "road" = the signs of ROAD, "objects" = a cone on the road and a person who walks across it, "signs+road+objects" or two of them = together, "qr" = QR cards on free floor and no road at all
    cars: int = 1
    seed: int = 1                                      # which car and camera: every number is a slightly different one

    @property
    def empty(self):
        """QR cards: there is no road at all"""
        return self.what == "qr"

    def cards(self):
        """The QR cards, each one shows to the next and the last one to the first: [(card.Bridge, x, y, facing)], and where a car starts: x, y, heading"""
        import world
        out, (x, y, way) = world.ring(CARDS)
        return [(q, a + FLOOR / 2, b + FLOOR / 2, facing) for q, a, b, facing in out], (x + FLOOR / 2, y + FLOOR / 2, way)

    @property
    def signed(self):
        """Are there traffic signs?"""
        return bool({"signs", "road"} & set(self.what.split("+")))

    @property
    def objects(self):
        """Do a cone and a person stand in the way?"""
        return "objects" in self.what.split("+")

    @property
    def shown(self):
        """Does anything stand at the road that the window has to show?"""
        return self.signed or self.objects

    def board(self):
        return board_of(self.shape, self.number, self.reverse)

    def seed_of(self, car):
        """Everybody gets the same car: only the programs shall differ"""
        return self.seed

    def more(self):
        return {}

    def signs(self):
        """[(name, the point of the middle line beside which it stands)]"""
        kinds, b, out = self.what.split("+"), self.board() if self.shown else None, []
        most = 4 * self.objects + len(ROAD) * ("road" in kinds) + 2 * ("signs" in kinds)      # the person may choose among three places
        places = quiet_places(b, most) if most else []
        if self.objects:
            cone, *more = places[:4]
            person = max(more, key=lambda i: room_to_wait(b, i))
            out, places = [("cone", cone), ("person", person)], [i for i in places if i not in (cone, person)]
        if "signs" in kinds:
            out, places = [*out, *zip(("stop", "light"), places)], places[2:]
        return [*out, *zip(ROAD, sorted(places[:len(ROAD)]))] if "road" in kinds else out

    def spot(self, name, i, t=0.0):
        """Where it stands in second t of the game: x, y, facing. Everything shows to the cars that come"""
        b = self.board()
        if name == "cone":
            x, y = b.mid[i] + CONE_ASIDE * b.half_left[i] * b.normal[i]
        elif name == "person":
            x, y = b.mid[i] + across(b, i, t) * b.normal[i]
        else:
            return beside(b, i)
        return float(x), float(y), float(b.way[i]) + math.pi

    def things(self):
        """What stands beside the road: functions of the time that give a cards.Plate, or None when there is nothing at this moment"""
        if not self.shown:
            return []
        import traffic
        out = []
        for name, i in self.signs():
            if name in traffic.THINGS:
                out.append(lambda t, name=name, i=i: traffic.thing(name, *self.spot(name, i, t)))
                continue
            x, y, facing = self.spot(name, i)
            if name == "light":
                lamps = {q: traffic.plate(q, x, y, facing, SIZE * 1.4) for q in LIGHT_S}
                out.append(lambda t, lamps=lamps: lamps[light(t)])
            else:
                plate = traffic.plate(name, x, y, facing, SIZE)
                out.append(lambda t, plate=plate: plate)
        return out


kept = {}


def board_of(shape, number, reverse):
    """The same board is made only once"""
    key = shape, number, reverse
    if key not in kept:
        if Path(shape).is_absolute():                  # a map of the simulator has its true size already
            boards.REAL.setdefault(shape, 1.0)
        kept[key] = sim.Board(number, shape, reverse=reverse)
    return kept[key]


def light(t):
    """What the traffic light shows in this second"""
    t %= sum(LIGHT_S.values())
    for name, s in LIGHT_S.items():
        if t < s:
            return name
        t -= s
    return name


def quiet_places(b, n):
    """n places where the road before them is as straight as possible, far away from each other: points of the middle line"""
    bent, cm = np.abs(boards.bend(b.mid)), lambda q: int(round(q / b.step))
    worst = np.array([np.take(bent, np.arange(i - cm(45), i + cm(8)), mode="wrap").max() for i in range(b.n)])
    out = []
    for i in np.argsort(worst):
        if all(min((i - q) % b.n, (q - i) % b.n) > b.n // (2 * n) for q in out):
            out.append(int(i))
        if len(out) == n:
            break
    return out


def beside(b, i):
    """A place beside the road for a sign that looks at the cars coming to point i: x, y, facing. On the side where no other piece of road is near"""
    spots = [b.mid[i] + side * (half[i] + BESIDE) * b.normal[i] for side, half in ((1, b.half_left), (-1, b.half_right))]
    room = [np.hypot(*(b.mid - q).T).min() - (b.half_left[i] if k == 0 else b.half_right[i]) for k, q in enumerate(spots)]
    x, y = spots[0] if room[0] >= BESIDE - 1.0 else spots[int(np.argmax(room))]
    return float(x), float(y), float(b.way[i]) + math.pi


def room_to_wait(b, i):
    """How much room the person has on the narrower side of the road at point i (cm): another piece of the road may be near"""
    return min(np.hypot(*(b.mid - (b.mid[i] + side * (half[i] + WAITS) * b.normal[i])).T).min() - half[i] for side, half in ((1, b.half_left), (-1, b.half_right)))


def across(b, i, t):
    """How far left of the middle line the person is in second t (cm): waits on the left, crosses, waits on the right, crosses back"""
    left, right = b.half_left[i] + WAITS, -b.half_right[i] - WAITS
    t %= 2 * (WAIT_S + WALK_S)
    if t >= WAIT_S + WALK_S:
        t, left, right = t - WAIT_S - WALK_S, right, left
    return float(left + (right - left) * max(t - WAIT_S, 0.0) / WALK_S)


@dataclass
class Run:
    """One drive of a car, from the moment it moves until it stands again"""
    t: float                                           # when it began, and how many laps the car had driven, how often it had been off the road, had hit somebody and had overtaken somebody by then
    before: float
    outs: int
    hits: int
    passed: int
    laps: float = 0.0
    s: float = 0.0
    laps60: float | None = None                        # after 60 seconds
    outs60: int = 0
    hits60: int = 0
    passed60: int = 0
    obeyed: int = 0                                    # signs, in the 60 seconds
    missed: int = 0
    times: tuple = ()                                  # seconds for every whole lap


class Car(sim.Race):
    """A car of the simulator whose commands come by radio. sim.Race does the rest: how it drives, where on the road it is, when it goes over a line"""

    def __init__(self, plan, number):
        self.plan, self.number, self.todo, self.heard, self.shots = plan, number, deque(), -9.0, 0
        self.run_, self.runs, self.hits, self.was_hit, self.passed, self.found = None, [], 0, 0, 0, 0
        self.cards, self.first = plan.cards() if plan.empty else ((), None)
        self.signs = {name: [i, -1, -1e9] for name, i in plan.signs()}                       # where it stands, how far the nose was from it a moment ago (points), and the way driven when it was passed last
        self.stood = -1e9                              # the way driven when it stood last
        self.touched = set()                           # the cone, the person: hit since they were passed last
        super().__init__(plan.board(), None, plan.seed_of(number), **plan.more())
        self.referee = False
        self.habits["grip"] = float(np.random.default_rng([self.seed, 9]).uniform(*TYRES))
        self.home()

    def lay(self, board):
        """Without a camera: that one has its own process (car_view.py)"""
        self.board, self.camera = board, None
        self.walls = sim.WallErrors(board, np.random.default_rng([self.seed, 6]))

    def put(self, place, side=0.0, angle=0.0):
        super().put(place, side, angle)
        for q in ("dead", "dead_gas"):
            self.car[q] -= DRAW_S
        self.command, self.run_ = (0x80, 0x80, ""), None
        self.todo.clear()
        self.stood = -1e9
        self.touched.clear()
        for q in self.signs.values():
            q[1:] = -1, -1e9

    def home(self):
        """To the start: ghosts all to the same place, in a race one behind the other"""
        back = GRID * self.number if self.plan.race else 0.0
        self.put(self.board.before_bend(STRAIGHT) - round(back / self.board.step))
        if self.cards:
            x, y, way = self.first
            self.found = 0
            self.car.update(x=x - back * math.cos(way), y=y - back * math.sin(way), th=way)

    def done(self):
        """Laps since the start. With QR cards: rounds from card to card"""
        return self.found / len(self.cards) if self.cards else self.driven / self.board.lap

    def due(self):
        """When the camera takes a picture now: (second, so late it arrives, what it depends on). Its clock is the one of the real camera, see sim.Race.camera_step"""
        if self.t < self.next_picture:
            return None
        self.n_picture += 1
        self.next_picture += sim.PICTURE_S if self.shake.random() > sim.LONG_CHANCE else float(self.shake.choice(sim.LONG_GAPS))
        same = math.exp(-sim.PICTURE_S / sim.NOD_S)
        self.nod = self.nod * same + math.sqrt(1 - same ** 2) * sim.NOD * min(abs(self.car["v"]) / sim.NOD_V, 1.0) * float(self.shake.normal())
        late, shake = sim.LATE_S[self.n_picture % len(sim.LATE_S)], float(self.shake.normal(0, sim.SHAKE_S))
        return None if late is None else (self.t, max(late + shake, 0.0), self.pose())

    def roll(self):
        """5 ms: the commands that have arrived, the car, the referee"""
        while self.todo and self.todo[0][0] <= self.t:
            _, steer, gas = self.todo.popleft()
            self.command = steer, gas, ""
        self.car_step()
        self.t += sim.STEP
        self.count()

    def count(self):
        """A run begins when a standing car drives off. After 60 seconds its laps are written down"""
        r = self.run_
        if self.cards:                                 # there is no road that it could leave
            self.out = False
            self.outs.clear()
            _, x, y, _ = self.cards[self.found % len(self.cards)]
            if abs(complex(*self.middle()) - complex(x, y)) < FOUND:
                self.found += 1
        if r is None:
            if abs(self.car["v"]) > 1.0:
                self.run_ = Run(self.t, self.done(), len(self.outs), self.hits, self.passed)
            return
        r.s, r.laps = self.t - r.t, self.done() - r.before
        if self.still >= STOOD_S:
            self.stood = self.driven
        if self.plan.objects:
            self.touch()
        for name, (i, was, last) in self.signs.items():
            n = self.board.n
            i += round((toy.LONG + PAST) / self.board.step) if name in WIDE else 0         # a thing is passed with the tail, a sign with the nose
            to = (self.place + round(toy.LONG / 2 / self.board.step) - i + n // 2) % n - n // 2
            self.signs[name][1] = to
            if was < 0 <= to < was + 30 and self.driven - last > self.board.lap / 2:        # its nose passes the sign
                self.signs[name][2] = self.driven
                good = name not in self.touched if name in WIDE else light(self.t) != "light_red" if name == "light" else abs(self.car["v"]) < FAST[name] if name in FAST else self.driven - self.stood < BEFORE
                if r.laps60 is None and name != "end":            # END allows everything
                    r.obeyed, r.missed = r.obeyed + good, r.missed + (not good)
                self.touched.discard(name)
        if r.laps >= len(r.times) + 1:
            r.times += (r.s - sum(r.times),)
        if r.laps60 is None and r.s >= RACE_S:
            r.laps60, r.outs60, r.hits60, r.passed60 = r.laps, len(self.outs) - r.outs, self.hits - r.hits, self.passed - r.passed
        if self.still > (SIGN_S if self.plan.shown else REST_S):
            self.end_run()

    def touch(self):
        """Is the cone or the person under the car now? (This is only counted: in the simulation the car drives on)"""
        x, y = self.middle()
        c, s = math.cos(self.car["th"]), math.sin(self.car["th"])
        for name, (i, _, _) in self.signs.items():
            if name not in WIDE:
                continue
            a, b, _ = self.plan.spot(name, i, self.t)
            a, b, half = a - x, b - y, WIDE[name] / 2
            if abs(a * c + b * s) < toy.LONG / 2 + half and abs(b * c - a * s) < toy.WIDE / 2 + half:
                self.touched.add(name)

    def end_run(self):
        if self.run_ is not None and self.run_.s > 1.0:
            self.runs.append(self.run_)
        self.run_ = None

    def tell(self):
        """For the window"""
        r = self.run_ or (self.runs[-1] if self.runs else None)
        x, y = self.middle()
        out = dict(x=x, y=y, th=self.car["th"], v=self.car["v"], k=self.car["k"], steer=self.command[0], gas=self.command[1], side=self.side, out=bool(self.out), driven=self.driven, moving=self.run_ is not None, heard=self.t - self.heard, laps=0.0, s=0.0,
                   laps60=None, best=None, last=None, outs=0, hits=0, was_hit=self.was_hit, passed=0, obeyed=0, missed=0)
        if r is not None:
            done = r.laps60 is not None
            out.update(laps=r.laps, s=r.s, laps60=r.laps60, best=min(r.times) if r.times else None, last=r.times[-1] if r.times else None,
                       outs=r.outs60 if done else len(self.outs) - r.outs, hits=r.hits60 if done else self.hits - r.hits, passed=r.passed60 if done else self.passed - r.passed, obeyed=r.obeyed, missed=r.missed)
        return out


def overlap(A, B):
    """Two cars, given by their corners: (how deep they are in each other, the direction from A to B), or None when there is room between them"""
    best = None
    for P in (A, B):
        for i in (0, 1):
            n = -1j * (P[i + 1] - P[i])
            n /= abs(n)
            a, b = (Q.real * n.real + Q.imag * n.imag for Q in (A, B))
            if b.mean() < a.mean():
                n, a, b = -n, -a, -b
            deep = float(a.max() - b.min())
            if deep <= 0:
                return None
            if best is None or deep < best[0]:
                best = deep, n
    return best


class Game:
    def __init__(self, plan):
        self.plan, self.t = plan, 0.0
        self.cars = [Car(plan, i) for i in range(plan.cars)]
        self.touching, self.leads = set(), {}          # pairs of cars that touch each other now; which one of a pair is ahead, only for those that are near each other

    def hear(self, car, steer, gas, t=None):
        """A command that arrived in second t of the game"""
        if 0 <= car < len(self.cars):
            c = self.cars[car]
            c.todo.append((self.t if t is None else t, steer, gas))
            c.heard = c.t

    def seen_by(self, car):
        """The cars that this one can see: (number, x, y, heading, speed)"""
        return [(c.number, *c.middle(), c.car["th"], c.car["v"]) for c in self.cars if c is not car] if self.plan.race else []

    def step(self):
        """5 ms. Returns the pictures that are taken now: (car, second, so late it arrives, pose, others)"""
        shots = [(c.number, *q, self.seen_by(c)) for c in self.cars for q in (c.due(),) if q is not None]
        for c in self.cars:
            c.roll()
        if self.plan.race:
            for a, b in combinations(self.cars, 2):
                self.bump(a, b)
                self.order(a, b)
        self.t += sim.STEP
        return shots

    def bump(self, a, b):
        """Two cars that touch push each other away and lose the speed with which they came together. Whoever drove into the other one gets the hit"""
        if abs(complex(*a.middle()) - complex(*b.middle())) > toy.LONG + 2.0:
            self.touching.discard((a.number, b.number))
            return
        A, B = (toy.corners(*c.middle(), c.car["th"]) for c in (a, b))
        hit = overlap(A, B)
        if hit is None:
            if overlap(*(toy.corners(*c.middle(), c.car["th"], APART) for c in (a, b))) is None:
                self.touching.discard((a.number, b.number))
            return
        deep, n = hit
        along = [math.cos(c.car["th"]) * n.real + math.sin(c.car["th"]) * n.imag for c in (a, b)]
        to_b, to_a = a.car["v"] * along[0], -b.car["v"] * along[1]
        for c, way in ((a, -1), (b, 1)):
            c.car["x"] += way * deep / 2 * n.real
            c.car["y"] += way * deep / 2 * n.imag
        if to_b + to_a > 0:
            a.car["v"] -= (to_b + to_a) / 2 * along[0]
            b.car["v"] += (to_b + to_a) / 2 * along[1]
            if (a.number, b.number) not in self.touching:
                it, other = (a, b) if to_b >= to_a else (b, a)
                it.hits += 1
                other.was_hit += 1
        self.touching.add((a.number, b.number))

    def order(self, a, b):
        """Who of the two is ahead? When that changes, one has overtaken the other. On a round road that has no meaning for cars on opposite sides"""
        n, pair = a.board.n, (a.number, b.number)
        ahead = ((a.place - b.place + n // 2) % n - n // 2) * a.board.step
        if abs(ahead) > a.board.lap / 4:
            self.leads.pop(pair, None)
        elif abs(ahead) > PASSED:
            first = a if ahead > 0 else b
            first.passed += self.leads.get(pair, first.number) != first.number
            self.leads[pair] = first.number

    def home(self):
        for c in self.cars:
            c.end_run()
            c.home()
        self.touching.clear()
        self.leads.clear()

    def new_run(self):
        """G was pressed for everybody: what they drove until now was the warm-up"""
        for c in self.cars:
            c.end_run()

    def state(self):
        return dict(t=self.t, cars=[c.tell() for c in self.cars])


# =====================================================================
# IN REAL TIME, BY RADIO
# =====================================================================


def awake(first=False):
    """Windows must not slow this process down to save power, because it has no window. first: and it does not wait for other programs"""
    try:
        class Power(ctypes.Structure):
            _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        me, full = ctypes.c_void_p(k.GetCurrentProcess()), Power(1, 1, 0)
        k.SetProcessInformation(me, 4, ctypes.byref(full), ctypes.sizeof(full))
        k.SetPriorityClass(me, 0x80 if first else 0x8000)
    except Exception:
        pass


class Guests:
    """Who drives which car at an address that all other PCs use: the first PC that comes gets the first free car, the next one the next"""

    def __init__(self, cars):
        self.cars, self.who = list(cars), {}

    def __call__(self, guest):
        if guest not in self.who and len(self.who) < len(self.cars):
            self.who[guest] = self.cars[len(self.who)]
        return self.who.get(guest)


def serve(plan, pipe, eyes, homes, guests=(), ports=(COMMANDS, CAMERA)):
    """The process that moves all cars, hears the commands and sends the pictures.
    pipe: orders of the window (("state", None or the car whose picture is wanted), ("home",), ("run",), ("quit",)), and the answers. eyes: a pipe to the camera of every car (car_view.watch).
    homes: the address of every car on this PC, None = this car is for another PC. guests: addresses of this PC that other PCs use"""
    awake(True)
    game, clock, radios, trouble, broken, inbox = Game(plan), time.perf_counter, [], [], [], deque()
    n, asked, ready, lost = len(game.cars), [{} for _ in game.cars], [False] * len(game.cars), [0] * len(game.cars)
    free = Guests(i for i in range(n) if homes[i] is None)
    heard = lambda car, steer, gas, _: inbox.append((clock(), car, steer, gas))
    for address, which in [(q, lambda _, i=i: i) for i, q in enumerate(homes) if q] + [(q, free) for q in guests]:
        try:
            radios.append(Radio(address, which, heard, ports))
        except OSError as e:
            trouble.append("%s: %s" % (address, e.strerror or e))
    begun, last = clock(), [None] * n                    # the last picture of every camera, and where in it something stands

    def deliver(i):
        """The pictures of car i, each at the moment it arrives at the real laptop"""
        while True:
            try:
                k, jpeg, *over = eyes[i].recv()
            except (EOFError, OSError):
                return
            if k == -2:                                 # it has ended with a mistake
                broken.append("Camera %d stopped: %s" % (i + 1, jpeg))
                return
            if k < 0:
                ready[i] = True
                continue
            t, late = asked[i].pop(k)
            wait = begun + t + late + DRAW_S - clock()
            if wait > 0:
                time.sleep(wait)
            game.cars[i].shots += 1
            last[i] = jpeg, over[0] if over else None
            for r in radios:
                r.send(i, jpeg, t + late)

    for i in range(n):
        threading.Thread(target=deliver, args=(i,), daemon=True).start()
    k = 0
    try:
        while True:
            now = clock() - begun
            if now - game.t > BEHIND_S:
                begun += now - game.t
                now = game.t
            while game.t < now:
                while inbox and inbox[0][0] - begun <= game.t:
                    t, *order = inbox.popleft()
                    game.hear(*order, t - begun)
                for i, t, late, pose, others in game.step():
                    if ready[i] and any(r.watched(i) for r in radios):
                        if len(asked[i]) < 3:
                            k += 1
                            asked[i][k] = t, late
                            eyes[i].send((k, t, pose, others))
                        else:
                            lost[i] += 1
            while pipe.poll():
                order, *more = pipe.recv()
                if order == "state":
                    pipe.send(dict(game.state(), seen=last[more[0]] if more and more[0] is not None else None, ready=all(ready), trouble=trouble, broken=broken, guests=dict(free.who), lost=list(lost), shots=[c.shots for c in game.cars], watched=[any(r.watched(i) for r in radios) for i in range(n)]))
                elif order == "home":
                    game.home()
                elif order == "run":
                    game.new_run()
                elif order == "quit":
                    return
            time.sleep(0.001)
    except (EOFError, OSError, KeyboardInterrupt):      # the window is gone
        return
    finally:
        for r in radios:
            r.close()
        for q in eyes:
            try:
                q.send(None)
            except OSError:
                pass
