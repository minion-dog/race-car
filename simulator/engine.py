"""The simulator in a process of its own: the window never waits for it, and it never waits for the window.

    e = Engine(map, reverse=False, who="program")   gets everything ready at once. who: "program" (the real driving program) or "you" (the visitor)
    e.tell(go=True)       off it goes. At any time: speed=2, pause=True, up=True, down, left, right, wheel=0.5 (mouse: -1 left to 1 right, None = the keys), gear=2
    e.news()              list of what has happened since the last time: dicts, see Show.tell
    e.seen()              the newest camera picture with what the program has learned: dict, see Show.picture. None = no new one
    e.close()             ends it at any moment

Simulated time = real time (times the speed). If the laptop is too slow, simulated time runs slower and nothing is left out: news["rate"] says how quick it really is."""
import ctypes
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
import traceback
from multiprocessing import shared_memory
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                  # before numpy: small matrices are faster with one thread
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
RACE_S, WARM_S, SLOWEST = 60.0, 120.0, 5.0                          # the race; the longest warm-up lap: so many seconds, on a very long road as many as it takes with so many cm/s
RACING = "RACE", "YOU DRIVE"                                        # with these words the 60 seconds run
SLACK = dict(program=3.0, you=6.0)                                  # so far over the line (cm, middle of the car) a hand puts it back on the road
LATE_S = 0.10                                                       # so much it may be behind and catch up; more than that is never made up for
# the simulated car is like the real one, as measured in its films: see sim.py
CAR = {"auto": True, "pull": 1.0, "sight": 0.05, "holds": 1.0, "slows": 1.3, "free": 0.06, "kick": 10.0, "sticks": 1.0, "real6": {"left": [0.985, 0.0]}}


class Ring:
    """Messages through shared memory. The writer never waits; the reader gets those it has not seen yet, as long as they are still there"""

    def __init__(self, size, slots, name=None):
        self.size, self.slots, self.last = size, slots, 0
        self.shm = shared_memory.SharedMemory(name=name, create=name is None, size=8 + slots * (size + 8))
        self.n = np.ndarray((1,), np.int64, self.shm.buf)
        if name is None:
            self.n[0] = 0

    def __reduce__(self):                                           # to the other process goes only the name
        return Ring, (self.size, self.slots, self.shm.name)

    def put(self, what):
        q, n = pickle.dumps(what, pickle.HIGHEST_PROTOCOL), int(self.n[0])
        if len(q) <= self.size:
            at = 8 + n % self.slots * (self.size + 8)
            self.shm.buf[at:at + 8] = len(q).to_bytes(8, "little")
            self.shm.buf[at + 8:at + 8 + len(q)] = q
            self.n[0] = n + 1

    def new(self, most=1000):
        """The messages that are new, oldest first, at most the newest so many"""
        n, out = int(self.n[0]), []
        for i in range(max(self.last, n - self.slots + 2, n - most), n):
            at = 8 + i % self.slots * (self.size + 8)
            long = int.from_bytes(self.shm.buf[at:at + 8], "little")
            q = bytes(self.shm.buf[at + 8:at + 8 + min(long, self.size)])
            if int(self.n[0]) - i < self.slots:                     # else it has been written over while it was read
                out.append(pickle.loads(q))
        self.last = n
        return out

    def close(self):
        self.n = None
        self.shm.close()


class Engine:
    """What the window sees of it"""

    def __init__(self, m, reverse=False, who="program", race_s=RACE_S):
        self.facts, self.views, self.orders = Ring(8000, 128), Ring(1400000, 4), Ring(1000, 8)
        self.said = dict(go=False, speed=1, pause=False, up=False, down=False, left=False, right=False, wheel=None, gear=2)
        self.orders.put(self.said)
        ask, work = mp.Pipe()
        job = dict(file=str(m.file), reverse=reverse, who=who, race_s=race_s, seed=random.randrange(1, 10000))
        self.all = [mp.Process(target=think, args=(work,), daemon=True)] if who == "program" else []
        self.all.append(mp.Process(target=world, args=(job, self.facts, self.views, self.orders, ask), daemon=True))
        for p in self.all:
            p.start()
        ask.close()
        work.close()

    def tell(self, **what):
        if any(self.said[k] != v for k, v in what.items()):
            self.said.update(what)
            self.orders.put(self.said)

    def news(self):
        return self.facts.new()

    def seen(self):
        return (self.views.new(1) or [None])[-1]

    def alive(self):
        return self.all[-1].is_alive()

    def close(self):
        for p in self.all:
            p.kill()
        for p in self.all:
            p.join(3)
        for r in (self.facts, self.views, self.orders):
            r.close()


def standing(phase, x, y, th):
    """The news of a car that stands at the start (what is what: see Show.tell)"""
    return dict(phase=phase, t=0.0, x=x, y=y, th=th, v=0.0, k=0.0, steer=0.0, throttle=0.0, word="READY", gear="", laps=0.0, lap_t=[], left=None,
                start=None, warm=None, off=False, outs=0, hand=False, hands=0, rate=1.0)


# ---- from here on: in the other processes
def quick():
    """Windows must not slow it down because it has no window, and other calculations have to wait"""
    if os.environ.get("RACE_SIM_CALM"):                             # only for long tests: these have to wait
        return

    class Power(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]

    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    me, full = ctypes.c_void_p(k.GetCurrentProcess()), Power(1, 1, 0)
    k.SetProcessInformation(me, 4, ctypes.byref(full), ctypes.sizeof(full))
    k.SetPriorityClass(me, 0x8000)


def think(pipe):
    """The long calculations of the program (the road, the fastest path), as on the real car in a process of their own"""
    quick()
    sys.path.insert(0, str(HERE / "program"))
    import cv2
    from core import serve
    cv2.setNumThreads(1)
    serve(pipe)


def world(job, facts, views, orders, core):
    """The simulated world with the driver in it, until the race is over"""
    try:
        quick()
        sys.path[:0] = [str(HERE), str(HERE / "program")]
        from sim import sim
        import race_driver
        show = Show(job, sim, facts, views, orders)
        settings = dict(CAR, at=show.at, reverse=job["reverse"], seconds=show.warm_s + job["race_s"] + 5, film=True, slack=SLACK[job["who"]])
        if job["who"] == "you":
            from hands import Hands
            race_driver.RaceDriver = lambda **_: show.hire(Hands(show))
            settings.update(still_s=1e9, seconds=3600.0, pull=0.0)  # the real car pulls to the right: visitors get one that does not
        else:
            real = race_driver.RaceDriver
            show.core = Core(core)
            race_driver.RaceDriver = lambda **s: show.hire(real(core=show.core, **s))
        sim.Film = lambda name: show
        look = sim.View.picture
        sim.View.picture = lambda self, x, y, th, *q, **w: show.stand(look(self, x, y, th, *q, **w), x, y, th)
        wrong = sim.race((str(HERE / "program"), job["file"], "x", settings, 0, job["seed"]))["crash"]
        if show.phase != "done":
            show.end("error", (wrong or "the race ended by itself").strip().splitlines()[-1])
    except Exception:
        facts.put(dict(phase="error", error=traceback.format_exc().strip().splitlines()[-1]))
    time.sleep(0.2)


class Core:
    """The pipe to the long calculations; busy = one is under way. Then simulated time runs no faster than real time: the program must not get less time for it than on the real car"""

    def __init__(self, pipe):
        self.pipe, self.poll, self.busy = pipe, pipe.poll, 0

    def send_bytes(self, work):
        self.pipe.send_bytes(work)
        self.busy += 1

    def recv(self):
        self.busy -= 1
        return self.pipe.recv()


class Finished(Exception):
    """Ends sim.race"""


class Show:
    """sim.race calls it for every command (drive) and every picture (picture), as it does with its film. It keeps the time, counts the laps, tells the window and ends the race"""
    pics = ()

    def __init__(self, job, sim, facts, views, orders):
        import boards
        self.job, self.facts, self.views, self.orders, self.sim = job, facts, views, orders, sim
        self.b = b = sim.Board(job["file"], job["reverse"])
        self.at, self.warm_s = boards.start_place(b), max(WARM_S, b.lap / SLOWEST)
        self.i = self.at
        self.way, self.v, self.phase, self.driver, self.core, self.info = 0.0, 0.0, "loading", None, None, {}
        self.t0, self.way0, self.start, self.laps, self.lap_t, self.warm = None, 0.0, None, 0.0, [], None
        self.off, self.outs, self.hand, self.hands = False, 0, False, 0
        self.said, self.clock, self.rate, self.seen_at = orders.new(1)[-1], None, 1.0, (0.0, 0.0)

    # ---- before the start
    def hire(self, driver):
        """The driver waits on the start line until the window says go"""
        begin, self.driver = driver.start, driver

        def start(*q, **w):
            self.phase = "ready"
            while not self.order("go"):
                self.facts.put(self.first)
                time.sleep(0.01)
            self.phase = "drive"
            begin(*q, **w)
        driver.start = start
        return driver

    def stand(self, img, x, y, th):
        """Every camera picture comes by here. Before the start: tells the window how it looks"""
        if self.phase in ("loading", "ready"):
            self.first = standing("ready", x, y, th)
            self.views.put(dict(img=img, **self.learned((x, y, th))))
        return img

    def order(self, what):
        """What the window wants now. When the window is gone, this process ends too"""
        self.said = (self.orders.new(1) or [self.said])[-1]
        if not mp.parent_process().is_alive():
            os._exit(1)
        return self.said[what]

    # ---- while it drives
    def drive(self, t, car, steer, gas, word, side, hand):
        self.v = car["v"]
        self.count(t, car, word, hand)
        self.keep_time(t)
        self.tell(t, car, steer, gas, word)
        if self.t0 is not None and t - self.t0 >= self.job["race_s"]:
            self.end("done")
        elif self.t0 is None and self.job["who"] == "program" and t > self.warm_s:
            self.end("done")

    def count(self, t, car, word, hand):
        """Where on the road is it, how many laps, has it left the road"""
        b, c, s = self.b, math.cos(car["th"]), math.sin(car["th"])
        x, y = car["x"] + self.sim.MIDDLE * c, car["y"] + self.sim.MIDDLE * s
        near = (self.i + np.arange(-14, 26)) % b.n
        j = int(np.argmin((b.mid[near, 0] - x) ** 2 + (b.mid[near, 1] - y) ** 2))
        self.way, self.i = self.way + (j - 14) * b.step, int(near[j])
        side = float((x - b.mid[self.i, 0]) * b.normal[self.i, 0] + (y - b.mid[self.i, 1]) * b.normal[self.i, 1])
        room = b.hl[self.i] - side if side > 0 else b.hr[self.i] + side
        off, self.hands, self.hand = room < (0.5 if self.off else 0.0), self.hands + (hand and not self.hand), hand
        self.outs, self.off = self.outs + (off and not self.off), off
        if self.t0 is None and word in RACING:                      # the race begins here, with the car moving: this is its finish line
            self.t0, self.way0, self.start, self.warm = t, self.way, (float(b.mid[self.i, 0]), float(b.mid[self.i, 1]), float(b.th[self.i])), t
        if self.t0 is not None:
            old, self.laps = self.laps, (self.way - self.way0) / b.lap
            if self.laps >= len(self.lap_t) + 1:
                share = (self.laps - len(self.lap_t) - 1) / max(self.laps - old, 1e-9)
                self.lap_t.append(t - share * (t - self.t_last) - self.t0)
        self.t_last = t

    def keep_time(self, t):
        """Simulated time waits for real time"""
        speed = 1 if self.core is not None and self.core.busy else self.order("speed")
        while self.order("pause"):
            time.sleep(0.01)
            self.clock = None
        if self.clock is None:
            self.seen_at = time.perf_counter(), t
        if self.clock is None or self.clock[2] != speed:
            self.clock = time.perf_counter(), t, speed
        due = self.clock[0] + (t - self.clock[1]) / speed
        now = time.perf_counter()
        if now < due:
            time.sleep(due - now)
        elif now - due > LATE_S:
            self.clock = now - LATE_S, t, speed
        if now - self.seen_at[0] > 1.0:
            self.rate, self.seen_at = (t - self.seen_at[1]) / (now - self.seen_at[0]), (now, t)

    def tell(self, t, car, steer, gas, word):
        """The news.  t = s since the start    x, y, th = the true place (cm, rad; middle of the rear axle)    v = cm/s    k = bend, 1/cm
        steer = -1 left to 1 right    throttle = -1 to 1    word = what the program does    gear = "4 of 6"
        laps of the race    lap_t = race times at which a lap was full    left = s of the race, None in the warm-up lap    start = the place where the race began    warm = s of the warm-up lap
        off = over the line, outs = how often    hand = a hand puts it back, hands = how often    rate = how quick simulated time runs"""
        gear = self.info.get("gear")
        self.facts.put(dict(
            phase=self.phase, t=t, x=car["x"], y=car["y"], th=car["th"], v=car["v"], k=car["k"],
            steer=max(-1.0, min(1.0, (steer - 128) / 127)), throttle=max(-1.0, min(1.0, (gas - 128) / 72)), word=word, gear="%s of 6" % gear if gear else "",
            laps=self.laps, lap_t=self.lap_t, left=None if self.t0 is None else max(self.job["race_s"] - (t - self.t0), 0.0), start=self.start, warm=self.warm,
            off=self.off, outs=self.outs, hand=self.hand, hands=self.hands, rate=self.rate))

    def end(self, phase, error=None):
        """The last news"""
        self.phase = phase
        self.facts.put(dict(phase=phase, error=error, laps=self.laps, lap_t=self.lap_t, warm=self.warm, tried=self.warm_s, outs=self.outs, hands=self.hands))
        raise Finished

    def picture(self, img, t, pose, driver):
        """The program has looked at a picture"""
        self.info = driver.info or {}
        self.views.put(dict(img=img, marks=[(float(q[0]), float(q[1])) for q in driver.marks], plan_s=self.info.get("plan_s"), **self.learned(pose)))

    def learned(self, pose):
        """What the program knows of the road, laid over the true board: it has its own idea of where things are, here its car is put on the true car"""
        m = (self.driver.seen_map() or {}) if self.driver is not None else {}
        lens = getattr(sys.modules.get("lane"), "LENS", None)          # how the camera sits, as the program has measured it: with that its map lies right in its picture
        out = dict(mid=None, edges=[], plan=None, whole=None, closed=bool(m.get("closed")), pose=tuple(float(q) for q in pose), lens=None if lens is None else [float(q) for q in lens])
        if m.get("car") is None:
            return out
        x, y, th = (float(q) for q in m["car"][:3])
        c, s = math.cos(pose[2] - th), math.sin(pose[2] - th)

        def lay(P):
            P = np.asarray(P, float)
            P = P[::len(P) // 500 + 1]
            return np.stack([pose[0] + c * (P[:, 0] - x) - s * (P[:, 1] - y), pose[1] + s * (P[:, 0] - x) + c * (P[:, 1] - y), *P[:, 2:].T], 1).astype(np.float32)
        there = lambda q: q is not None and len(q) > 1
        out.update(mid=lay(m["mid"]) if there(m.get("mid")) else None, plan=lay(m["line"]) if there(m.get("line")) else None, edges=[lay(q) for q in m.get("edges") or () if there(q)])
        if out["closed"] and out["mid"] is not None and out["plan"] is not None:
            out["whole"] = self.fitted(out["mid"], out["plan"], pose)
        return out

    def fitted(self, mid, plan, pose):
        """The planned path for the view from above. Near the car the learned road lies right, but far away small mistakes add up:
        here the whole lap is turned and shifted so that it fits the true road best"""
        near = lambda P: int(np.argmin((P[:, 0] - pose[0]) ** 2 + (P[:, 1] - pose[1]) ** 2))
        A, B = (np.roll(P, -near(P), 0)[(np.arange(200) * len(P) / 200).astype(int)] for P in (mid[:, :2].astype(float), self.b.mid))
        a, b = A.mean(0), B.mean(0)
        x, y, u, v = *(A - a).T, *(B - b).T
        turn = math.atan2(float((x * v - y * u).sum()), float((x * u + y * v).sum()))
        c, s = math.cos(turn), math.sin(turn)
        x, y = (plan[:, :2] - a).T
        return np.stack([b[0] + c * x - s * y, b[1] + s * x + c * y], 1).astype(np.float32)

    def save(self, *_):
        return ""
