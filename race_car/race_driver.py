"""The race driver. It knows the board: place.py finds where the car is, racer.py steers it along the planned fastest line.
While the place is not known (the start, bad pictures) the old driver of Line Car 2 follows the dashes slowly.
see() runs for every picture, act() up to 50 times a second in another thread. They only share the finished note self.snap."""
import math
from pathlib import Path

import driver
import eyes
import place
import racer
from seen import line_points

BOARDS = Path(__file__).resolve().parent / "boards"
SURE_S, SURE = 0.25, 0.45                   # the place must be sure for this long before the planned line takes over
OLD_S = 0.2                                 # no new picture for this long (happens about twice a minute): throttle off, steer on along the planned line
TRUST_S = 0.8                               # place not sure any more: drive on along the planned line by dead reckoning for this long
CREEP = 12.0                                # lost and the old driver sees no dashes: roll on slowly with the best guess, standing still helps nobody (cm/s)
START_S, READY = 0.5, 0.62                  # before the start: a fresh check every 0.5 s; this share of what it sees must lie on the map
FITS, BETTER = 0.80, -0.5                   # and the start arrow must fit as well as the best other place on the board
SEEN_S = 0.7                                # but only while the pictures show lines of the board

# the turning test (key T): four circles. Does the car turn tighter with more than the 0x40-0xC0 of the course starter? (its phone app uses 0x00-0xFF)
CIRCLES = [("LEFT normal", 0x40), ("LEFT more", 0x00), ("RIGHT normal", 0xC0), ("RIGHT more", 0xFF)]
WAIT_S, PUSH_S, ROLL_S = 1.5, 0.3, 4.2       # stand (wheels turn), push, roll

_look, _memo = eyes.dashes, [None, None]


def _once(img, horizon=eyes.HORIZON):
    """Both drivers need the dashes of the same picture: look only once."""
    if _memo[0] is not img:
        _memo[1] = _look(img, horizon)
        _memo[0] = img
    return list(_memo[1][0]), _memo[1][1]


eyes.dashes = _once

class RaceDriver:
    def __init__(self, board="long", v=30.0, line=None, delay=place.DELAY, start_cm=None, **cfg):
        self.follow = driver.Driver()
        self.place = place.Place(str(BOARDS / (board + "_map.npz")), delay=delay)
        self.set_line(line or str(BOARDS / (board + "_line.npz")), v, **cfg)
        self.board, self.racing, self.start_cm = board, False, start_cm
        self.good, self.ready, self.t_seed, self.votes = None, False, None, []
        self.start()
        self.racing = False

    def set_line(self, line, v, v_straight=None, **cfg):
        self.racer = racer.Racer(line, v=v, v_straight=v_straight or v, **cfg)

    def start(self, circles=False):
        self.circles, self.t_go = circles, None
        self.follow.start()
        self.place.reset()
        self.racer.reset()
        self.on_line, self.t_sure, self.spot, self.n_lock, self.lock = False, None, None, 0, -1
        self.slow, self.snap, self.way, self.s_old, self.marks, self.t_on = (0x80, 0x80, "NO LINE"), None, 0.0, None, [], -9.0
        self.t_first, self.t_lines, self.t_ready = None, -9.0, -9.0
        if self.ready:                                                               # it stands at the start arrow: race from the first moment
            self.place.main, self.place.t = self.good, self.good.t
            self.on_line, self.n_lock, self.t_sure, self.t_on = True, 1, self.good.t, self.good.t
            self.t_ready = self.good.t
        self.good, self.ready, self.t_seed, self.votes = None, False, None, []
        self.racing = True

    def wait(self, img, t):
        """Before the start: does the car stand at the start arrow?"""
        ink, walls = eyes.dashes(img)
        self.marks = [q for q in ink if q[4] < 0.75]
        if self.start_cm is None:
            self.follow.step(img, t)
        else:
            self.standing(t, line_points(walls))

    def standing(self, t, lines):
        if self.t_seed is None or t - self.t_seed > START_S:
            m = self.place.main if self.t_seed is not None else None
            Q = self.place.points(self.marks, lines)
            if m is None or len(Q) < 6 or not self.marks:
                self.votes = []
            else:                                                                    # does the start arrow fit better than the rest of the board?
                (here, fits), (there, _) = self.place.best(Q, self.start_cm), self.place.best(Q, self.start_cm, False)
                self.votes = (self.votes + [(here - there, fits)])[-4:]
            k = len(self.votes)
            self.ready = (k >= 2 and sum(q[0] for q in self.votes) / k > BETTER and sum(q[1] for q in self.votes) / k > FITS
                          and m.quality > READY and m.across < 1.2 and m.tilt < 0.12)
            self.good, self.spot = (m, m.spot) if self.ready else (None, None)
            self.place.stand(t, self.start_cm)
            self.t_seed = t
        self.place.see(t, self.marks, lines)

    def stop(self):
        self.racing = False
        self.follow.stop()

    # ---- pictures
    def see(self, img, t):
        ink, walls = eyes.dashes(img)
        self.new(t, img, [q for q in ink if q[4] < 0.75], line_points(walls))

    def new(self, t, img, marks, lines):
        self.marks = marks
        p = self.spot = self.place.see(t, marks, lines)
        ok = not p.lost and (p.sure > SURE or t - self.t_ready < 4.0)                # on the first straight it cannot know the exact cm along yet, that is fine
        if not ok:
            self.t_sure = None
        elif self.t_sure is None:
            self.t_sure = t
        on = ok and t - self.t_sure >= (0.0 if self.on_line else SURE_S)
        if on and not self.on_line:
            self.n_lock += 1
        if on:
            self.t_on = t
        else:
            if self.on_line:
                self.follow.start()                                                  # the old driver begins afresh
            self.slow = self.follow.step(img, t)
        self.on_line = on
        if self.t_first is None:
            self.t_first = t
        if len(marks) + len(lines) >= 5:
            self.t_lines = t
        guess = self.slow[2] == "NO LINE" and t - self.t_first > 0.5 and t - self.t_lines < SEEN_S and self.place.main.quality > 0.35
        blind = not on and (t - self.t_on < TRUST_S or guess)
        if on:                                                                       # distance driven along the lane, for counting laps
            if self.s_old is not None:
                L = self.place.map.length
                self.way += (p.s - self.s_old + L / 2) % L - L / 2
            self.s_old = p.s
        a = self.place.main
        self.snap = (t, p.x, p.y, p.th, p.v, a.kappa, a.gains, on, self.n_lock, self.slow, blind, t - self.t_on < TRUST_S)

    @property
    def laps(self):
        return self.way / self.place.map.length

    # ---- commands
    def ahead(self, note, t):
        """Where the car will be when a command sent at time t begins to work; the commands already sent are still on their way."""
        t0, x, y, th, v, k, g = note[:7]
        for dt, bend, gas in self.place._plan(t0, t + self.place.delay):
            if gas <= 0x80:                                                          # let go: it rolls out
                v *= math.exp(-dt / 0.28)
            want = bend * (g[0] if bend > 0 else g[1]) + g[2]
            k += (want - k) * min(dt / place.LAG, 1.0)
            d = v * dt
            x, y, th = x + d * math.cos(th + 0.5 * k * d), y + d * math.sin(th + 0.5 * k * d), th + k * d
        return x, y, th, v

    def circle(self, t):
        if self.t_go is None:
            self.t_go = t
        k, s = divmod(t - self.t_go, WAIT_S + PUSH_S + ROLL_S)
        if k >= len(CIRCLES):
            return 0x80, 0x80, "TEST DONE"
        name, steer = CIRCLES[int(k)]
        return steer, 0x80 if s < WAIT_S else 0xA4 if s < WAIT_S + PUSH_S else 0x96, "TEST " + name

    def act(self, t):
        """The command for now: steering byte, throttle byte, word for the screen"""
        note = self.snap
        if not self.racing or note is None:
            return 0x80, 0x80, "STOP"
        if self.circles:
            steer, gas, word = self.circle(t)
        elif note[7] or note[10]:
            if note[8] != self.lock:
                self.lock, self.racer.i = note[8], None                              # (re)found: look for the nearest point of the whole line
            x, y, th, v = self.ahead(note, t)
            most = None if note[7] else max(20.0, 0.7 * note[4]) if note[11] else CREEP      # eyes lost it for a moment: slower
            wheel, gas = self.racer.step(x, y, th, v, t, note[6], note[4], most)
            steer, word = int(round(64 + 1.28 * wheel)), "RACE" if note[7] else "BLIND"
        else:
            steer, gas, word = note[9]
        if t - note[0] > OLD_S:
            gas = 0x80
        self.place.command(t, steer, gas)
        return steer, gas, word