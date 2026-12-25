"""The race driver. It knows no board: everything it knows about the road it saw itself, with the car's own camera, since the last G.

LEARN   the first lap: lane.py builds the road from the dashes, way.py steers the best way through the piece that is known so far
RACE    lane.py has seen the road come round to its beginning: now the whole lap is known, faster, with the best way for the whole track
HOLD    no picture fits for a moment (a tight bend hides the line): on along the road as it is remembered
NO LINE nothing known ahead: slowly on, then stop

see() runs for every picture, act() about 30 times a second, also from another thread. They only share the finished note self.note."""
import math

import cv2
import numpy as np

import eyes
from lane import BEND, DELAY, GAS, LAG, SPEED, WHEEL, Lane, wrap
from seen import line_points
from turned import Turned
from way import STEP, Way, speeds

GEARS = [dict(name="calm", learn=(18.0, 21.0), race=(20.0, 25.0)),              # speed in tight bends, on straights (cm/s)
         dict(name="a bit faster", learn=(19.0, 23.0), race=(23.0, 30.0)),
         dict(name="fast", learn=(20.0, 25.0), race=(26.0, 35.0)),
         dict(name="very fast", learn=(21.0, 27.0), race=(29.0, 41.0)),
         dict(name="all it can", learn=(22.0, 29.0), race=(32.0, 48.0))]
HALF = 6.6                                  # half a lane until the solid lines were measured (cm, as this camera sees them)
FAR = 52.0                                  # so far ahead the road is used (cm)
MORE, MORE_BEND = 7.0, 18.0                 # the last known bend goes on for so long past the last dash (cm); a tight one longer: it may be a U-turn
HOLD_S, BLIND_CM = 0.22, 26.0               # no dash fits for this long = HOLD; more than this driven without any = NO LINE
OLD_S = 0.30                                # no new picture for this long: throttle off
STOP_S = 2.5                                # NO LINE for this long: stop

BYTES = np.arange(0x8A, 0xB5)
KICK, KICK_S, STAND_S = 0xA4, 0.28, 0.65    # to begin to roll the car needs a push; if it stands, push again, a bit harder

# the turning test (key T): four circles
CIRCLES = [("LEFT normal", 0x40), ("LEFT more", 0x00), ("RIGHT normal", 0xC0), ("RIGHT more", 0xFF)]
WAIT_S, PUSH_S, ROLL_S = 1.5, 0.3, 4.2      # stand (wheels turn), push, roll


class Throttle:
    """Holds a speed: table (power = how strong the car is just now), push to start"""

    def __init__(self, push=0.25):
        self.push = push
        self.t_kick, self.t_roll, self.kicks = None, None, 0

    def byte(self, goal, v, turn, t, power):
        aim = goal + self.push * max(-8.0, min(8.0, goal - v))
        left = 1 - (1 - np.interp(BYTES, [0x90, 0x95], [0.75, 1.05])) * min(turn, 1.0) ** 2
        gas = int(round(float(np.interp(max(aim, 5.0) / power, np.interp(BYTES, GAS, SPEED) * left, BYTES))))
        if v - goal > 8.0:                                                           # much too fast for what comes: let go, that brakes best
            gas = 0x80
        if v > 4.0:
            self.t_roll = t
        if self.t_kick is None or (t - self.t_kick > STAND_S and (self.t_roll is None or t - self.t_roll > STAND_S)):
            self.kicks = 0 if self.t_kick is None or (self.t_roll or -9.0) > self.t_kick else self.kicks + 1
            self.t_kick = t
        if t - self.t_kick < KICK_S and v < 0.8 * max(goal, 15.0):
            gas = max(gas, KICK + 4 * self.kicks)
        return min(max(gas, 0x80), 0xB4)


class RaceDriver:
    def __init__(self, gear=1, memory=None, planner=None, more=MORE_BEND, push=0.25, **price):
        """memory and planner are not used: nothing is stored for the next drive"""
        self.more, self.push = more, push
        self.price, self.turn_given = price, "look"                                  # turn_given: only a simulation without walls sets it
        self.set_gear(gear)
        self.flip, self.votes, self.running, self.circles = False, [0, 0], False, False
        self.marks, self.n_wait = [], 0
        self.forget()

    # ---- before the start
    def set_gear(self, n):
        self.gear = min(max(int(n), 1), len(GEARS))
        self.g = GEARS[self.gear - 1]

    def forget(self):
        self.lane, self.turned, self.throttle = Lane(), Turned(), Throttle(self.push)
        self.note, self.track, self.way, self.t_way, self.t_first, self.t_none, self.goal, self.word = None, None, None, -9.0, None, None, 0.0, "STOP"
        self.bent, self.blind, self.k_now, self.t_go = 0.0, 0.0, None, None
        self.n_see, self.road, self.job = 0, None, None

    def wait(self, img, t):
        """The car stands: is it black ink on a bright board or bright ink on a dark road?"""
        self.n_wait += 1
        flip = self.n_wait % 3 == 0
        ink, _ = eyes.dashes(255 - img if flip != self.flip else img)
        n = len([q for q in ink if q[4] < 0.72 and q[1] > eyes.HORIZON + 20])
        if flip:
            self.votes[1] = 0.7 * self.votes[1] + 0.3 * n
        else:
            self.votes[0] = 0.7 * self.votes[0] + 0.3 * n
            self.marks = [q for q in ink if q[4] < 0.75]
        if self.votes[1] > 3 and self.votes[1] > 2.5 * self.votes[0] + 1:
            self.flip, self.votes = not self.flip, [self.votes[1], self.votes[0]]
        self.turned.see(img)

    def start(self, circles=False):
        self.forget()
        self.circles, self.running = circles, True

    def stop(self):
        self.running = False

    # ---- pictures
    def chains(self):
        """The dashes in front as the eyes connect them, for both ways round"""
        out = []
        for eyes.CLOCKWISE in (True, False):
            q = eyes.middle_line(self.picture)
            if q:
                out.append([(c[2], c[3]) for c in q])
        return out

    def see(self, img, t):
        if self.circles:
            self.note = (t,)
            return
        turn = self.turned.see(img) if self.turn_given == "look" else self.turn_given
        img = 255 - img if self.flip else img
        found = eyes.dashes(img)
        self.picture = img
        look, eyes.dashes = eyes.dashes, lambda *_: (list(found[0]), found[1])       # chains() needs the same dashes: look only once
        try:
            self.marks = [q for q in found[0] if q[4] % 1 < 0.75]
            lane = self.lane
            lane.see(t, self.marks, line_points(found[1]), found[1], self.chains, turn)
        finally:
            eyes.dashes = look
        if turn is not None:
            self.bent += turn
        self.t_first = t if self.t_first is None else self.t_first
        if len(lane.p) < 3:
            self.note = (t, lane.X.copy(), None, None, "NO LINE")
            return
        self.n_see += 1
        if lane.ring is None:
            self.job = None
        elif self.track is None or self.track["at"] is not lane.track:               # the lap is closed: work the whole track out, a bit with every second picture
            if self.job is None:
                self.job, self.road = self.learn_track(), None
            if self.n_see % 2:
                for _ in range(16):
                    if next(self.job, self) is self:
                        self.job = None
                        break
        near = lane.t_near if lane.t_near is not None else t
        self.blind = 0.0 if near == t else self.blind + lane.X[3] * max(0.0, min(t - self.t_way, 0.2))
        self.t_way = t
        if lane.ring is not None and self.track is not None and self.track["at"] is lane.track:
            self.race(t, near)
        else:
            self.follow(t, near)

    def half(self, n, s0=0.0, scale=1.0):
        """Distance to the solid lines left and right, every STEP cm of road"""
        return self.lane.width(s0 + (np.arange(n) + 0.5) * STEP / scale, HALF)

    def limits(self):
        g = self.lane.X
        return 0.97 * BEND[0] * g[5], -0.97 * BEND[-1] * g[6]

    def follow(self, t, near):
        """The road known so far, from a little behind the car to the last dash"""
        lane = self.lane
        if self.road is not None and self.n_see % 2:                                 # the road of the last picture is still right, only the car went on
            road, goal, known = self.road
            self.say(t, near, road, goal, known - (lane.at - road["at"]), "LEARN")
            return
        found = lane.path(8.0, FAR + 8.0)
        if found is None:
            self.note = (t, lane.X.copy(), None, None, "NO LINE")
            return
        (x, y, th, k), known = found
        s0 = lane.at - 8.0
        m = np.convolve(k, np.ones(5) / 5, "same")
        i = min(max(int((8.0 + known) * 2), 0), len(m) - 3)
        last = abs(float(np.mean(m[max(0, i - 8):i + 1])))                           # how tight the road is where it is no longer known
        ahead = min(max(known + float(np.interp(last, [0.03, 0.07], [MORE, self.more])), 14.0), FAR)
        n = int((8.0 + ahead) / STEP)
        bend = m[2:2 + 4 * n].reshape(n, 4).mean(1) if len(m) >= 2 + 4 * n else np.interp(np.arange(n) * STEP + 1.0, np.arange(len(m)) * 0.5, m)
        slow, fast = self.g["learn"]
        way = Way(bend, *self.half(n, s0), self.limits(), **self.price)
        road = dict(x=x, y=y, th=th, k=k, s0=s0, way=way, ring=None, at=lane.at)
        X = self.ahead((t, lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        roll = way.roll(s - s0, side, a, max(ahead - (s - lane.at), 8.0), 4.0)
        g = np.arange(0.0, max(len(roll) * 4.0 - 2.0, 4.0), STEP)
        v = speeds(np.maximum(np.abs(np.interp(g, np.arange(len(roll)) * 4.0, roll[:, 2])), np.abs(np.interp(s - s0 + g, np.arange(n) * STEP + 1, bend))), slow, fast, 45.0, end=slow)
        most = math.sqrt(slow ** 2 + 2 * 45.0 * max(known - 8.0, 0.0))                # it must be able to slow down before the unknown
        goal = min(float(v[min(1, len(v) - 1)]), most)
        self.road = road, goal, known
        self.say(t, near, road, goal, known, "LEARN")

    def say(self, t, near, road, goal, known, word):
        """The note for act()"""
        if t - near > HOLD_S:
            word, goal = ("HOLD", min(goal, self.g["learn"][0])) if self.blind < BLIND_CM and known > -BLIND_CM else ("NO LINE", 10.0)
        self.note = (t, self.lane.X.copy(), road, goal, word)

    def learn_track(self):
        """The lap is closed: the best way and the speeds for the whole track, worked out in small steps"""
        lane, mine = self.lane, self.lane.track
        S = lane.ring
        n = int(round(S / STEP))
        at, lane.at = lane.at, 0.0
        (x, y, th, k), _ = lane.path(0.0, S)
        lane.at = at
        g = np.arange(len(k)) * 0.5
        bend = np.interp((np.arange(n) + 0.5) * S / n, g, np.convolve(k, np.ones(5) / 5, "same"))
        way = Way(bend, *self.half(n, 0.0, n * STEP / S), self.limits(), True, False, **self.price)
        yield from way.work()
        out, at = [], (0.0, 0.0, 0.0)
        for _ in range(0, 2 * n, 8):                                                 # drive it twice in thought, 16 cm at a time
            out.append(way.roll(*at, 8 * STEP))
            at = way.last
            for _ in range(4):
                yield
        roll = np.concatenate(out)[-n:]
        o = np.argsort(roll[:, 0] % (n * STEP))
        roll = roll[o]
        fast = speeds(np.convolve(np.r_[roll[-2:, 2], roll[:, 2], roll[:2, 2]], np.ones(3) / 3, "same")[2:-2], *self.g["race"], 60.0, closed=True)
        self.track = dict(x=x, y=y, th=th, k=k, s0=0.0, way=way, ring=S, scale=n * STEP / S, v=fast, side=roll[:, 1], at=mine)

    def race(self, t, near):
        road = self.track
        X = self.ahead((t, self.lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        i = int((s * road["scale"] + 0.12 * X[3]) / STEP) % len(road["v"])
        goal = float(road["v"][i])
        off = abs(side - road["side"][int(s * road["scale"] / STEP) % len(road["v"])])
        if off > 2.0:                                                                # beside the planned way: slower until it is back
            goal = max(min(goal, self.g["learn"][0]), goal * (1 - 0.15 * (off - 2.0)))
        word = "RACE"
        if t - near > HOLD_S:
            word, goal = ("HOLD", max(0.8 * goal, 15.0)) if self.blind < 2 * BLIND_CM else ("NO LINE", 10.0)
        self.note = (t, self.lane.X.copy(), road, goal, word)

    # ---- where the car will be
    def ahead(self, note, t):
        """x, y, direction, speed when a command that is sent at time t begins to work; the commands sent before are still on their way"""
        t0, X = note[0], note[1]
        x, y, th, v, k = X[:5]
        for dt, bend, gas in self.lane.car.plan(t0, t + DELAY + 0.5 * LAG):
            v = self.lane.car.push(v, bend, gas, dt)[0]
            k += (bend * (X[5] if bend > 0 else X[6]) + X[7] - k) * min(dt / LAG, 1.0)
            d = v * dt
            x, y, th = x + d * math.cos(th + 0.5 * k * d), y + d * math.sin(th + 0.5 * k * d), th + k * d
        return x, y, th, v

    def on(self, road, x, y, th):
        """cm along the road, cm left of its middle, direction against it"""
        X, Y, T = road["x"], road["y"], road["th"]
        d = (X - x) ** 2 + (Y - y) ** 2 + 40.0 * (1 - np.cos(T - th))
        if road["ring"]:
            g = np.abs((np.arange(len(X)) * 0.5 - self.lane.at + road["ring"] / 2) % road["ring"] - road["ring"] / 2)
            d = d + 9e9 * (g > 45)
        i = int(d.argmin())
        c, s = math.cos(T[i]), math.sin(T[i])
        return road["s0"] + 0.5 * i + c * (x - X[i]) + s * (y - Y[i]), -s * (x - X[i]) + c * (y - Y[i]), wrap(th - T[i])

    # ---- commands
    def act(self, t):
        """The command for now: steering byte, throttle byte, word for the screen"""
        note = self.note
        if not self.running or note is None:
            return 0x80, 0x80, "STOP"
        if self.circles:
            return self.circle(t)
        steer, gas, word = 0x80, 0x80, note[4]
        if word == "NO LINE":
            self.t_none = t if self.t_none is None else self.t_none
        else:
            self.t_none = None
        road = note[2]
        if road is not None:
            X = note[1]
            x, y, th, v = self.ahead(note, t)
            s, side, a = self.on(road, x, y, th)
            scale = road.get("scale", 1.0)
            k = road["way"].steer((s - road["s0"]) * scale, side, a, self.k_now)
            self.k_now = k
            cmd = (k - X[7]) / (X[5] if k > X[7] else X[6])
            wheel = float(np.interp(-cmd, -BEND, WHEEL))
            steer = int(min(max(round(64 + 1.28 * wheel), 0), 255))
            self.goal = note[3]
            if self.t_none is None or t - self.t_none < STOP_S:
                gas = self.throttle.byte(self.goal, X[3], abs(wheel - 50) / 50, t, self.lane.car.power)
        elif self.t_first is not None and 0.6 < t - self.t_first < STOP_S:            # no road seen from the beginning: roll a little, then the dashes show
            gas = self.throttle.byte(10.0, note[1][3], 0.0, t, self.lane.car.power)
        self.word = word
        if t - note[0] > OLD_S:
            gas = 0x80
        self.lane.command(t, steer, gas)
        return steer, gas, word

    def circle(self, t):
        self.t_go = t if self.t_go is None else self.t_go
        k, s = divmod(t - self.t_go, WAIT_S + PUSH_S + ROLL_S)
        if k >= len(CIRCLES):
            return 0x80, 0x80, "TEST DONE"
        name, steer = CIRCLES[int(k)]
        return steer, 0x80 if s < WAIT_S else 0xA4 if s < WAIT_S + PUSH_S else 0x96, "TEST " + name

    # ---- for the window and the log
    @property
    def laps(self):
        S = self.lane.track[2] if self.lane.track else None
        return max(self.lane.way / S, 0.0) if S else abs(self.bent) / (2 * math.pi)

    def seen_map(self):
        lane = self.lane
        if len(lane.p) < 3:
            return dict(mid=np.zeros((0, 2)), line=None, car=tuple(float(q) for q in lane.X[:3]), closed=False)
        if lane.ring is not None and self.track is not None:
            r = self.track
            i = np.minimum((np.arange(len(r["side"])) + 0.5) * STEP / r["scale"] * 2, len(r["x"]) - 1).astype(int)
            line = np.stack([r["x"][i] - np.sin(r["th"][i]) * r["side"], r["y"][i] + np.cos(r["th"][i]) * r["side"]], 1)
            return dict(mid=np.stack([r["x"], r["y"]], 1), line=line, car=tuple(float(q) for q in lane.X[:3]), closed=True)
        return dict(mid=lane.p.copy(), line=None, car=tuple(float(q) for q in lane.X[:3]), closed=False)

    @property
    def info(self):
        lane, X = self.lane, self.lane.X
        n = len(lane.p) // 3 if lane.ring is not None else len(lane.p)
        return dict(v=float(X[3]), along=float(lane.at), beside=float(getattr(lane, "off", 0.0)), angle=float(X[4]), quality=float(lane.quality), goal=float(self.goal), lost=int(lane.lost),
                    laps=float(self.laps), gear=self.gear, map_dashes=n, state=self.word, gain_left=float(X[5]), gain_right=float(X[6]), power=float(self.lane.car.power))
