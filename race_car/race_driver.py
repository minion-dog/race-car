"""The race driver. It knows no board: everything it knows about the road it saw itself, with the car's own camera, since the program was opened.

LEARN   the warm-up lap: lane.py builds the road from the dashes, way.py steers the best way through the piece that is known so far
FIND    the road is known, but not yet where the car is on it (it was put down somewhere), or the place is still being checked: slowly
RACE    lane.py has seen the road come round to its beginning: now the whole lap is known, faster, with the best way for the whole track
HOLD    no picture fits for a moment (a tight bend hides the line): on along the road as it is remembered
NO LINE nothing known ahead: slowly on, then stop

see() runs for every picture, act() about 30 times a second, also from another thread. They only share the finished note self.note."""
import math

import cv2
import numpy as np

import eyes
from lane import AHEAD, BEND, DELAY, GAS, KEEP_GAS, KEEP_V, LAG, SPEED, WHEEL, Lane, wrap
from seen import line_points
from turned import Turned
from way import STEP, Way, speeds

GEARS = [dict(name="slow", learn=(18.0, 21.0), race=(22.0, 30.0)),              # speed in tight bends, on straights (cm/s)
         dict(name="normal", learn=(18.0, 21.0), race=(28.0, 40.0)),
         dict(name="fast", learn=(18.0, 21.0), race=(33.0, 50.0)),
         dict(name="very fast", learn=(18.0, 21.0), race=(38.0, 60.0)),
         dict(name="all it can", learn=(18.0, 21.0), race=(44.0, 72.0))]
HALF = 6.6                                  # half a lane until the solid lines were measured (cm, as this camera sees them)
FAR = 52.0                                  # so far ahead the road is used (cm)
MORE, MORE_BEND = 7.0, 18.0                 # the last known bend goes on for so long past the last dash (cm); a tight one longer: it may be a U-turn
HOLD_S, BLIND_CM = 0.22, 26.0               # no dash fits for this long = HOLD; more than this driven without any = NO LINE
OLD_S = 0.30                                # no new picture for this long: throttle off
STOP_S = 4.0                                # NO LINE for this long: stop
CHECK_CM = 15.0                             # so far it drives slowly after it found its place on the known road, until the pictures have proved it

BYTES = np.arange(0x8A, 0xB5)
CALM = 6                                    # a smaller change of the steering byte is not sent: it only makes the front wheels tremble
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
        aim = goal + self.push * max(-12.0, min(12.0, goal - v))
        left = np.maximum(1 - (1 - np.interp(BYTES, KEEP_GAS, KEEP_V)) * min(turn, 1.2) ** 2, 0.12)
        gas = int(round(float(np.interp(max(aim, 5.0) / power, np.interp(BYTES, GAS, SPEED) * left, BYTES))))
        if v - goal > 6.0:                                                           # much too fast for what comes: let go, that brakes best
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
    def __init__(self, gear=3, memory=None, planner=None, more=MORE_BEND, push=0.8, learn=None, race=None, look_v=0.22, brake=80.0, outer=2.5, hug=0.04, room=(0.5, 2.5, 0.6), **price):
        """memory and planner are not used: nothing is stored for the next drive. learn, race: other speeds than the gear has, only for tests"""
        self.more, self.push, self.other, self.look_v, self.brake = more, push, dict(((k, q) for k, q in (("learn", learn), ("race", race)) if q)), look_v, brake
        self.outer, self.hug, self.room = outer, hug, room                           # first lap: cm to the outside of a tight bend, and how much it wants to be there; race: slower where little room is left
        self.price, self.turn_given = price, "look"                                  # turn_given: only a simulation without walls sets it
        self.set_gear(gear)
        self.flip, self.votes, self.running, self.circles = False, [0, 0], False, False
        self.marks, self.n_wait = [], 0
        self.forget()

    # ---- before the start
    def set_gear(self, n):
        self.track = None if n != getattr(self, "gear", n) else getattr(self, "track", None)       # other speeds: other best way
        self.gear = min(max(int(n), 1), len(GEARS))
        self.g = dict(GEARS[self.gear - 1], **self.other)

    def forget(self, road=True):
        """Ready for the next drive. road = False: the road it saw itself stays known, only where the car stands is open"""
        if road:
            self.lane, self.track = Lane(), None
        else:
            self.lane.restart()
        self.turned, self.throttle = Turned(), Throttle(self.push)
        self.note, self.t_way, self.t_first, self.t_none, self.goal, self.word = None, -9.0, None, None, 0.0, "STOP"
        self.bent, self.blind, self.k_now, self.t_go = 0.0, 0.0, None, None
        self.n_see, self.road, self.job, self.steer, self.sides = 0, None, None, 0x80, None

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
        self.forget(road=False)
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
            lane, lines = self.lane, line_points(found[1])
            lane.see(t, self.marks, lines, found[1], self.chains, turn)
            self.sides = lane.on_floor(np.asarray(lines, float)) if len(lines) >= 5 else None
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
            self.say(t, near, road, goal, known - (lane.at - road["at"]), "LEARN" if lane.track is None else "FIND")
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
        tight = np.clip((np.abs(bend) - 0.03) / 0.035, 0, 1) * np.sign(bend)         # nobody knows yet how the bend goes on: rather stay outside, from there also a tighter one can be driven
        aim = -self.outer * np.convolve(np.r_[[tight[0]] * 3, tight, [tight[-1]] * 3], np.ones(7) / 7, "valid")
        way = Way(bend, *self.half(n, s0), self.limits(), aim=aim, **dict(dict(middle=self.hug), **self.price))
        road = dict(x=x, y=y, th=th, k=k, s0=s0, way=way, ring=None, at=lane.at)
        X = self.ahead((t, lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        roll = way.roll(s - s0, side, a, max(ahead - (s - lane.at), 8.0), 4.0)
        g = np.arange(0.0, max(len(roll) * 4.0 - 2.0, 4.0), STEP)
        v = speeds(np.maximum(np.abs(np.interp(g, np.arange(len(roll)) * 4.0, roll[:, 2])), np.abs(np.interp(s - s0 + g, np.arange(n) * STEP + 1, bend))), slow, fast, 45.0, end=slow)
        most = math.sqrt(slow ** 2 + 2 * 45.0 * max(known - 8.0, 0.0))                # it must be able to slow down before the unknown
        goal = min(float(v[min(1, len(v) - 1)]), most)
        self.road = road, goal, known
        self.say(t, near, road, goal, known, "LEARN" if lane.track is None else "FIND")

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
        way = Way(bend, *self.half(n, 0.0, n * STEP / S), self.limits(), True, False, self.g["race"], **self.price)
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
        free = np.minimum(way.left - roll[:, 1], way.right + roll[:, 1])             # room between the middle of the car and the solid line
        free = np.min([np.roll(free, q) for q in range(-3, 4)], 0)
        pace = np.interp(free, self.room[:2], (self.room[2], 1.0))
        fast = speeds(np.convolve(np.r_[roll[-2:, 2], roll[:, 2], roll[:2, 2]], np.ones(3) / 3, "same")[2:-2], *self.g["race"], self.brake, closed=True, pace=pace)
        self.track = dict(x=x, y=y, th=th, k=k, s0=0.0, way=way, ring=S, scale=n * STEP / S, v=fast, side=roll[:, 1], at=mine)

    def race(self, t, near):
        road = self.track
        X = self.ahead((t, self.lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        i = int((s * road["scale"] + self.look_v * X[3]) / STEP) % len(road["v"])
        goal = float(road["v"][i])
        off = abs(side - road["side"][int(s * road["scale"] / STEP) % len(road["v"])])
        if off > 2.0:                                                                # beside the planned way: slower until it is back
            goal = max(min(goal, self.g["learn"][0]), goal * (1 - 0.15 * (off - 2.0)))
        word = "RACE"
        if self.lane.since < CHECK_CM or self.lane.since < 100 and self.lane.quality < 0.5:
            word, goal = "FIND", min(goal, self.g["learn"][1])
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
        if word == "NO LINE" and self.blind > BLIND_CM:                              # too far without a dash: what is remembered does not help any more
            road = None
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
            if abs(steer - self.steer) < CALM and 0 < steer < 255:
                steer = self.steer
            self.steer = steer
            self.goal = note[3]
            if self.t_none is None or t - self.t_none < STOP_S:
                gas = self.throttle.byte(self.goal, X[3], abs(wheel - 50) / 50, t, self.lane.car.power)
        elif self.t_first is not None and t - self.t_first > 0.6 and (self.t_none is None or t - self.t_none < STOP_S):      # no dashes: slowly on between the solid lines, then they show
            wheel = float(np.interp(-self.free_way(), -BEND, WHEEL))
            steer = self.steer = int(min(max(round(64 + 1.28 * wheel), 0), 255))
            gas = self.throttle.byte(10.0, note[1][3], 0.0, t, self.lane.car.power)
        self.word = word
        if t - note[0] > OLD_S:
            gas = 0x80
        self.lane.command(t, steer, gas)
        return steer, gas, word

    def free_way(self):
        """No dashes known: the bend that stays away from the solid lines for the longest"""
        if self.sides is None:
            return 0.0
        x, y = self.sides[0] + AHEAD, self.sides[1]
        ok = np.hypot(x, y) < 40
        x, y, d, best = x[ok], y[ok], np.arange(4.0, 30.0, 2.0), (0.0, 0.0)
        if len(x) < 5:
            return 0.0
        for k in np.linspace(-0.0701, 0.0549, 26):                                   # never exactly 0
            px, py = np.sin(k * d) / k, (1 - np.cos(k * d)) / k
            gap = np.hypot(px[:, None] - x[None], py[:, None] - y[None]).min(1)
            good = float((np.minimum(gap, 5.0) * np.cumprod(gap > 2.2)).sum()) - 20.0 * abs(k)
            if good > best[0]:
                best = good, float(k)
        return best[1]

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
                    laps=float(self.laps), gear=self.gear, known=lane.track is not None, map_dashes=n, state=self.word, gain_left=float(X[5]), gain_right=float(X[6]), power=float(self.lane.car.power))
