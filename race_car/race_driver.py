"""The race driver. It knows no board: everything it knows about the road it saw itself, with the car's own camera, since the program was opened.

LEARN   the warm-up lap: lane.py builds the road from the dashes and the solid lines, way.py steers the best way through the piece that is known so far.
        When it has come round, survey.py and road.py work out the exact road from everything it saw in that lap. That happens once: from then on it only drives on it
FIND    the road is known, but not yet where the car is on it (it was put down somewhere), or the fastest path is still being worked out: slowly
RACE    the whole lap is known. line.py works out the path with the lowest lap time from what
        this car can do (bends, speeding up, slowing down gently); place.py keeps several possible places on the road at once and says where the car is
HOLD    no picture fits for a moment (a tight bend hides the line): on along the road as it is remembered
NO LINE nothing known ahead: slowly on, then stop
BACK    something threw the car off the road and forwards it does not come back (or it hangs on something): it is pulled back a little with the wheels turned the other way.
        In normal driving this never happens: the path that was worked out needs no reverse

The camera does not always sit in the same way: a push, and it looks 1 or 2 degrees higher, and every distance comes out a third too short. So in every warm-up lap the driver
first works out from the pictures how the camera is tilted today.

see() runs for every picture, act() about 30 times a second, also from another thread. They only share the finished note self.note."""
import copy
import math
from collections import deque

import cv2
import numpy as np

import eyes
import road
from core import Core
from line import GENTLY, MIDDLE, NEAR, OUT, Line
from lane import AHEAD, BEND, BRAKE_S, DOWN_S, GAS, GAS_LATER, KEEP_BEND, KEEP_V, LAG, LENS, PULL, SPEED, STEERS, TILTS, UP_S, WHEEL, WIDE_STEP, Lane, grip, wrap
from moved import Moved
from place import Place, Ring
from seen import line_points
from survey import Survey
from turned import Turned
from way import STEP, Way, speeds

GEARS = [dict(name="slow", learn=(18.0, 22.0), race=(22.0, 30.0)),              # speed in tight bends, on straights (cm/s): in the warm-up lap, in the race
         dict(name="normal", learn=(20.0, 27.0), race=(28.0, 40.0)),
         dict(name="fast", learn=(20.0, 27.0), race=(33.0, 50.0)),
         dict(name="very fast", learn=(22.0, 32.0), race=(38.0, 60.0)),
         dict(name="all it can", learn=(22.0, 32.0), race=(44.0, 72.0)),
         dict(name="flat out", learn=(22.0, 32.0), race=(50.0, 85.0))]
FIRST, TOP = 3, 5                           # automatic: the race begins in the first of these gears. After a clean lap one higher, after trouble one lower. Gear 6 only by hand: it wins little and comes too near to the lines
AGAIN_LAPS, NEVER, DOWN_GAP_S = 2, 2, 3.0   # a gear that made trouble is tried again after so many clean laps; trouble so often in the same gear: never again. One trouble is one gear: not two of them within so many seconds
CLEAN, TOO_NEAR, TOUCH_S = 0.8, 0.3, 0.7    # a lap was clean if the middle of the car always had so much room to the solid lines (cm); less than this is a touch (it knows its place to about 1 cm); the same touch lasts so long
CARE_CM, CARE_ROOM, CARE_SLOW, CARE_MOST = (36.0, 14.0), 1.0, 0.08, (2.5, 0.3)   # over a line: only this stretch (cm before and after the place) gets so much more room to that line (cm) and so much less speed (share); at most so much
LEARNS, LEARNS_MOST, LEARNS_AT = 0.5, 1.5, (-1, 12)                                # the mistake that comes back at the same place in every lap: so much of it is steered against in the next lap, at most so many cm; mean of these steps from here
TROUBLE_S, TWICE = 0.5, 2                   # it did not know its place for so long: trouble too, but only the second time in a gear (the first time it may be a gap in the road it learned, and that is filled now)
HALF = 6.6                                  # half a lane until the solid lines were measured (cm, as this camera sees them)
FAR = 52.0                                  # so far ahead the road is used (cm)
MORE, MORE_BEND = 7.0, 22.0                 # the last known bend goes on for so long past the last dash (cm); a tight one longer: it may be a U-turn
CAREFUL = 0.28                              # so much slower it goes in the warm-up through a bend that needs all of the steering for long: slower it turns more tightly, and it goes less far before the pictures correct it
HOLD_S, BLIND_CM = 0.22, 26.0               # no dash fits for this long = HOLD; more than this driven without any = NO LINE
OLD_S = 0.30                                # no new picture for this long: throttle off
GAP_S, LATE_S = 0.055, 0.037                # after a gap this long in the pictures the next one was taken so much earlier than it arrived
STOP_S, NEVER_S = 4.0, 2.5                  # NO LINE for this long: stop; sooner when it never saw a road
CHECK_CM = 15.0                             # so far it drives slowly after it found its place on the known road, until the pictures have proved it
GONE_S = 0.7                                # no road for so long in the warm-up lap: forget it and begin again
LOST_S = 0.8                                # the pictures do not fit the known road for this long: look for the place anew
SEEK_S, AGAIN_CM, STRIKES = 4.0, 8.0, 2     # not found after so long: begin the search again, or after so many cm on which no guess fits; so often a believed place was wrong: it is another road, learn it
OTHER, GAPS = 1.12, 25                      # the dashes lie so much further apart (or nearer) than on the known road: it is another road. That counts after so many dashes of this road
PROOFS = (10.0, 0.5, 0.95, 0.75), (16.0, 0.8, 0.85, 0.6)      # a found place is believed after so many cm with a bend of so many rad in it (on another road a straight looks the same), if this share of the dashes and solid lines lay where they must and this share of the known dashes was there
UNFIT, UNSURE_CM = 0.55, 40.0               # a smaller share of the dashes or lines, or not believed after so many cm: look for another place
SEARCH_CM = 75.0                            # on a known road the tilt of the camera is known as well: so much later than in the first warm-up lap it is worked out anew, if the place is still not found
TRIAL_CM, TRIAL_S = 60.0, 0.25              # it drives on the believed place, but the warm-up lap is kept until so many cm fitted; lost for so long before that: it was wrong, and the warm-up lap goes on as if nothing had been
TILT_CM, TILT_ERR, TILT_MIN = (25.0, 60.0, 130.0), 0.008, 0.004      # after so many cm it works out how the camera is tilted today, each time more exactly; less sure than this (rad): try again a bit later; so little does not matter
ROUND_N, LIKE = 10, 1.1                     # has it come round? It looks every so many pictures. The lap it worked out must look at least so much like a road (real ones 1.4 to 1.8)
LOOK_N = 2                                  # the other processor core has so many pictures of time to look for it
ROAD_N = 40                                 # the other processor core has so many pictures of time to work out the road (it takes about 1 s)

INK = 25.0                                  # a dash is darker than what is around it by at least so many of 255 steps
CALM, SOON_S = 0.006, 2.0                    # a change of the bend smaller than this (1/cm) is not sent: it only makes the front wheels tremble. Turning back so soon (s), before the pictures show anything of it, takes twice as much
SPARED, FULL = 0.97, 0.985                  # so much of the tightest bend the paths are planned with; who wants more than so much of that gets the wheels turned as far as they go
KICK, KICK_S, STAND_S = 0xA4, 0.28, 0.65    # to begin to roll the car needs a push; if it stands, push again, a bit harder
LOWER = 14.0                                # to get slower it takes the throttle of a speed at most this much lower (cm/s)

# backing up: never in normal driving, only when something threw the car off the road
OFF, OFF_N = 1.0, 3                         # its middle is so far beyond a solid line (cm), in so many pictures one after the other: it is off the road
RETURN, FURTHER = 24.0, 6.0                 # if steering brings it back on the road within so many cm forwards, and it does not get so much further away on the way: then it drives. Only otherwise it is pulled back
BACK_GAS, BACK_CM, BACK_S = 0x5C, (2.5, 14.0), 2.0      # throttle, at least and at most so many cm, at most so long
AGAIN_S, STUCK_S, STUCK_V = 1.0, 1.7, 6.0                 # not again right after it; the throttle is on for so long and the car does not move: it hangs on something
BACK_ERR = 0.5                              # while it rolls back the way is less sure (cm a picture)

# the turning test (key T): four circles
CIRCLES = [("LEFT normal", 0x40), ("LEFT more", 0x00), ("RIGHT normal", 0xC0), ("RIGHT more", 0xFF)]
WAIT_S, PUSH_S, ROLL_S = 1.5, 0.3, 4.2      # stand (wheels turn), push, roll


class Throttle:
    """Holds a speed without stuttering: the throttle that belongs to this speed in this bend (a tight bend costs the car half of its speed), a bit more or less when the car will be slower or faster than planned.
    To get slower it takes a weaker throttle, like a lower gear. It never cuts it on the road: that is braking, and the lost speed has to be won back."""

    def __init__(self, push=0.6):
        self.push, self.late, self.t = push, 0.0, None
        self.t_kick, self.t_roll, self.kicks = None, None, 0

    def byte(self, goal, v, car, bend, t, now, change=0.0):
        """v, bend = speed and bend of the car when this command begins to work, now = its speed at this moment; change = how quickly the plan wants to get faster or slower there (cm/s2)"""
        dt, self.t = 0.04 if self.t is None else min(max(t - self.t, 0.0), 0.2), t
        self.late += (goal - v - self.late) * min(dt / 0.06, 1.0)                    # the measured speed trembles a little, the throttle must not
        aim = goal + change * (UP_S if change > 0 else DOWN_S) + self.push * max(-LOWER / 2, min(12.0, self.late))
        aim = max(aim, goal - LOWER, 8.0)
        gas = int(round(float(np.interp(aim / (car.power * car.left(bend)), SPEED, GAS))))
        if now > 4.0:
            self.t_roll = t
        if self.t_kick is None or (t - self.t_kick > STAND_S and (self.t_roll is None or t - self.t_roll > STAND_S)):
            self.kicks = 0 if self.t_kick is None or (self.t_roll or -9.0) > self.t_kick else self.kicks + 1
            self.t_kick = t
        if t - self.t_kick < KICK_S and now < 0.8 * max(goal, 15.0):
            gas = max(gas, KICK + 4 * self.kicks)
        return min(max(gas, 0x80), 0xB4)


def slope(v):
    """Speed changes along a closed way with speeds v every STEP cm (cm/s2)"""
    a = (np.roll(v, -1) ** 2 - np.roll(v, 1) ** 2) / (4 * STEP)
    return np.convolve(np.r_[a[-1], a, a[0]], np.ones(3) / 3, "valid")


def come_round(V):
    return V.round(), V.report


def whole_road(lens, V, same):
    """In the other process: everything the car saw in its lap -> the exact road, and the pictures of it that place.py needs"""
    mine = list(LENS)
    try:
        LENS[:] = lens
        for _ in V.fit(same):
            pass
        LENS[4] = min(max(LENS[4] + float(V.f[2]), TILTS[0]), TILTS[1])
        for _ in road.lay(V, same):
            pass
        r, ring = V.road, None
        if r is not None and V.like >= LIKE:
            n = int(round(r["S"] / STEP))
            c = ((np.arange(n) + 0.5) * r["S"] / n / WIDE_STEP).astype(int)
            ring = Ring(r["q"], r["size"], r["S"], r["z"], *(np.where(w[c, 1] > 1.0, w[c, 0], np.nan) for w in r["wide"]), r["ghost"])
        return dict(up=float(V.f[2]), road=r, like=V.like, ring=ring, end=tuple(V.P[-1]), t=V.t[-1])
    finally:
        LENS[:] = mine


class RaceDriver:
    def __init__(self, gear=FIRST, memory=None, planner=None, more=MORE_BEND, push=0.8, learn=None, race=None, outer=2.5, hug=0.1, auto=False, top=TOP, core=None, **price):
        """auto: it changes the gear by itself. memory and planner are not used: nothing is stored for the next drive. learn, race: other speeds than the gear has, only for tests"""
        self.auto, self.top, self.plans, self.leg = auto, top, {}, None                         # the ways worked out for the gears; how this lap went so far
        self.more, self.push, self.other = more, push, dict(((k, q) for k, q in (("learn", learn), ("race", race)) if q))
        self.outer, self.hug = outer, hug                                            # first lap: cm to the outside of a tight bend, and how much it wants to be there
        self.price, self.turn_given = price, "look"                                  # turn_given: only a simulation without walls sets it
        self.set_gear(gear)
        self.core = Core(core)                                                       # core: the pipe to the process that does the long calculations
        self.flip, self.rows, self.running, self.circles = False, [0.0, 0.0], False, False      # rows: how long the row of dashes is in the picture as it is, and turned round (bright for dark)
        self.marks, self.n_wait = [], 0
        self.forget()

    # ---- before the start
    def set_gear(self, n):
        self.track = None if n != getattr(self, "gear", n) else getattr(self, "track", None)       # other speeds: other best way
        self.gear = min(max(int(n), 1), len(GEARS))
        self.g = dict(GEARS[self.gear - 1], **self.other)

    def automatic(self, on=True):
        """on: it finds the fastest gear for this road by itself"""
        if on and not self.auto:
            self.set_gear(FIRST)
            self.bad, self.lost_in = {}, {}
        self.auto = on

    def forget(self, road=True):
        """Ready for the next drive. road = False: the road it saw itself stays known, only where the car stands is open"""
        self.t_touch = -9.0
        if road:
            self.care, self.redo = None, False                                       # the stretches that need more room and less speed; the way for this gear is worked out again with them
        elif self.care is not None:
            self.care["last"] = None                                                 # the lessons belong to the road and stay with it; only the car stands somewhere else now
        self.leg, self.more_job, self.down, self.t_down, self.clean = None, None, False, -9.0, 0      # going one gear down as soon as its way is ready; when the last trouble was; clean laps since then
        if road:
            self.plans, self.bad, self.lost_in = {}, {}, {}                          # for every gear: how often there was trouble; how often it did not know its place
            if self.auto:
                self.set_gear(FIRST)
            self.lane, self.track, self.known, self.gap = Lane(), None, (None, None), None      # known: the closed road as place.py uses it; how far its dashes lay apart when it was learned
        else:
            self.lane.restart()
        self.turned, self.moved, self.throttle = Turned(), Moved(), Throttle(self.push)
        self.note, self.t_way, self.t_first, self.t_none, self.goal, self.word = None, -9.0, None, None, 0.0, "STOP"
        self.bent, self.blind, self.k_now, self.t_go = 0.0, 0.0, None, None
        self.n_see, self.road, self.job, self.steer, self.sides = 0, None, None, 0x80, None
        self.place, self.t_lost, self.walls, self.t_pic, self.t_seen, self.t_gone = None, None, None, None, None, None
        self.turns = deque(maxlen=1500)
        self.last_turn = -9.0, 0.0                                                    # when the last change of the steering was sent, and to which side
        self.look, self.t_look, self.strikes, self.trial = None, 0.0, 0, None        # the search for the place on the whole known road; the pictures since a found place is believed, until it is certain
        self.back, self.t_back, self.t_move, self.backs, self.n_off = None, -9.0, None, 0, 0     # backing up now; when it ended; when the car moved last; how often; off the road in so many pictures
        self.n_tilt, self.tilts = 0, []                                              # how often it worked out the tilt of the camera in this drive, and what came out
        self.new_survey()

    def new_survey(self):
        """The lap that will show the whole road begins here"""
        self.survey, self.closing, self.film, self.n_new, self.asked = Survey(), None, None, 0, False

    def wait(self, img, t):
        """The car stands: is it black ink on a bright board or bright ink on a dark road? The right one shows a row of dashes"""
        self.n_wait += 1
        flip = self.n_wait % 3 == 0
        look = 255 - img if flip != self.flip else img
        if not flip:
            ink, walls = eyes.dashes(look)
            self.marks, self.walls = [q for q in ink if q[4] < 0.75], walls
        if self.n_wait % 6 in (0, 1):
            row = []
            for eyes.CLOCKWISE in (True, False):
                row = max(row, eyes.middle_line(look) or [], key=len)
            if flip and row:                                                         # real ink stands out from what is around it; the gaps between dark dashes do not
                grey = look.mean(2).astype(np.float32)
                far = cv2.blur(grey, (41, 41)) - grey
                row = row if np.median([far[min(max(int(q[3]), 0), 359), min(max(int(q[2]), 0), 639)] for q in row]) > INK else []
            self.rows[flip] = 0.7 * self.rows[flip] + 0.3 * len(row)
            if self.rows[1] > 2.5 and self.rows[1] > 2 * self.rows[0] + 1:
                self.flip, self.rows = not self.flip, self.rows[::-1]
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

    def taken(self, t):
        """When was this picture taken? The camera takes 30 pictures a second and leaves out every 6th, and the first one after that comes LATE_S too late: the gaps are 71, 31, 29, 39, 30 ms,
        the car drives for 33, 67, 33, 33, 33 ms. Trusting the arrival is a mistake of almost 2 cm at 50 cm/s, five times a second"""
        gap, self.t_pic = 0.0 if self.t_pic is None else t - self.t_pic, t
        return t - LATE_S if gap > GAP_S else t

    def see(self, img, t):
        if self.circles:
            self.note = (t,)
            return
        before, t, X = self.t_seen, self.taken(t), self.lane.X
        self.t_seen = t
        dt = 0.0 if before is None else t - before
        turn = self.turned.see(img) if self.turn_given == "look" else self.turn_given
        img = 255 - img if self.flip else img
        way = self.moved.see(img, float(X[4] * X[3]) * dt if turn is None else turn, dt, float(X[3]), X[3] < 6.0 or self.lane.car.back(t))
        found = eyes.dashes(img)
        self.picture = img
        look, eyes.dashes = eyes.dashes, lambda *_: (list(found[0]), found[1])       # chains() needs the same dashes: look only once
        try:
            self.marks, self.walls = [q for q in found[0] if q[4] % 1 < 0.75], found[1]
            self.think(t, line_points(found[1]), turn, self.chains, way)
        finally:
            eyes.dashes = look

    def think(self, t, lines, turn, chains, way=None):
        """What the picture says about the road and the place of the car, and what follows from it for act()"""
        lane = self.lane
        self.turns.append((t, turn, float(lane.X[3])))
        if self.place is not None:
            self.known_road(t, lines, turn, way)
        else:
            track, lane.track = lane.track, None                                     # lane.py must not lay the known road over what it sees here: this may be another road, and seek() wants a proof first
            lane.see(t, self.marks, lines, self.walls, chains, turn, way)
            lane.track = track
            self.learn_road(t, lines, turn, way)
            if self.place is None and lane.track is not None and self.strikes < STRIKES and self.like_known():
                self.seek(t, lines, turn, way)
        self.sides = lane.on_floor(np.asarray(lines, float)) if len(lines) >= 5 else None
        if turn is not None:
            self.bent += turn
        self.t_first = t if self.t_first is None else self.t_first
        none = self.note is not None and self.note[4] == "NO LINE" and len(lane.p) >= 3
        self.t_gone = (t if self.t_gone is None else self.t_gone) if none else None
        if self.t_gone is not None and t - self.t_gone > GONE_S and lane.ring is None:   # off the road or carried away in the warm-up: what it made up there must not stay in the map
            lane.fresh()
            self.new_survey()
            lane.lost, lane.t_near, self.t_gone = lane.lost + 1, None, None
        if len(lane.p) < 3:
            self.note = (t, lane.X.copy(), None, None, "NO LINE")
            return
        self.n_see += 1
        if lane.ring is None:
            self.job = None
        elif self.track is None or self.track["at"] is not lane.track:               # the lap is closed: work the whole track out, a bit with every second picture
            if self.job is None:
                self.job, self.road = self.learn_track(), None
            for _ in range(2):
                if next(self.job, self) is self:
                    self.job = None
                    break
        near = max(lane.t_near, lane.t_line or lane.t_near) if lane.t_near is not None else t
        self.blind = 0.0 if near == t else self.blind + lane.X[3] * max(0.0, min(t - self.t_way, 0.2))
        self.t_way = t
        if lane.ring is not None and self.track is not None and self.track["at"] is lane.track:
            self.race(t, near)
            if self.auto:
                self.shift(t)
        else:
            self.follow(t, near)
        self.rescue(t)

    # ---- off the road
    def beyond(self, road, x, y, th, length):
        """Forward from here with the best steering: how far is the middle of the car beyond a solid line (cm, minus = on the road) every STEP cm, and beyond which one at the beginning (+1 = left)"""
        way, scale, out, first = road.get("again", road["way"]), road.get("scale", 1.0), [], 1
        for i in range(max(int(length / STEP), 1)):
            s, side, a = self.on(road, x, y, th)
            at, mid = (s - road["s0"]) * scale, side + MIDDLE * math.sin(a)
            j = int(at / STEP)
            j = j % len(way.left) if road["ring"] else min(max(j, 0), len(way.left) - 1)
            left, right = mid - float(way.left[j]), -mid - float(way.right[j])
            first = first if i else 1 if left > right else -1
            out.append(max(left, right))
            k = way.steer(at / STEP, x, y, th) if isinstance(way, Line) else way.steer(at, side, a)
            x, y, th = x + STEP * math.cos(th + 0.5 * k * STEP), y + STEP * math.sin(th + 0.5 * k * STEP), th + k * STEP
        return np.array(out), first

    def rescue(self, t):
        """Is the car off the road, and forwards it does not come back? Then it is pulled back. And while it rolls back: does it come back forwards now?"""
        note, b, road = self.note, self.back, self.note[2]
        if self.t_move is None or abs(self.lane.X[3]) > STUCK_V or abs(self.lane.car.cmd[-1][2] - 0x80) <= 8:
            self.t_move = t
        if b is not None and t - b["t"] > BACK_S:
            b = self.back = self.go_on(t)
        if road is None:
            self.n_off = 0
            return
        x, y, th, v = self.ahead(note, t)
        if b is None:
            if t - self.t_back < AGAIN_S:
                return
            if t - self.t_move > STUCK_S:
                self.back = dict(t=t, turn=1 if (self.k_now or 0.0) > 0 else -1, at=None, stuck=True)
            else:
                sure = self.lane.quality > 0.4 and note[4] in ("LEARN", "FIND", "RACE") and (self.place is None or not self.place.lost)
                out, side = self.beyond(road, *note[1][:3], STEP)
                self.n_off = self.n_off + 1 if sure and out[0] > OFF else 0
                if self.n_off >= OFF_N:
                    way, _ = self.beyond(road, x, y, th, RETURN)
                    if way.min() > 0.0 or way.max() > out[0] + FURTHER:
                        self.back = dict(t=t, turn=-side, at=None, stuck=False)
            if self.back is not None:
                self.backs, self.n_off = self.backs + 1, 0
        elif b["at"] is not None:
            roll = v * BRAKE_S                                                       # so far it still rolls when the throttle turns round
            gone = math.hypot(x - b["at"][0], y - b["at"][1]) - roll
            here, behind = (self.beyond(road, x + d * math.cos(th), y + d * math.sin(th), th, STEP)[0][0] for d in (roll, roll - 1.5))      # where it will stand when it goes forward now, and a little further back
            way, _ = self.beyond(road, x + roll * math.cos(th), y + roll * math.sin(th), th, RETURN)
            fine = b["stuck"] or way.min() < -0.5 and way.max() < here + 1.0
            if gone > BACK_CM[1] or gone > (BACK_CM[1] / 2 if b["stuck"] else BACK_CM[0]) and fine or gone > 1.0 and here < 0.0 and behind > max(here, -0.8):       # and it must not leave the road backwards
                self.back = self.go_on(t)

    def go_on(self, t):
        """The end of backing up: forward again, with a push"""
        self.t_back, self.t_move, self.k_now, self.throttle = t, t, None, Throttle(self.push)

    # ---- the warm-up lap: learned once, from everything in it together
    def learn_road(self, t, lines, turn, way):
        """survey.py keeps what is seen and driven. When the car has come round, the whole road is worked out from it, a bit with every picture, while the car drives on"""
        lane, V = self.lane, self.survey
        if self.closing is None:
            V.add(t, lane.car.gone, lane.car.bent, self.marks, lines, turn is not None, self.doubt(t), self.in_front())
            self.n_new += 1
            if self.asked:                                                           # the other processor core looks whether the car has come round
                answer = self.core.answer()
                if answer is None:
                    return
                self.asked, (same, V.report) = False, answer[0] or (None, None)
            elif self.n_new % ROUND_N:
                return
            elif V.far_enough():
                self.asked = True
                self.core.ask(LOOK_N, come_round, V.light())
                return
            else:
                same = None
            if same is None:
                known = lane.track is not None and self.strikes < STRIKES and self.like_known()
                if self.n_tilt < len(TILT_CM) and V.gone > TILT_CM[self.n_tilt] + SEARCH_CM * known:
                    self.film, self.closing = deque(), self.learn_tilt()
                return
            car = copy.copy(lane.car)                                                # the car as it is now: from here its way is gone through again on the new road
            car.X, car.P, car.unsure = lane.X.copy(), car.P.copy(), car.unsure.copy()
            self.film, self.closing, self.strikes = deque(), self.close_lap(same, car), STRIKES      # it has come round: no more search, this road is known in a moment
        else:
            self.film.append((t, self.marks, lines, turn, way, lane.car.gone, lane.car.bent, self.doubt(t), self.in_front()))
        if next(self.closing, self) is self:
            self.closing = None

    def doubt(self, t):
        """How unsure is the way of this picture (cm)? While the car is pulled back the wheels slip and it nods"""
        return BACK_ERR if self.lane.car.back(t) else 0.0

    def in_front(self):
        """The middle of the road just in front of the car, as it is believed now: cm ahead of the rear axle + 1j cm left, every 2 cm"""
        if self.road is None or self.road[0]["ring"] or self.blind > 3.0 or self.lane.quality < 0.4:
            return ()
        road, _, known, _ = self.road
        i = int((self.lane.at - road["s0"]) * 2)
        j = np.arange(max(i, 0), min(i + 2 * int(min(known - (self.lane.at - road["at"]), 13.0)), len(road["x"])), 4)
        a, b = self.lane.to_car((road["x"][j], road["y"][j]))
        return a + 1j * b

    def learn_tilt(self):
        """How is the camera tilted today? If it is not as believed, everything seen until now goes through the right lens once more, and the car drives on with that"""
        V = self.survey
        for i, _ in enumerate(V.tilt()):
            if i % 3 == 2:
                yield
        up, err, scale = V.up
        changed = 0
        if err < TILT_ERR:
            self.n_tilt += 1
            if abs(up) > max(2.0 * err, TILT_MIN):
                changed = len(self.film)                                             # the way in these pictures was still read with the wrong tilt
                power = self.lane.car.power
                self.tilted(up, scale)
                self.lane.car.power = min(max(power * scale, min(power, 1.0)), max(power, 1.0))      # how fast it is was known in true cm before this drive, only what it learned since was measured with the wrong lens: back towards 1, never past it
                self.survey = W = Survey(min(max(V.gap * scale, 3.0), 9.0))
                yield
                yield from V.again_through(W, scale)
        self.tilts.append((V.t[-1], up, err, scale, bool(changed)))
        yield from self.catch_up(changed, scale)

    def tilted(self, up, scale=1.0):
        """The camera looks up more than was believed (rad)"""
        self.lane.tilted(up, scale)
        self.turns = deque(((t, turn, v * scale) for t, turn, v in self.turns), 1500)
        self.moved, self.road, self.look = Moved(), None, None

    def catch_up(self, changed=0, scale=1.0):
        """What was seen while something else was worked out goes into the survey"""
        k = 0
        while self.film:
            t, marks, lines, turn, way, gone, bent, err, middle = self.film.popleft()
            self.survey.add(t, gone * (scale if k < changed else 1.0), bent, marks, lines, turn is not None, err, () if k < changed else middle)
            k += 1
            if k % 4 == 3:
                yield

    def close_lap(self, same, car):
        """Work out the road and the place of the car on it"""
        lane, V, answer = self.lane, self.survey, None
        self.core.ask(ROAD_N, whole_road, list(LENS), V, same)
        while answer is None:
            yield
            answer = self.core.answer()
        q = answer[0]
        if q is None or q["ring"] is None:                                           # that is no road: go on with the lap
            yield from self.catch_up()
            return
        self.tilted(q["up"])                                                         # a whole lap says it best
        r, ring, V.road, V.like = q["road"], q["ring"], q["road"], q["like"]
        p = Place(ring, (*q["end"], car.X[3], *car.X[5:8], 1.0), q["t"], car=car)
        while True:                                                                  # what was seen since the lap was closed, on the new road
            for _ in range(min(4, len(self.film))):
                p.see(*self.film.popleft()[:5])
            if not self.film:
                break
            yield
        lane.know(r)
        lane.X[:], lane.at, lane.off, lane.quality, lane.t_near = p.X, p.at, p.off, p.quality, p.t
        p.car, p.cmd = lane.car, lane.car.cmd
        self.known, self.gap, self.strikes, self.trial = (lane.track, ring), V.gap, 0, None
        self.plans, self.bad, self.lost_in, self.leg, self.more_job, self.down, self.clean = {}, {}, {}, None, None, False, 0      # another road, or the same one learned anew: what went wrong before says nothing about it
        if self.auto:
            self.set_gear(FIRST)
        self.place, self.t_lost, self.look, self.road, self.job = p, None, None, None, None
    def start_here(self):
        X = self.lane.X
        return (*X[:4], *X[5:8], 4.0)

    def known_road(self, t, lines, turn, way=None):
        """The road is known: place.py weighs all possible places on it and says where the car is"""
        lane, p = self.lane, self.place
        p.see(t, self.marks, lines, turn, way)
        S = lane.ring
        d = (p.at - lane.at + S / 2) % S - S / 2
        lane.at, lane.off, lane.quality, lane.seen = p.at % S, p.off, p.quality, len(self.marks)
        lane.way, lane.since = lane.way + d, lane.since + d
        lane.car.X[:], lane.car.t = p.X, t
        if self.trial is not None and self.on_trial(t, lines, turn, way):
            return
        if not p.lost:
            lane.t_near, self.t_lost = t, None
        elif self.t_lost is None:
            self.t_lost = t
        elif t - self.t_lost > LOST_S:                                               # a hand moved the car, or this is another board: learn what lies ahead, and look for the place again
            self.strikes = self.strikes + 1 if lane.since < 0.4 * S else 0
            lane.fresh()
            lane.lost, lane.t_near, self.place, self.t_lost, self.road = lane.lost + 1, t, None, None, None
            self.new_survey()

    def on_trial(self, t, lines, turn, way):
        """The found place is believed and driven on. Until it is certain the pictures are kept: if it was wrong, the survey of the warm-up lap goes on with them and nothing is lost"""
        lane, p, film = self.lane, self.place, self.trial
        film.append((t, self.marks, lines, turn, way, lane.car.gone, lane.car.bent, self.doubt(t), ()))
        cm = p.test[0]
        self.t_lost = None if not p.lost else t if self.t_lost is None else self.t_lost
        if cm > TRIAL_CM and not p.lost:
            self.trial = None
        elif self.t_lost is not None and t - self.t_lost > TRIAL_S or self.unfit(p):
            lane.fresh()
            lane.lost, lane.t_near, self.strikes = lane.lost + 1, t, self.strikes + 1
            self.place, self.t_lost, self.road, self.look, self.trial = None, None, None, None, None
            if self.closing is not None:
                self.film.extend(film)
            else:
                for q in film:
                    self.survey.add(q[0], q[5], q[6], q[1], q[2], q[3] is not None, q[7], q[8])
            return True

    def like_known(self):
        """Do the dashes lie as far apart as on the known road? A board is drawn by hand: on a short piece they often do not"""
        V = self.survey
        return (V.N >= 3).sum() < GAPS or 1 / OTHER < V.gap / self.gap < OTHER

    @staticmethod
    def unfit(p):
        """Do enough dashes, or points of solid lines, or missing dashes, speak against the found place?"""
        _, a, b, c, d, e, f = p.test
        return b > 12.0 and a < UNFIT * (a + b) or d > 40.0 and c < UNFIT * (c + d) or f > 40.0 and e < 0.3 * (e + f)

    def proven(self, p):
        """Is the found place right? True, False (it was wrong) or None (not known yet). Every wrongly believed one before makes it stricter"""
        cm, a, b, c, d, e, f = p.test
        dash, line, seen, hard = a / max(a + b, 1e-6), c / max(c + d, 1e-6), e / max(e + f, 1e-6), 1.0 + self.strikes
        if p.lost or self.unfit(p) or cm > UNSURE_CM * hard:
            return False
        if p.share < 0.8:
            return None
        for far, bend, most, there in PROOFS:                                        # the better everything fits, the sooner it is believed
            if cm > far * hard and p.bend(p.way, 25.0) > bend * hard and min(dash, line if c + d > 30.0 else 1.0, p.quality) > most and seen >= there:
                return True

    def seek(self, t, lines, turn, way):
        """The road is known, but not where the car is on it: many guesses all over the road, until only one place fits what the car sees on its way. The chain and the survey of the warm-up lap go on
        meanwhile: if this is another road, nothing is lost"""
        lane, p = self.lane, self.look
        if p is None or not p.found and (t - self.t_look > SEEK_S or p.way > AGAIN_CM and p.quality < 0.4):      # or none of the guesses fits what it sees: the right place was not among them
            if self.road is None or len(lane.p) < 3 or lane.quality < 0.3:           # first it has to see a road at all
                return
            car = copy.copy(lane.car)
            car.X, car.P = lane.X.copy(), lane.car.P.copy()
            p = self.look = Place(self.known[1], None, t, car=car, like=self.on(self.road[0], *lane.X[:3])[1:])
            p.X[3:], self.t_look = lane.X[3:], t
        p.car.cmd = lane.car.cmd
        p.see(t, self.marks, lines, turn, way)
        right = self.proven(p) if p.found else None
        if right is False:
            self.look = None
        elif right:
            lane.X[:], p.car, lane.at = p.X, lane.car, p.at
            lane.lay(*lane.track)
            lane.since = CHECK_CM                                                    # it has stood the test already
            lane.found, self.place, self.t_lost, self.look, self.trial = True, p, None, None, []
            p.test[:] = 0.0
            if lane.track_wide is not None:
                lane.wide = lane.track_wide.copy()

    def half(self, n, s0=0.0, scale=1.0):
        """Distance to the solid lines left and right, every STEP cm of road"""
        return self.lane.width(s0 + (np.arange(n) + 0.5) * STEP / scale, HALF)

    def limits(self):
        T = self.turning(20.0)
        return SPARED * float(T[0]), -SPARED * float(T[-1])

    def turning(self, v):
        """How sharply this car turns today at every place of the wheels (1/cm) at speed v"""
        X = self.lane.X
        return np.minimum.accumulate((BEND * np.where(BEND > 0, X[5], X[6]) + X[7] * PULL) * grip(v))

    def follow(self, t, near):
        """The road known so far, from a little behind the car to the last dash"""
        lane = self.lane
        if self.road is not None and self.n_see % 2:                                 # the road of the last picture is still right, only the car went on
            road, goal, known, change = self.road
            self.say(t, near, road, goal, known - (lane.at - road["at"]), "LEARN" if lane.track is None else "FIND", change)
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
        full = 4.0 * int((np.where(roll[:, 2] > 0, roll[:, 2] / way.kl, -roll[:, 2] / way.kr)[:8] > 0.93).sum())      # cm with the wheels turned as far as they go, of the next 32
        slow *= 1 - CAREFUL * min(max((full - 4.0) / 8.0, 0.0), 1.0)
        g = np.arange(0.0, max(len(roll) * 4.0 - 2.0, 4.0), STEP)
        v = speeds(np.maximum(np.abs(np.interp(g, np.arange(len(roll)) * 4.0, roll[:, 2])), np.abs(np.interp(s - s0 + g, np.arange(n) * STEP + 1, bend))), slow, fast, 45.0, end=slow)
        most = math.sqrt(slow ** 2 + 2 * 45.0 * max(known - 8.0, 0.0))                # it must be able to slow down before the unknown
        goal, change = float(v[0]), float(v[min(2, len(v) - 1)] ** 2 - v[0] ** 2) / (4 * STEP)
        if most < goal:
            goal, change = most, 0.0
        self.road = road, goal, known, change
        self.say(t, near, road, goal, known, "LEARN" if lane.track is None else "FIND", change)

    def say(self, t, near, road, goal, known, word, change=0.0):
        """The note for act()"""
        if t - near > HOLD_S:
            word, goal, change = ("HOLD", min(goal, self.g["learn"][0]), 0.0) if self.blind < BLIND_CM and known > -BLIND_CM else ("NO LINE", 10.0, 0.0)
        self.note = (t, self.lane.X.copy(), road, goal, word, change)

    def learn_track(self):
        """The lap is closed: how quickly does the car answer today, and the best way for this gear"""
        yield from self.learn_delay()
        yield from self.best_way(self.gear, self.g)
        self.track = self.plans[self.gear]

    def best_way(self, gear, g):
        """The path with the lowest lap time for the whole track and the speed at every place of it, worked out in small steps"""
        lane, mine, speed = self.lane, self.lane.track, g["race"]
        S = lane.ring
        at, lane.at = lane.at, 0.0
        (x, y, th, k), _ = lane.path(0.0, S)
        lane.at = at
        g, m = np.arange(len(k)) * 0.5, 5 * round(S / 10)                            # m steps of about 2 cm
        at = np.arange(m) * S / m
        head = np.angle(np.interp(at, g, np.cos(th)) + 1j * np.interp(at, g, np.sin(th)))
        if self.care is None or self.care["at"] is not mine or len(self.care["slow"]) != m:
            self.care = dict(at=mine, room=np.zeros((2, m)), slow=np.zeros(m), aside=np.zeros(m), last=None)
        wide = np.array(lane.width(at, HALF), float)
        way = Line(np.interp(at, g, x), np.interp(at, g, y), head, *np.maximum(wide - self.care["room"], np.minimum(wide, NEAR + 0.5)), self.limits(), speed[1], 0.07 * speed[0] ** 2,
                   **dict(dict(strong=0.95 * SPEED[-1] * lane.car.power, up=UP_S, keep=(KEEP_BEND, 1 - (1 - KEEP_V) * lane.car.rub)), **self.price))
        yield from way.work()
        hard = way.out > OUT                                                         # here the car has to back up in every gear: that says nothing about the speed
        hard = np.array([hard[np.arange(i - 8, i + 9) % m].any() for i in range(m)])
        v = self.careful(way)
        self.plans[gear] = dict(x=x, y=y, th=th, k=k, s0=0.0, way=way, again=copy.copy(way), ring=S, scale=m * STEP / S, v=v, change=slope(v), side=way.side, at=mine, time=way.time, hard=hard, wide=wide)

    def careful(self, way):
        """The speeds of the way, lower where the car was over a line, and coming down to that gently"""
        v = way.v * (1 - self.care["slow"])
        for i in range(2 * len(v) - 1, -1, -1):
            i %= len(v)
            v[i] = min(v[i], math.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * GENTLY * STEP))
        return v

    def touched(self, i, side):
        """The middle of the car was over a line at step i of the lap (side 0: left, 1: right): more room to that line and a bit less speed there from now on, the rest of the lap stays as fast as it is"""
        road, care = self.track, self.care
        m = len(care["slow"])
        d = ((np.arange(m) - i + m // 2) % m - m // 2) * STEP / road["scale"]
        hill = np.clip(1.5 * (1 - np.where(d < 0, -d / CARE_CM[0], d / CARE_CM[1])), 0, 1)
        care["room"][side] = np.minimum(care["room"][side] + CARE_ROOM * hill, CARE_MOST[0])
        care["slow"] = np.minimum(care["slow"] + CARE_SLOW * hill, CARE_MOST[1])
        road["v"] = self.careful(road["way"])
        road["change"] = slope(road["v"])
        self.plans, self.more_job, self.redo = {}, None, True                        # every way has to be worked out again; until then it goes on with this one, slower here

    def shift(self, t):
        """The automatic gear. The way for the next gear is worked out while it drives, a bit with every picture"""
        lane, road = self.lane, self.track
        self.plans = {g: q for g, q in self.plans.items() if q["at"] is lane.track}
        if self.leg is None or self.leg["road"] is not road:
            self.leg = dict(road=road, way=lane.way, least=9.0, t=None)
        leg = self.leg
        s, side, a = self.on(road, *lane.X[:3])
        i, mid = int(s * road["scale"] / STEP) % len(road["v"]), side + MIDDLE * math.sin(a)
        if self.note[4] != "RACE" or self.back is not None:
            leg["t"] = t if leg["t"] is None else leg["t"]
        else:
            leg["t"] = None
            self.learn_side(road, i, side)
            if not road["hard"][i]:
                room = float(road["wide"][0][i]) - mid, float(road["wide"][1][i]) + mid
                if min(room) < TOO_NEAR and t - self.t_touch > TOUCH_S:              # over a line, or nearly
                    self.touched(i, int(room[1] < room[0]))
                    self.t_touch, self.clean, self.leg = t, 0, None
                elif t - self.t_touch > TOUCH_S:
                    leg["least"] = min(leg["least"], *room)
        trouble = False
        if leg["t"] is not None and t - leg["t"] > TROUBLE_S and not road["hard"][i]:       # it did not know its place for a while
            self.lost_in[self.gear], self.leg = self.lost_in.get(self.gear, 0) + 1, None
            trouble = trouble or self.lost_in[self.gear] >= TWICE
        if trouble:
            self.leg = None
            if t - self.t_down > DOWN_GAP_S:
                self.bad[self.gear], self.down = self.bad.get(self.gear, 0) + 1, self.gear > 1
            self.t_down, self.clean = t, 0
        clean = self.leg is not None and lane.way - leg["way"] > lane.ring           # a whole lap without trouble
        up = self.gear if self.redo and not self.down else self.gear + (-1 if self.down else 1)
        bad = self.bad.get(up, 0)
        if not self.down and up != self.gear and (up > self.top or bad >= NEVER or bad and self.clean + clean < AGAIN_LAPS):
            if clean:
                self.clean, self.leg = self.clean + 1, None
            return
        if up not in self.plans:
            if self.more_job is None or self.more_job[0] != up:
                self.more_job = up, self.best_way(up, dict(GEARS[up - 1], **self.other))
            if next(self.more_job[1], self) is self:
                self.more_job = None
        elif self.down or self.easy(road, i, clean) and (self.redo or clean and leg["least"] > CLEAN):
            self.gear, self.g, self.track, self.leg, self.down, self.redo = up, dict(GEARS[up - 1], **self.other), self.plans[up], None, False, False
        elif clean and leg["least"] <= CLEAN:                                        # near to a line, but not over it: this gear is the right one for now
            self.clean, self.leg = self.clean + 1, None

    def learn_side(self, road, i, side):
        """How far beside its way was the car here (cm, left +)? What comes back at the same place in every lap (a bend a bit stronger or weaker than the table says, a pull to one side) is steered against beforehand in the next lap"""
        care, off, m = self.care, side - float(road["side"][i]), len(road["v"])
        last, care["last"] = care["last"], (i, off)
        n = (i - last[0]) % m if last else 0
        if 0 < n <= 6 and self.lane.quality > 0.8 and abs(off) < 4.0:
            j = (last[0] + 1 + np.arange(n)) % m
            care["aside"][j] = np.clip(care["aside"][j] + LEARNS * np.linspace(last[1], off, n + 1)[1:], -LEARNS_MOST, LEARNS_MOST)

    def aside(self, road, i):
        """What it learned about this place, a bit ahead because the car needs some cm to answer"""
        if self.care is None or road["at"] is not self.care["at"]:
            return 0.0
        return float(self.care["aside"][(int(round(i)) + np.arange(*LEARNS_AT)) % len(self.care["aside"])].mean())

    def easy(self, road, i, clean):
        """Can it change over to the new way here? On an easy stretch, and where the two ways are not far from each other"""
        j = np.arange(i, i + 8) % len(road["v"])
        new = self.plans[self.gear if self.redo else self.gear + 1]
        return np.abs(road["way"].bend[j]).max() < 0.03 and np.abs(new["side"][j] - road["side"][j]).max() < (3.0 if clean else 1.2)

    def learn_delay(self):
        """How long does it take today from a steering command until the pictures show the car turning? It is a bit different in every drive (radio, camera), and 0.03 s more
        mean 1.5 cm too late into every corner. Every delay is tried on what was sent and how far the walls really turned since the start; the one that fits best is used,
        and with it today's strength of the steering and the pull to one side"""
        P = [(a[0], b[0], b[1], 0.5 * (a[2] + b[2])) for a, b in zip(self.turns, list(self.turns)[1:]) if b[1] is not None and 0.01 < b[0] - a[0] < 0.15 and b[2] > 6.0]
        C = [q for q in self.lane.car.cmd if q[0] > -1e8]
        if len(P) < 150 or len(C) < 150:
            return
        P, h = np.array(P), 0.005
        g = np.arange(P[0, 0] - 0.5, P[-1, 1] + h, h)
        wheel = (np.array([q[1] for q in C], float) - 64) / 1.28
        at = np.clip(np.searchsorted([q[0] for q in C], g, "right") - 1, 0, len(C) - 1)
        lag = np.exp(-np.arange(0, 0.3, h) / LAG)
        bend, pull = (np.convolve(np.interp(wheel, WHEEL, q)[at], lag / lag.sum())[:len(g)] for q in (BEND, PULL))
        T = np.array([q[0] for q in self.turns])
        speed = np.interp(g, T, [q[2] for q in self.turns])
        speed = speed * grip(speed)
        i, j = ((P[:, k] - g[0]) / h for k in (0, 1))
        late, err, found = np.arange(0.06, 0.2201, 0.01), [], []
        R = np.diag(0.015 / np.array([0.06, 0.06, 0.012]))                           # what is known before: strength about 1, pull about 0
        for d in late:
            k, p = (np.r_[np.full(int(round(d / h)), q[0]), q][:len(g)] for q in (bend, pull))
            A = []
            for q in (np.maximum(k, 0) * speed, np.minimum(k, 0) * speed, p * speed):
                c = np.r_[0.0, np.cumsum(q) * h]
                A.append(np.interp(j, np.arange(len(c)), c) - np.interp(i, np.arange(len(c)), c))
            A, w = np.stack(A, 1), np.ones(len(P))
            for _ in range(3):                                                       # a wrong reading of the walls counts little
                z = np.linalg.lstsq(np.r_[A * w[:, None], R], np.r_[P[:, 2] * w, R @ (1.0, 1.0, 0.0)], rcond=None)[0]
                e = P[:, 2] - A @ z
                w = 1.0 / np.maximum(np.abs(e) / 0.02, 1.0) ** 0.5
            err.append(float((np.minimum(np.abs(e), 0.06) ** 2).sum()))
            found.append(np.clip(z, *STEERS))
            yield
        m = int(np.argmin(err))
        self.lane.car.X[5:8] = found[m]
        if self.place is not None:
            self.place.X[5:8], self.place.C = found[m], np.diag([1e-4, 0.02 ** 2, 0.02 ** 2, 0.0015 ** 2])
        if 0 < m < len(late) - 1:
            a, b, c = err[m - 1:m + 2]
            d = float(late[m] + 0.01 * 0.5 * (a - c) / max(a - 2 * b + c, 1e-12))
            self.lane.car.delay = min(max(d, 0.09), 0.19)

    def race(self, t, near):
        road = self.track
        X = self.ahead((t, self.lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        i = int((s * road["scale"] + GAS_LATER * X[3]) / STEP) % len(road["v"])      # the throttle works a little later than the steering
        goal, change = float(road["v"][i]), float(road["change"][i])
        off = abs(side - road["side"][int(s * road["scale"] / STEP) % len(road["v"])])
        if off > 2.0:                                                                # beside the planned way: slower until it is back
            goal = max(min(goal, self.g["learn"][0]), goal * (1 - 0.15 * (off - 2.0)))
        word = "RACE"
        if self.lane.since < CHECK_CM or self.lane.since < 100 and self.lane.quality < 0.5:
            word, goal = "FIND", min(goal, self.g["learn"][1])
        if t - near > HOLD_S:
            word, goal, change = ("HOLD", max(0.8 * goal, 15.0), 0.0) if self.blind < 2 * BLIND_CM else ("NO LINE", 10.0, 0.0)
        self.note = (t, self.lane.X.copy(), road, goal, word, change if goal >= float(road["v"][i]) else min(change, 0.0), goal / float(road["v"][i]) if word == "RACE" else None)

    # ---- where the car will be
    def ahead(self, note, t):
        """x, y, direction, speed when a command that is sent at time t begins to work; the commands sent before are still on their way"""
        t0, X = note[0], note[1]
        x, y, th, v, k = X[:5]
        for dt, bend, gas, pull in self.lane.car.plan(t0, t + self.lane.car.delay + 0.5 * LAG):
            v = self.lane.car.push(v, bend + pull * X[7], gas, dt)[0]
            k += ((bend * (X[5] if bend > 0 else X[6]) + pull * X[7]) * grip(v) - k) * min(dt / LAG, 1.0)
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
        back = self.back
        if back is not None:
            x, y, _, v = self.ahead(note, t)
            if back["at"] is None and v < 2.5:                                       # it stands: now the wheels go to the other side
                back["at"] = x, y
            left = (back["turn"] > 0) == (back["at"] is None)
            steer, gas, word = self.steer, _, _ = 0x00 if left else 0xFF, BACK_GAS, "BACK"
        elif road is not None:
            X = note[1]
            x, y, th, v = self.ahead(note, t)
            s, side, a = self.on(road, x, y, th)
            scale = road.get("scale", 1.0)
            at = (s - road["s0"]) * scale, side, a
            k = road["way"].steer(at[0] / STEP, x, y, th, self.k_now, self.aside(road, at[0] / STEP)) if isinstance(road["way"], Line) else road["way"].steer(*at, self.k_now)
            self.k_now = k
            T = self.turning(v)
            steer = int(min(max(round(64 + 1.28 * float(np.interp(-k, -T, WHEEL))), 0), 255))
            kl, kr = self.limits()
            if k > FULL * kl or k < -FULL * kr:                                      # as tight as was planned at most: then really all that the car can
                steer = 0x00 if k > 0 else 0xFF
            more = k - float(np.interp((self.steer - 64) / 1.28, WHEEL, T))
            if abs(more) < (2 * CALM if more * self.last_turn[1] < 0 and t - self.last_turn[0] < SOON_S else CALM) and 0 < steer < 255:
                steer = self.steer
            if steer != self.steer:
                self.steer, self.last_turn = steer, (t, more)
            self.goal, change = note[3], note[5]
            if len(note) > 6 and note[6] is not None:                                # the plan for the place where this command works, not for the one of the last picture
                i = int((s * scale + GAS_LATER * v) / STEP) % len(road["v"])
                self.goal, change = note[6] * float(road["v"][i]), float(road["change"][i]) if note[6] > 0.99 else min(float(road["change"][i]), 0.0)
            if self.t_none is None or t - self.t_none < STOP_S:                      # there was a road
                gas = self.throttle.byte(self.goal, v, self.lane.car, k, t, X[3], change)
        elif self.t_first is not None and t - self.t_first > 0.6 and (self.t_none is None or t - self.t_none < (STOP_S if self.n_see else NEVER_S)):      # no dashes: slowly on between the solid lines, then they show
            wheel = float(np.interp(-self.free_way(), -self.turning(note[1][3]), WHEEL))
            steer = self.steer = int(min(max(round(64 + 1.28 * wheel), 0), 255))
            gas = self.throttle.byte(10.0, note[1][3], self.lane.car, 0.0, t, note[1][3])
        self.word = word
        if t - note[0] > OLD_S:
            gas = 0x80
        self.lane.command(t, steer, gas)                                             # place.py reads the same list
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
        """For the window: the middle of the road, its edges, the planned path (x, y, speed), the car. In the warm-up lap: every dash and every piece of the edges where it lies on the board"""
        lane, V = self.lane, self.survey
        if lane.track is None and len(V.pose) and len(V.L):
            return dict(mid=None, line=None, car=tuple(float(q) for q in V.pose[-1]), closed=False, dots=V.L[V.N >= 3].astype(np.float32), pieces=V.drawn())
        car = tuple(float(q) for q in lane.X[:3])
        if len(lane.p) < 3:
            return dict(mid=np.zeros((0, 2)), line=None, car=car, closed=False)
        edges = lane.lines_map()
        if lane.ring is not None and self.track is not None:
            r, way = self.track, self.track["way"]
            return dict(mid=np.stack([r["x"], r["y"]], 1), line=np.stack([way.X, way.Y, way.v], 1), car=car, closed=True, edges=edges)
        return dict(mid=lane.p[:len(lane.p) // 3].copy() if lane.ring is not None else lane.p.copy(), line=None, car=car, closed=lane.ring is not None, edges=edges)

    @property
    def info(self):
        lane, X = self.lane, self.lane.X
        n = len(lane.p) // 3 if lane.ring is not None else len(lane.p)
        return dict(v=float(X[3]), along=float(lane.at), beside=float(getattr(lane, "off", 0.0)), angle=float(X[4]), quality=float(lane.quality), goal=float(self.goal), lost=int(lane.lost),
                    laps=float(self.laps), gear=self.gear, known=lane.track is not None, map_dashes=n, state=self.word, gain_left=float(X[5]), gain_right=float(X[6]), power=float(self.lane.car.power),
                    sure=float(self.place.sure) if self.place is not None else float(lane.quality), plan_s=float(self.track["time"]) if self.track is not None else 0.0, tilt=float(LENS[4]))
