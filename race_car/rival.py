"""Another car on the road: where it is, how fast it is, and what to do about it. FREE (nothing in the way: nothing at all is changed), FOLLOW (behind it, as fast as it is),
PASS LEFT and PASS RIGHT (the planned way of the next 140 cm moves sideways around it, early and smoothly, and back again when the car is past it).

    r = Rival()
    r.look(t, things, lane, road)           every picture. things = what other.py sees: [dict(ahead, left, right, sure, box)], cm in the coordinates of our car.  True = there is something to do
    road = r.around(then, road, s, v)       the road for act(): the same one, or a copy with another way and other speeds. then, s, v = when the next command begins to work, where the car is then, how fast
    r.behind(then, s)                       first lap (no planned way yet): at most so fast (cm/s)
    r.may_back_up(t)                        False: it drives around another car, or one was beside us or behind us a moment ago
    r.word                                  for the screen: "", CAR AHEAD, PASS LEFT, PASS RIGHT

The way around it is found like the planned way itself (line.py): a smooth line with a handle every 6 cm, only the handles move, and they are moved until the bends stay as near as possible to those
that were planned, the wheels can turn that much, our middle stays inside the lines and the two cars stay apart as long as they are beside each other. When they are beside each other is worked
out from both speeds. It is done anew with every picture, beginning with the way of the picture before."""
import copy
import itertools
import math

import numpy as np

from foresee import Foresee
from line import AHEAD, BLOCK, FIT, MIDDLE, WIDER, turn_back
from way import STEP, Way

NOSE, TAIL, WIDE = 5.4, 1.6, 1.65                             # our car: from its rear axle to its nose, to its tail; half of its width (cm)
LONG = 7.0                                                    # another car is so long; what is seen is taken for one, at least as wide as ours
# following a thing over time
ERR_AT, ERR_SIDE = (0.3, 0.0016), (0.3, 0.0015)               # how exactly it is seen: how far away, sideways (cm, + for every cm2 of distance: far away the learned road is not exactly where the real one is)
ERR_BEND, OLD = (0.5, 1.2), 0.6                               # and more if the road bends between us and it (cm for a quarter turn): there our own place along the road goes into it. These errors do not get smaller by looking often: so much of the error of one look stays
FAR_LOOK = 34.0, 0.6                                          # further away than this (cm) its wheels are only a few pixels below the horizon: every cm more makes the look so much worse (cm)
START_V, START_ERR, JERKS, SWAYS = 20.0, 30.0, 300.0, 4.0     # what is believed of its speed at first (cm/s); how much its speed may change (cm2/s3); how much it may move sideways (cm2/s)
SURE, GATE, MISSES = 2.5, 5.0, 3                              # it counts from so much "sure" on, all pictures together; the same thing is at most so far from where it should be (cm, + 3 times what is not known); so often it was somewhere else: begin anew
AT_ONCE = 14.0                                                # so near before our nose (cm) two pictures are enough
STANDS, STANDS_N = 6.0, 6                                     # slower than this after so many pictures: it stands
PROVED_N, PROVED_V = 12, 2.0                                  # it drives, and does not stand: so many looks, and its speed is so many times more than what it may be wrong by
CREEPS = 9.0, 12.0                                            # slower than the first and on average never faster than the second (cm/s): it stands too. No car drives so slowly, and far away everything looks a little nearer than it is: what stands seems to creep away from us
CALMS_S = 0.7                                                 # what stands: its speed goes back to 0 about so fast, unless the looks say something else. Without that their errors add up, and now and then it seems to drive
RESTS_S = 0.5, 0.2                                            # what has stood for so long (s) and then seems to drive still stands, until that has lasted so long: mostly it was our own place that moved. Before, passes were given up because of that
MAY, KNOWN_V = 1.5, 6.0                                       # a new thing: as long as its speed is known worse than so many cm/s, it may be slower by so much of the rest. Coming near with 55 cm/s that are the first 7 to 9 looks (40 to 25 cm away)
USUAL_S, HIDDEN_S = 1.5, 0.12                                 # its usual speed = the average over about so long. When our car speeds up to pass, its own speed is believed too low, and the other car seems to get slower: not seen for so long it drives as usual
TOP_FALLS, FURTHER = 3.0, 10.0                                # the fastest that it was seen with counts so much less every second (cm/s). While nobody sees it, it may drive as fast as that: so much further on it may be at most (cm)
WENT_S, FORGETS = 0.7, 1.0                                    # it drove for so long (s): so it can drive. While it stands that counts so much less every second (cm/s)
COMES_ALONG = 3.0                                             # it stood, but the piece of it at the edge of the picture has come along with us so far (cm): it drives
WEAVES_S, WEAVES = 3.0, (0.5, 1.5)                             # a car that weaves comes back to where it was in the last so many s: that much of it is the error of the eyes, so much of the rest is kept clear at most (cm)
GONE_S, GONE_CM, BESIDE_S = 0.5, 14.0, 3.0                    # not seen for so long though it should be in the picture: it is gone. So far behind our tail it is forgotten. Beside us nobody sees it: so long it is remembered
SHORT, SHORT_S = 15, 2.0                                      # seen less often than this, and its speed is still not known: only a moment through a hairpin. Then it is taken to stand there. If the other car drove when it was seen for a longer time before, only for so long (s since it was seen last): it is far away by then
STILL = 3.0, 0.25                                             # while our car is slower than this (cm/s) every picture is the same one: what the eyes do not find in it counts only so much
STAYED = 1.0, 0.05, 1.5                                       # our car has not moved by more than so much (cm, rad) since the thing was seen: what stands would still be in the same place of the picture. That it is not counts so much (then it is gone after 0.3 s: on 28 Dec our car stood for 2 s behind nothing)
LOST_S, LOST_CM = 2.0, (10.0, 5.0)                            # a new thing so soon after another one was given up, and so near to its place (along, across): it is the same one, its speed is known
SEEN = 9.0, 45.0, 0.75                                        # it should be in the picture if its middle is so many cm in front of our rear axle, and not further to the side than this (rad)
BESIDE_CM = 9.0                                               # it was beside us, nobody saw it, now it should be in the picture and is not: up to so many cm before our nose it is taken to be still beside us
BOTTOM = 357                                                  # a box that reaches this row of the picture goes on below it: the camera does not see the floor right before our nose
JUMP = 15.0                                                   # nobody drives so far from one picture to the next: the car has found out that it is somewhere else
BACKWARDS = -2.0                                              # slower than this (cm/s) our car rolls back
STOOD_N, STOOD_V = 20, 4.0                                    # remembered is only what was seen so often and did not creep (on average slower than this, cm/s). What creeps is somewhere else a lap later, and what we got past after a few looks we get past again: on 28 Dec our real car braked again and again for places where nobody was any more
STOOD, COMES, LOOK_S, LOOK_CM = 6, 60.0, 0.8, 14.0                           # seen so often, and it stood: its place is remembered for the next lap, behind a bend it would be seen too late. So many cm before it the car expects it again; so long it looks for it there: then it is gone
FEW = 8                                                       # seen less often than this it may have been a wrong look (a hand, a shadow): it is given up as soon as the eyes do not find it any more, also while our car stands, and it does not make the car careful for the next half minute
BESIDE = 0.4                                                  # a thing so far beyond the line (cm) is not on the road
# the way around it
KNOT, STEPS, BACK = 3, 81, 9                                  # a handle every so many steps of the way (2 cm); so many steps are looked at, so many of them behind the car
REACH, NEAR = 75.0, 25.0                                      # it is worked out when our car reaches it within so many cm of way, or when it is so near (cm)
APART, LINE = 0.6, 2.1                                        # room between the two cars, and from our middle to the solid line: at least (cm)
BENDY, BENDY_LINE = 5.0, 5.0                                  # in bends the car does not keep to its way so well, and the learned road is not so exact: so much more room there to the other car and (past one that drives) to the line (cm for 1/cm)
WIDE_ROAD = 3.0, 0.3, 1.5                                     # past a car that drives, on a road with more room than usual: of what is left between it and the line (cm, more than the first number) so much more is kept to the other car (share, at most cm)
MORE_APART, MORE_LINE = 1.6, 1.2                              # so much more of it if it costs nothing: the other car first, its place is known less exactly than that of the line
DRIVES_OFF = 12.0                                             # what stands may drive off just when we are beside it: where the road has room, our car stays out so much longer (cm)
REAL_CIRCLE = 19.5, 11.2                                      # the circle of the real car (cm) at 20 to 30 cm/s with the wheels at the left and at the right stop (28 Dec: 17 to 20, 10 to 12): never more is planned for a way around something, even if the car believes that it can
SHARE = 0.9                                                  # so much of the tightest bends
BEFORE, BEHIND, PER_V, PER_BEND = 1.5, 1.8, 0.04, 12.0        # beside each other = from so many cm before our nose reaches its tail to so many cm after our tail has left its nose (+ so many s of the speed difference; + so much for 1/cm of bend: there our car knows its own place less exactly)
PAST = 4.0                                                    # so many cm behind our tail it is no longer thought of
UNSEEN = 0.6, 8.0                                             # beside us nobody sees it: so much of what its place may be wrong by then is kept clear before and behind it (at most so many cm of error)
W_BEND, W_TURN, W_HOME, W_MUST, W_LIKE, W_LIMIT = 2e4, 2e4, 0.4, 300.0, 4.0, 4e6      # prices: bends other than planned, turning the wheels, away from the planned way (cm2), too near to it or to the line (cm2), what is liked (cm2), more than the wheels can
FIRST_ROUNDS, ROUNDS = 4, 2                                   # so often the handles are moved: for a new way, for the one of a picture before
GOOD, STILL_GOOD = (0.4, 1.7, 0.97), (0.0, 0.7, 1.06)        # a pass begins with so much room beside the other car, to the line, and with so much of the tightest bend; it goes on with so much
DOUBT, SURE_CM = 0.5, 0.35                                    # as long as its place across the road is not sure: so much more room for every cm of doubt beyond the usual one (cm)
PATIENT = (1.5, 0.8), 3.0                                     # past a car that drives: it wants so much room at first, and so much after so many seconds behind it: there may come a better place
LONGEST = 1.2, 2.0                                            # and no longer beside it than so many s: beside us nobody sees it, and on a normal road next to a fast car the pass came to nothing. The second number: with free road on the other side
FREE = 1.5                                                    # from so much room between our middle and the line on (cm) our car can still give way: no better place will come, it need not be patient
STAYS_S = 2.0                                                 # what stands (or creeps) now is looked at for so long as if it could still drive on as fast as usual
UNSURE = 1.0, 0.06, 4.0                                       # nobody knows how fast it will drive: its place gets unsure by so much (cm/s, + this share of its speed, at most)
HALF, TOUCH = 6.0, -1.2                                       # with so much overlap (cm) going on is shorter than dropping back; beside a thing that stands it goes on unless its way goes right through it (room between them, cm; in bends the room is counted with some reserve)
BY_NOW = 3.0                                                  # the planned way led past a car that drives, with room, and now it comes too near to it: with less than this between our nose and its tail (cm), and beside its side, it is a pass already
LATE = 0.25                                                   # beside us nobody sees it: so much of what it drove since then it may be further behind. Dropping back means braking to a stop: right before a car that is behind us already that would be a crash
TIGHT = (0.1, 1.2, 1.0), 24.0                              # after a while behind a thing that stands: that is enough, slowly (cm/s)
ENDS = -8.0                                                   # it begins if it is past the other car within the look ahead, or at least so far beside it (cm)
LAST = (-0.8, 0.5, 1.03), 1.2, 0.03, 1.12, 2.0                  # and after so many seconds behind it (the second number) the better side has to do, in the end (so many seconds later: the last number) even if there is hardly any room; every second more it takes bends that are so much tighter than the wheels can really turn, up to this
FRESH_S, BAD_N = 0.2, 3                                       # what was found out about the other side is so long true; so many bad pictures: no pass
SMOOTH, SHIFT = 0.045, 4.3                                    # to get out from behind a car that drives it takes about this bend (1/cm), and about so many cm sideways
NARROW, NARROW_V = 1.1, ((30.0, 60.0), (24.0, 48.0))          # with less spare room than this (cm) it passes slower: so slowly (cm/s) with none, so fast with nearly enough; the same past a thing that stands
FASTER = 16.0                                                 # but never less than so much faster than the other one, else it never ends
STIFF = 6.0, 550.0                                            # the steering on the way around it: after how many cm it is back on it, about; price of changing the bend (line.py: FIRM, CALM)
CALM_CM, CALM_V = 37.0, 28.0                                  # what stands, and what is new: from so many cm before it until we are past it our car drives at most so fast (cm/s). Before that it sped up for a pass, and swung over the line (28 Dec)
SWING = 20.0, 48.0, 1.0, 12.0, 5                                # past a car that drives: so much faster than it, and at most so fast (cm/s), until our nose is beside it and our car is not so many cm further out than planned; but always so much faster than it (cm/s); planned: so many steps longer than until it is out
FIRST_V, FIRST_CM = 20.0, 1.0                                 # first lap: past a thing that stands so fast (cm/s); so many cm before and after it our car is already (still) beside its way
FIRST_ROOM, FIRST_LEAST = ((0.8, 1.9), (0.3, 1.9)), 0.0       # room to the thing and from our middle to the line (cm; 1.65 = the side of our car is on the line): at first, and after having stood behind it for FIRST_S. With less than the last number between the thing and our way it is in the way
FIRST_S, FIRST_PRICE = 1.5, 25.0                              # s; price of being too near to the thing (cm2, as "out" in way.py)
BACK_ON = 1.41 * STIFF[0]                                     # what it is beside its way now goes away about over so many cm
BOOST = 1.17, 1.28, 80.0                                      # past a car that drives it may be a little faster than usual: speed, pull to the side (as part of what the gear allows), never more than this (cm/s)
# behind it
INSIDE = 0.5                                                  # on the inside of a bend it needs less speed to stay behind a car that drives, but at least this share of it
GAP, GAP_STANDS, GAP_LEARN = 9.0, 16.0, (20.0, 14.0)          # nose to tail (cm): it drives, it stands (from 16 cm there is a way out at 84 % of the places of a narrow board, from 12 cm at 74 %, from 4 cm at 5 %), in the first lap (the dashes before it have to be seen)
CLOSE, HARD = 1.0, 200.0                                      # while it swings out: until its nose is clear it could still stop behind it, so many cm, braking so hard (cm/s2)
SLOWS, SOFTLY = 130.0, 3.5                                    # so hard it brakes for it (cm/s2); so much faster (slower) than it for every cm too far away (too near)
JUST = 10.0, 0.7                                              # it drove a moment ago and seems to stand since less than so many s (the second number): it is taken to creep on so fast (cm/s). Our car stopped and started twice a second behind a slow car (28 Dec)
ROLLING = 11.0, 5.5                                           # behind a car that drives it goes at least so fast (cm/s) as long as so much is between them (cm): once it stands it takes long to get going again. Nearer than that the floor before our nose is out of the picture: 1 cm looks like 4, and a car that just stopped seems to drive
BRAKES, ROLLS_ON = 250.0, 0.04                                # and so hard it can (cm/s2), after so many s more
PEEK_S, PEEK, PEEK_V = 0.5, 6.0, 15.0                         # it stands behind a thing that is out of the picture (behind a tight turn) for so long: it rolls nearer, up to so many cm before it, so fast (cm/s), until its camera sees that place
PEEK_ON = 0.4, 10.0                                           # and when it still does not see that place: after so many s more it rolls on, so many cm for every s that it stands there. Mostly the other car has driven on, and nobody sees that from here
WAIT_S = 0.4                                                  # so long it waits behind a thing that stands before it squeezes past
ROLL_LONG, ROLL_FAST = (0.32, 0.40, 0.46), 100.0             # so long at most (s, the first, second, third time): with a car right before it, it hardly sees how fast it rolls. It gets faster by about so many cm/s2: then it knows which bend it is in, and the wheels go back as it came
ROLL = (17.0, 22.0, 27.0), 13.0, 8                            # it stands too near to a thing that stands, and there is no way out: it rolls back until so much is between them (cm; the first, second, third time), at most so far, after so many pictures without a way out
ROLL_BENDS = 0.0, 0.03, -0.03, 0.06, -0.06                     # as it came, or so much more to the left (right), 1/cm: it has to stay on the road
ROLL_ROOM, ROLL_LEAST, ROLL_STOPS = 0.8, 5.0, 2.0              # while it rolls back its middle stays so far inside the lines (cm): it stops before that. If it can not roll at least so far, it does not roll at all: shorter it cannot. The throttle goes off so many cm earlier
AGAIN = 50                                                    # after so many pictures without a way out it begins once more with the first of them
FAILS = 1                                                     # or after so many more ways out than this that came to nothing
CRAWL, CUT_BEHIND = 9.0, 7.0                                  # slower than this the car cannot drive: it stands. So much too fast behind a thing (cm/s): the throttle goes off, that is the brake
FAR = 60.0                                                    # "CAR AHEAD" on the screen from here on (cm)
GUESS = 14.0                                                  # first lap: another car hides the road behind it, so the known road ends right before that car. The eyes look for it so many cm further, on the road as the program thinks it goes on
MET_LAPS = 2.0                                                    # and not longer than so many whole laps without another car: then nothing stands on this road
MET_S, SIGHT_V = 30.0, 66.0                                   # so long after another car was seen the free road is driven only so fast (goal, cm/s; the car may well be a fifth faster): what stands is seen for sure from about 35 cm on, and from 90 cm/s it needs 35 cm to stop
CLEAR_S = 2.0                                                 # so long after another car was beside us (or behind us) our car does not back up on purpose: that one still comes
# what it will do (foresee.py)
NEW_LOOKS = 3                                                     # so many looks at a new thing say nothing about its habits
FIRST_SIGHT = 4, 9.0, 0.13                                    # first lap: a thing that was seen in fewer pictures than this may be a bottle behind the board: our car only gets slower for it and does not stop, except when it is nearer than so many cm. Not seen again for so long (s): it is nothing (28 Dec, 142720: it stopped before the first turn for two looks)
EARLY = 1                                                     # from when on the forecast counts, before that everything stays as it was. 0: after about one lap of the other car's driving was seen; 1: or as soon as its forecasts of this very car were better than "it goes on as now" for 3 s; 2: after a moment, with what is known about cars in general
FORE = 0.4, 0.6                                               # so much of the doubt of the forecast is kept clear: along the road, sideways (margin.py: about as much room as before, and a half to a third of the bad surprises)
ADVICE, SOON = 0.0, 4.0                                       # so much more room (cm) a pass must have to begin while it says that a better place comes in less than so many seconds (0 = it is not asked)
GIVES_UP = 0.0                                                # if it is foreseen: a pass that does not fit any more is given up as long as its tail is so far before our nose (cm)
AGREE = 0                                                     # 1: the forecast may only forbid a pass, steer it and give it up: none begins that would not begin as well if the other car just went on as now (that rule is the idea of the other builder, wf25\habits). 0: a pass also begins where only the forecast finds the room for it
TENTHS = np.arange(31) * 0.1                                  # s: how the car before us is foreseen, for our own speeds behind it
LOOKS, LOOKS_CM, REACTS_S, STOPS = 0.70, 3.0, 0.30, 200.0       # while another car is on this road: the camera sees so far to each side (rad), so many cm of the other car have to be in the picture; from then on so long (s) until our car brakes, and how hard (cm/s2)
# small things and people (small.py)
CONE = 0.7, 0.2, 3.0                                          # half the width of a small thing: at least so much, so much more to be safe, at most so much (cm). It is as long as it is broad
PERSON = 2.0                                                  # and of a person at least so much
SEES_SMALL = 31.0                                             # small.py sees them up to about so far before our rear axle (cm)
SAME_SMALL = 4.0, 1.3                                         # the same small thing is seen at most so far from where it was (cm along, sideways; and more if its place is not sure)
WALKS = 30.0                                                  # a person may walk: its place gets unsure by so much (cm2/s)
SMALL_N = 5                                                   # a small thing that was seen so often is remembered for the next lap
ASIDE = 5.0, 2.5                                              # two of them are at least so far apart (cm along, sideways), else it is the same one
MANY = 4                                                      # so many of them are looked at together
CONE_V, CONE_CM = ((-0.2, 0.8, 2.0), (26.0, 42.0, 90.0)), 10.0      # past a small thing at most so fast (cm/s): room that is left between it and our car (cm), speed; from so many cm before our nose reaches it
CONE_GOOD = -0.2, 1.3, 1.03                                    # the way past them is good enough with so much room beside them (cm), so much from our middle to a line, so much of the tightest bend
CONE_LINE = (1.3, 2.3), (26.0, 90.0)                           # and beside a line: from our middle to the line (cm), speed
CONE_PRICE = 150.0, 30.0, 1.5                                 # which side? Price of swinging over (sideways / along, squared), of having no room (cm2), of another side than a moment ago
CONE_FIRST, CONE_WAITS = (28.0, 20.0, 0.3), 3.0                 # first lap: past a small thing so fast (cm/s), from so many cm before it, room that is enough after waiting (cm); after so many s behind it without any way past it our car just pushes it away
STOPS_FOR, PERSON_V = 11.0, 52.0                              # cm from our nose to a person: there our car stands until nobody is there any more. For MET_S after that it drives at most so fast (goal, cm/s): from there it can stop when small.py sees somebody
BLOCKS = np.arange(AHEAD).reshape(-1, BLOCK).mean(1).round().astype(int)[None]      # the steps whose bend stands for every block that steer() looks ahead


class Further:
    """The driver as near_road() of other.py asks it, in the first lap with GUESS cm more of the road"""

    def __init__(self, driver):
        self.lane, self.flip, self.road = driver.lane, driver.flip, driver.road
        if self.road is not None:
            self.road = *self.road[:2], self.road[2] + GUESS, *self.road[3:]


class Thing:
    """One thing on the road: s = where its middle is along the road (cm, counted on over the end of the lap), v = its speed, d = its middle left of the middle of the road, half = half its width"""

    def __init__(self, t, s, d, half, err, sure, kind="car"):
        self.t, self.s, self.d, self.half, self.v = t, s, d, half, START_V
        self.P, self.D = [err[0] ** 2, 0.0, START_ERR ** 2], err[1] ** 2
        self.sure, self.n, self.t_seen, self.wrong, self.done, self.long, self.usual, self.known = sure, 1, t, 0, False, LONG, START_V, False
        self.rest, self.quick = 0.0, 0.0                                             # so long (s) it has stood; so long it seems to drive since then
        self.went, self.can = 0.0, 0.0                                               # so long (s) it has driven now; as fast as this it can drive (cm/s), 0 = it was never seen to drive
        self.along = 0.0                                                             # so far (cm) a piece of it at the edge of the picture has come along with us, though it stands
        self.seen_from = None                                                        # where our car was when it was seen last: cm, cm, direction
        self.piece = None                                                            # only a piece of it was seen just now: so far (cm along, across) it is not where it was expected
        self.miss = 0.0                                                              # s that it should have been in the picture and was not found
        self.hid = 0.0                                                               # s that our car has stood behind it while it was out of the picture
        self.way, self.laps = 0.0, 0                                                 # the same in cm of way; remembered for so many laps in which nobody could look there
        self.slow = 0.0                                                              # so slow it may have been when it was seen last, None = its speed was known then
        self.low, self.high = d, d                                                   # from where to where it has weaved lately (cm left of the middle)
        self.kind, self.hand, self.late = kind, 0, None                              # "car" (or nobody knows what it is), "object" = a small thing, "human"; on which side our car drives past a small thing (1 = left of it); was it seen so late that our car could not stop before it?
        self.top, self.further = 0.0, 0.0                                            # the fastest that it was seen with lately; so much further on than believed it may be, because nobody saw it since then (cm)

        self.stays()

    def stays(self):
        """Small things and people do not drive: no speed, the place is where they are seen"""
        if self.kind != "car":
            self.v = self.usual = self.can = self.top = 0.0
            self.slow, self.P[1], self.P[2], self.long = None, 0.0, 0.0, 2 * self.half

    def at(self, t):
        return self.s + self.speed * (t - self.t)

    @property
    def speed(self):
        """What is counted with: a car that seems to creep stands, and nobody drives backwards for long"""
        if self.rest > RESTS_S[0] and self.quick < RESTS_S[1]:
            return 0.0
        return min(self.v, 110.0) if self.v > (0.0 if self.n < STANDS_N else STANDS if self.usual > CREEPS[1] else CREEPS[0]) else 0.0

    @property
    def proved(self):
        """Was it seen long enough to say that it drives? Before that it may stand as well"""
        return self.speed > CRAWL and self.slow is None and self.n >= PROVED_N and self.speed > PROVED_V * math.sqrt(self.P[2])

    @property
    def slowest(self):
        """So slow it may be, 0 = it may stand"""
        v = self.speed - MAY * max(math.sqrt(self.P[2]) - KNOWN_V, 0.0)
        return v if v > CRAWL else JUST[0] if self.can > CRAWL and self.rest < JUST[1] else 0.0

    @property
    def most(self):
        """So fast it may be: it does not stop just because we are beside it"""
        return max(self.speed, min(self.usual, 110.0)) if self.speed or self.usual > CREEPS[1] else 0.0

    @property
    def again(self):
        """It stands now (or seems to creep), but it has driven a moment ago: it may drive on at any time, also just when it is beside us"""
        return self.speed < CRAWL and self.can > CREEPS[1]

    @property
    def doubt(self):
        """So much more road is kept clear before and behind it (cm): the longer it was not seen, the less is known where it is. What stands stays where it is"""
        return UNSEEN[0] * min(math.sqrt(self.P[0]), UNSEEN[1]) if self.speed else 0.0

    def nearer(self, side):
        """So much nearer to its left (side = 1) or right side it may be than believed (cm), when it drives: it weaves, or nobody has seen it for a while"""
        if self.speed < CRAWL:
            return 0.0
        return max(min(DOUBT * max(math.sqrt(self.D) - SURE_CM, 0.0), 1.0), min((self.high - self.d if side > 0 else self.d - self.low) - WEAVES[0], WEAVES[1]))

    def real(self, gap):
        """Is it there? Right before the car it has to be believed at once"""
        return self.sure >= SURE or self.kind == "human" or gap < AT_ONCE and (self.n > 1 or self.sure > 1.0)      # the eyes were sure already

    def go(self, t):
        h, (a, b, c) = max(t - self.t, 0.0), self.P
        if t - self.t_seen > HIDDEN_S:
            self.v = max(self.v, self.most) if self.slow is None else self.slow      # seen only for a moment (through a hairpin): it stands there, until the eyes say something else
        self.t, self.s = t, self.s + self.speed * h
        if not self.speed:
            self.v -= self.v * min(h / CALMS_S, 1.0)
        self.further = min(self.further + max((self.can if self.again else self.top) - self.speed, 0.0) * h, FURTHER) if self.speed or self.again else 0.0
        self.P = [a + 2 * h * b + h * h * c + JERKS * h ** 3 / 3, b + h * c + JERKS * h * h / 2, c + JERKS * h]
        self.D += SWAYS * h
        if self.kind == "human":
            self.P[0], self.D = self.P[0] + WALKS * h, self.D + WALKS * h
        self.stays()

    def off(self, s, edge):
        """How far (cm) it is seen from where it should be. edge = it goes on beyond the edge of the picture: what is seen lies anywhere between its tail and its nose, so it can be nearer than it looks"""
        return s - self.s if not edge or s < self.s else max(s - self.s - self.long, 0.0)

    def far_from(self, s, d, edge):
        """How far it is from where it should be, 1 = just as far as the same thing can be"""
        return max(abs(self.off(s, edge)) / (GATE + 3 * math.sqrt(self.P[0])), abs(d - self.d) / (0.6 * GATE + 3 * math.sqrt(self.D)))

    def see(self, s, d, half, err, sure, edge, back=False, passing=False):
        """back = our car rolls back: then it believes too little of its own way, and that says nothing about the speed of the other one. passing = our car speeds up to get past it: the same"""
        if self.known and not edge:                                                  # remembered from the last lap: that it stands is known, its place only roughly
            self.s, self.P = s, [err[0] ** 2, 0.0, (0.5 * STANDS) ** 2]
        (a, b, c), r, e, was = self.P, err[0] ** 2, self.off(s, edge), (self.s, self.d)
        if e or not edge:                                                            # else it fits, and says nothing about its place and its speed
            i, j = a / (a + r), 0.0 if back or edge and (passing or not self.speed) else b / (a + r)      # nor does a piece at the edge of the picture say that what stood drives now
            self.s, self.v, self.P = self.s + i * e, max(self.v + j * e, -CREEPS[0]), [(1 - i) * a, (1 - i) * b, c - j * b]
            if j:
                self.quick = self.quick + min(self.t - self.t_seen, 0.1) if self.v > CREEPS[0] else 0.0
            self.along = max(self.along + i * e, 0.0) if edge and self.speed < CRAWL else 0.0
            if self.along > COMES_ALONG and self.again:
                self.v, self.usual, self.rest = self.can, self.can, 0.0
        self.hid = 0.0
        i = self.D / (self.D + err[1] ** 2)
        self.d, self.D = self.d + i * (d - self.d), max((1 - i) * self.D, (OLD * err[1]) ** 2)
        self.piece = (self.s - was[0], self.d - was[1]) if edge else None
        self.P[0] = max(self.P[0], (0.5 * OLD * err[0]) ** 2)
        self.half += 0.15 * (half - self.half)
        self.usual += max(1.0 / self.n, min((self.t - self.t_seen) / USUAL_S, 1.0)) * (self.v - self.usual)
        self.slow = self.slowest if self.P[2] > KNOWN_V ** 2 and (self.slow is not None or self.n < STANDS_N) and self.n < SHORT else None
        x, h = min((self.t - self.t_seen) / WEAVES_S, 1.0), min(self.t - self.t_seen, 0.1)
        self.rest = 0.0 if self.speed else self.rest + h
        self.went = self.went + h if self.speed > CRAWL and self.slow is None else 0.0
        self.can = max(self.can, self.v) if self.went > WENT_S else max(self.can - FORGETS * h, 0.0) if self.speed < CRAWL else self.can
        self.low, self.high = min(self.low + x * (self.d - self.low), self.d), max(self.high + x * (self.d - self.high), self.d)
        self.top, self.further = max(self.top - TOP_FALLS * (self.t - self.t_seen), self.v if self.P[2] < KNOWN_V ** 2 else 0.0), min(self.further, max(s - self.s, 0.0)) if edge and self.again else 0.0      # only a piece of it is seen: that may be its tail or its nose
        self.sure, self.n, self.t_seen, self.wrong, self.known, self.miss = min(self.sure + sure, 99.0), self.n + 1, self.t, 0, False, 0.0
        self.stays()


class Beside(Way):
    """The way of the first lap past a thing that stands: a narrow place of the road. past = for each of them (first and last step, side: 1 = left of it, so far left (right) of the middle of the road our middle has to be there)"""

    def __init__(self, *a, past, **k):
        self.past = past
        super().__init__(*a, **k)

    def edge(self, n, i):
        return super().edge(n, i) + sum(FIRST_PRICE * np.maximum(need - side * n, 0) ** 2 for a, b, side, need in self.past if a <= i <= b)


class Rival:
    def __init__(self):
        self.fore, self.watched, self.fix, self.broken = Foresee(), None, [0.0, 0.0], 0      # what the other car will do; the thing that this is about; so far (cm along, across) our own place was corrected since it was seen last; so often foresee.py made a mistake
        self.moves = False                                                          # the last car whose speed was known drove, it did not stand
        self.circle = None                                                         # the tightest bends to the left and to the right as they were measured with the wheels at the stop (1/cm)
        self.slower = None                                                          # the speeds of the planned way, and those of on_sight()
        self.t_person = -1e9                                                         # when a person was seen for the last time
        self.way_met = -1e9
        self.tables, self.last, self.lines, self.t_beside, self.t_met = {}, None, None, -1e9, -1e9     # last = the way that act() steered on; lines = numbers of the planned way; when another car was beside us or behind us for the last time; when one was seen for the last time
        self.new()

    def new(self):
        """Nothing is there"""
        self.stood = []                                                              # where things stood when it came past: cm of the lap, cm left of the middle, half their width
        self.lost = None                                                             # the last thing that was given up, because it was not found where it should be
        self.things, self.at, self.ring, self.t_stand = [], None, None, None         # where our car is along the road, counted on over the end of the lap; the lap; since when we wait behind a thing
        self.pose = None                                                             # time, place, direction and speed of our car in the last picture
        self.side, self.z, self.out, self.bad, self.word, self.room, self.t_behind = 0, None, None, 0, "", None, None      # 1 = passing on the left; the handles of the way it drives, and the step of the lap where they begin; until this step it has to be out from behind a car that drives; so many bad pictures; the least room beside it and to the line; since when it is behind a car
        self.dodges = self.dodged = False                                            # it is on a way past small things now; it was in the picture before
        self.first, self.t_first = 0, None                                           # first lap: the side on which it drives past a thing that stands; since when it stands behind it
        self.tried, self.turn = {}, 1                                                # what came out for both sides, and when; the side that is tried next
        self.gap, self.n_none, self.fails, self.rolls, self.roll = 99.0, 0, 0, 0, 0.0               # cm from our nose to its tail; so many pictures without a way out; so many ways out that came to nothing; so often it rolled back; it wants to roll back now until so much is between them (0 = no)

    # ---- where is it?
    def look(self, t, seen, lane, road):
        """seen = the things in this picture, road = the known road (dict of race_driver.py). True: something is there, or the car is not yet back on its way"""
        self.dodged, self.dodges = self.dodges, False
        if not seen and not self.things and self.z is None and not self.stood:
            if self.word:
                self.word = ""
            self.first = 0
            return False
        S = road["ring"]
        if self.at is None or (S is None) != (self.ring is None):
            self.new()
            self.at = lane.at
        d = lane.at - self.at
        d = d if S is None else (d + S / 2) % S - S / 2
        if abs(d) > JUMP and (self.pose is None or math.hypot(float(lane.X[0]) - self.pose[1], float(lane.X[1]) - self.pose[2]) > 0.5 * JUMP):      # it was wrong about its own place: everything is somewhere else. (On the inside of a tight turn a small step is a long way along the road)
            self.new()
            d, self.at = 0.0, lane.at
        self.at, self.ring = self.at + d, S
        step = 0.0 if self.pose is None else min(max(t - self.pose[0], 0.0), 0.1)
        self.corrected(t, lane.X, road)
        for q in self.things:
            q.go(t)
        for q in list(self.stood):
            far = 0.0 if S is None else (q[0] - self.at + S / 2) % S - S / 2
            if NOSE < far < COMES and all(self.apart(z.s - self.at - far, z.d - q[1], q[4]) for z in self.things):      # it stood there the last time
                self.things.append(Thing(t, self.at + far, q[1], q[2], (2.0, 1.0), SURE, q[4])); self.things[-1].laps = q[3] + 1
                self.stood.remove(q)
                z = self.things[-1]
                z.n, z.v, z.usual, z.known, z.slow, z.P[2] = STANDS_N, 0.0, 0.0, True, None, STANDS ** 2
                z.stays()
        for q in seen:
            if q.get("kind", "car") == "car":
                self.sort_in(t, q, lane, road)
        self.sort_small(t, [q for q in seen if q.get("kind", "car") != "car"], lane, road)
        self.things = [q for q in self.things if self.still_there(t, q, lane, road, step)]
        if any(q.kind == "human" for q in self.things):
            self.t_person = t
        if any(q.kind == "car" and q.sure >= SURE and not q.known and q.s - 0.5 * LONG < self.at + NOSE for q in self.things):
            self.t_beside = t
        if float(lane.X[3]) > CRAWL and any(q.kind == "car" and q.sure >= SURE and q.t_seen == t and not q.known and q.n >= FEW for q in self.things):       # only while our car drives: before the start it may be the hand that puts it down
            self.t_met, self.way_met = t, lane.way
        for q in self.things:
            if q.t_seen == t:
                q.seen_from = self.pose[1:4]
                if q.kind == "car" and q.slow is None and q.n >= SHORT and (q.speed > CRAWL or q.usual < CRAWL):      # else nobody knows: in the last pictures before a bend hides it, it often seems to stand
                    self.moves = q.speed > CRAWL
        self.watch(t, lane, road)
        return bool(self.things) or self.z is not None

    # ---- what will it do? (foresee.py)
    def watch(self, t, lane, road):
        """foresee.py learns from every picture in which the car before us is seen. While we drive past it, only a piece of it is in the picture, or nothing: then it drives on as foreseen. (A piece says how far to the
        side it is, but hardly how far along the road, and nothing about its speed)"""
        if road["ring"] is None:
            return
        q, old, f = min((q for q in self.things if q.kind == "car" and q.t_seen == t and q.n > NEW_LOOKS and q.sure >= SURE and not q.known), key=lambda q: q.s, default=None), self.watched, None
        if old in self.things and (old.t_seen < t and q is None or q is old and old.piece and self.side):
            f = self.foreseen(old, t, np.array([0.0, 0.15]), self.side)
        if f is not None:
            x, y = old.piece if old.t_seen == t else (0.0, 0.0)
            self.fix = [self.fix[0] + x, self.fix[1] + y]
            old.s, old.d, old.v = float(f[0][0]) + x, float(f[1][0]) + y, max(float(f[0][1] - f[0][0]) / 0.15, CRAWL)
        elif q is not None:
            i = int((lane.at % road["ring"]) * 2) % len(road["th"])
            side = float(lane.off) + MIDDLE * math.sin(float(lane.X[2]) - float(road["th"][i]))
            self.watched, self.fix = q, [0.0, 0.0]
            try:
                self.fore.see(t, q.s, q.d, q.speed, (self.at + MIDDLE, side, float(lane.X[3])), road)
            except Exception:
                self.forget()

    def forget(self):
        """A mistake in foresee.py never stops the car: it begins anew, and until it knows enough again everything goes on as now"""
        self.fore.new()
        self.watched, self.broken = None, self.broken + 1

    def knows(self, q):
        """Is enough known about it? Before that everything goes on as now"""
        return q is self.watched and q.speed >= CRAWL and bool(self.fore.ready or EARLY and self.fore.proved or EARLY > 1 and self.fore.early)

    def foreseen(self, q, then, T, side):
        """Where it is T s after then if we come out to this side now (0: if we stay behind it): (cm along the road, cm left of its middle, so much it may be wrong along the road, sideways).
        None: not enough is known about it, then it goes on as now"""
        if not self.knows(q):
            return None
        try:
            f = self.fore.where(then + np.minimum(T, 5.0), side)
        except Exception:
            f = np.nan
        if not np.isfinite(f).all():
            return self.forget()
        return f[0] + self.fix[0], f[1] + self.fix[1], FORE[0] * f[2], FORE[1] * f[3]

    def before_us(self, q, then, gap, v):
        """For our own speeds behind it: (where its tail is minus our nose, cm along the road; cm/s) at every tenth of a second, as foreseen, but never further on and never faster than if it goes on as now (gap, v). None: it goes on as now"""
        f = self.foreseen(q, then, TENTHS, 0)
        if f is None:
            return None
        g = f[0] - 0.5 * q.long - NOSE
        return np.minimum(g, gap + v * TENTHS).tolist(), np.clip(np.gradient(g, 0.1), CRAWL + 0.1, max(v, CRAWL + 0.1)).tolist()

    def as_now(self, W, f, *a):
        """What f(W, ...) says if the other car just goes on as now"""
        mine, it, self.watched = self.watched, W.pop("it", None), None                # then knows() says no
        try:
            return f(W, *a)
        finally:
            self.watched = mine
            if it is not None:
                W["it"] = it

    def tells(self):
        """For the screen: (NOW / WAIT / STAY or "", cm to the better place, side, why)"""
        try:
            return self.fore.advice()
        except Exception:
            self.forget()
            return "", 0.0, 0, ""

    def foretells(self, q):
        """For the log: does the forecast count (2 = a lap was seen, 1 = proved, 0 = not yet), where it will be in 1 s (cm further on, cm left of the middle), how likely it comes over to the left / to the right when we come out there"""
        n, f = 2 if self.fore.ready else 1 if self.fore.proved else 0, self.foreseen(q, q.t, 1.0, self.side)
        return dict(car_fore=n) if f is None else dict(car_fore=n, car_way_1s=float(f[0] - q.s), car_side_1s=float(f[1]), car_blocks="%.2f/%.2f" % (self.fore.blocks(1)[0], self.fore.blocks(-1)[0]))

    def beside_it(self, W, q, side, T, now, f):
        """beside() for a car that is foreseen: at every step of our way it is somewhere else"""
        place, d, a, b = f
        gap, soon = place - W["s"], PER_V * np.minimum(np.abs(now - q.speed), 60.0) + PER_BEND * np.minimum(np.abs(W["turn"]), 0.15) + a
        W["it"] = d                                                                  # judge(): is our nose beside it?
        on = np.nonzero((gap - 0.5 * q.long < NOSE + BEFORE + soon) & (gap + 0.5 * q.long > -TAIL - BEHIND - soon) & (T < 90))[0]
        on = on[on >= W["c"]]
        if not len(on):
            return None
        end = float(gap[-1]) - 0.5 * q.long - NOSE
        gap, soon, turn = gap[on], soon[on], W["turn"][on]
        front, back = np.clip(gap + 0.5 * q.long + BEHIND + soon, -TAIL, NOSE), np.clip(gap - 0.5 * q.long - BEFORE - soon, -TAIL, NOSE)
        out = np.maximum(side * turn, 0)
        need, line = side * d[on] + q.half + WIDE + 0.5 * (0.5 * LONG) ** 2 * np.maximum(-side * turn, 0) + BENDY * np.minimum(np.abs(turn), 0.12), W["left" if side > 0 else "right"][on]
        sure = np.clip(line - LINE - W["bendy"] * np.minimum(np.abs(turn), 0.12) - APART - need - 0.5 * out * np.maximum(front ** 2, back ** 2), 0.0, b[on])      # so much of the doubt has room before the line; judge() counts the rest
        need = need + sure
        need = need + np.clip(WIDE_ROAD[1] * (line - need - LINE - WIDE_ROAD[0]), 0.0, WIDE_ROAD[2])
        return on, front, back, need + 0.5 * out * front ** 2, need + 0.5 * out * back ** 2, end, b[on] - sure

    def on_sight(self, road):
        """Another car is somewhere on this road: the same road, but nowhere faster than our car can stop on the piece of it that the camera sees from there. In a tight turn that is not much"""
        if self.slower is None or self.slower[0] is not road["v"]:
            w, m = road["way"], len(road["v"]); j = (np.arange(m)[:, None] + np.arange(1, int(FAR / STEP))) % m
            x, y = w.X[j] - w.X[:, None], w.Y[j] - w.Y[:, None]; c, s = np.cos(w.H)[:, None], np.sin(w.H)[:, None]
            hidden = np.abs(np.arctan2(c * y - s * x, np.maximum(c * x + s * y - 3.0, 0.1))) > LOOKS
            hidden[:, :3] = False
            free = np.where(hidden.any(1), hidden.argmax(1) + 1, FAR / STEP) * STEP - NOSE - LOOKS_CM
            v = np.minimum(road["v"], np.maximum(STOPS * (np.sqrt(REACTS_S ** 2 + 2 * np.maximum(free, 0.0) / STOPS) - REACTS_S), 2 * CRAWL))
            for i in range(2 * m - 1, -1, -1):                                       # and slower in time
                v[i % m] = min(v[i % m], math.sqrt(v[(i + 1) % m] ** 2 + 2 * w.gently * STEP))
            self.slower = road["v"], v
        return dict(road, v=self.slower[1], same=True)                               # the same way, only slower: the automatic gear goes on working

    def may_back_up(self, t):
        """Not while it drives around another car: that way was compared with the lines already. And not when somebody is beside us or behind us, or was a moment ago"""
        return not self.side and not self.dodges and t - self.t_beside > CLEAR_S

    def corrected(self, t, X, road):
        """Our car finds out all the time that it is a little further on, or more to the side, than it believed. The other car was seen from there: its place is corrected by just as much"""
        x, y, th, v = (float(z) for z in X[:4])
        old, self.pose = self.pose, (t, x, y, th, v)
        if not self.things or old is None or min(v, old[4]) < BACKWARDS:             # while it rolls back it believes too little of its way: then only its own place is wrong
            return
        way, a = 0.5 * (v + old[4]) * (t - old[0]), old[3] + 0.5 * turn_back(th - old[3])
        dx, dy = x - old[1] - way * math.cos(a), y - old[2] - way * math.sin(a)
        if math.hypot(dx, dy) > JUMP:                                                # not a correction: another map
            return
        for q in self.things:
            i = int((q.s % self.ring if self.ring is not None else max(q.s - self.at + road["at"] - road["s0"], 0.0)) * 2) % len(road["th"])
            c, s = math.cos(road["th"][i]), math.sin(road["th"][i])
            q.s, q.d = q.s + c * dx + s * dy, q.d - s * dx + c * dy
            if q is self.watched:
                self.fix = [self.fix[0] + c * dx + s * dy, self.fix[1] - s * dx + c * dy]

    def sort_in(self, t, q, lane, road):
        """Is it one of those that are known?"""
        found = None if q.get("age", 0.0) > 0 else self.on_road(q, lane, road)       # age: the eyes only remember it, they do not see it in this picture
        if found is None:
            return
        s, d, half, err, edge = found
        self.things = [z for z in self.things if z.kind == "car" or abs(z.s - s) > LONG or abs(z.d - d) > 2 * WIDE]      # what looked like a small thing or a person is a piece of a car
        sure = q["sure"] * (2 if "age" in q else 1)                                  # they have already waited until it was sure
        old = min(self.things, key=lambda z: z.far_from(s, d, edge), default=None)
        if old is not None and old.far_from(s, d, edge) < 1.0:
            old.see(s, d, half, err, sure, edge, min(float(lane.X[3]) - BACKWARDS, lane.car.cmd[-1][2] - 0x78) < 0, self.side != 0)
            return
        if old is not None and old.t_seen == t and old.n > 1:                         # that one was found in this picture already: this is another thing, or one more piece of the same
            if abs(old.s - s) < LONG + 1.0:
                return
            old = None
        if old is not None and abs(old.s - s) < 4 * GATE:                             # it is not where it should be: a wrong look, or it was something else before
            old.wrong += 1
            if old.wrong < MISSES:
                return
            self.things.remove(old)
        self.things.append(Thing(t, s, d, half, err, sure))
        new, old = self.things[-1], old if old is not None and old not in self.things else self.found_again(t, s, d)
        if old is not None:                                                          # the same car: our own place was wrong
            new.sure, new.n, new.v, new.usual, new.slow, new.top, new.low, new.high = old.sure, old.n, old.v, old.usual, old.slow, old.top, d + old.low - old.d, d + old.high - old.d
            new.P[2], new.can, new.rest = min(old.P[2] + JERKS * (t - old.t), START_ERR ** 2), old.can, old.rest

    @staticmethod
    def apart(along, aside, kind):
        """Are these two different things? For a car only the place along the road counts"""
        return abs(along) > (2 * LONG if kind == "car" else ASIDE[0]) or kind != "car" and abs(aside) > ASIDE[1]

    def sort_small(self, t, seen, lane, road):
        """Small things and people: they stand side by side, so every look belongs to the nearest one that is known, and each of them is seen once in a picture"""
        looks = [(q, *p) for q, p in ((q, self.small_one(q, lane, road)) for q in seen if not q.get("age", 0.0) > 0) if p is not None]
        far = lambda z, s, d: max(abs(s - z.s) / (SAME_SMALL[0] + 3 * math.sqrt(z.P[0])), abs(d - z.d) / (SAME_SMALL[1] + 2 * math.sqrt(z.D)))
        pairs, done, new = sorted(((far(z, s, d), i, j) for i, (_, s, d, *_) in enumerate(looks) for j, z in enumerate(self.things) if z.kind != "car"), key=lambda p: p[0]), set(), []
        for x, i, j in pairs:
            if x < 1.0 and i not in done and ("thing", j) not in done:
                q, s, d, half, err = looks[i]
                z = self.things[j]; z.kind = q["kind"]
                z.see(s, d, half, err, 2 * q["sure"], False)
                done |= {i, ("thing", j)}
        for i, (q, s, d, half, err) in enumerate(looks):
            if i in done:
                continue
            same = [z for z in self.things if z.kind == "car" and abs(z.s - s) < LONG and abs(z.d - d) < 2 * WIDE]
            if any(z.speed > CRAWL and z.n >= FEW for z in same):                    # the lamps of a car that drives there
                continue
            new.append(Thing(t, s, d, half, err, SURE if same else 2 * q["sure"], q["kind"]))
            self.things = [z for z in self.things if not any(z is k for k in same)]  # until now nobody knew what it was
        self.things += new

    def small_one(self, q, lane, road):
        """What small.py saw -> (cm along the road, cm left of its middle, half its width, how unsure both places are), or None: it is not on the road"""
        x, y, th = (float(z) for z in lane.X[:3])
        h, mid, c, s = 0.5 * (q["left"] - q["right"]), 0.5 * (q["left"] + q["right"]), math.cos(th), math.sin(th)
        a = q["ahead"] + h                                                           # it is as long as it is broad
        at, side, head = self.project(road, x + c * a - s * mid, y + s * a + c * mid, lane.at + a)
        half = min(max(h, CONE[0]) + CONE[1], CONE[2]) if q["kind"] == "object" else min(max(h, PERSON), CONE[2])
        lines, turn, far = self.width(road, at, lane), turn_back(head - th), q["ahead"] - 3.0
        if side - half > lines[0] + BESIDE or -side - half > lines[1] + BESIDE:
            return None
        c, s, a, b = abs(math.cos(turn)), abs(math.sin(turn)), ERR_AT[0] + ERR_AT[1] * far * far, ERR_SIDE[0] + ERR_SIDE[1] * far * far
        return self.at + at - lane.at, side, half, (math.hypot(a * c, b * s) + ERR_BEND[0] * s, math.hypot(a * s, b * c) + ERR_BEND[1] * s)

    def found_again(self, t, s, d):
        """Is it the one that was given up a moment ago?"""
        q, self.lost = self.lost, None
        return q if q is not None and t - q.t < LOST_S and abs(q.at(t) - s) < LOST_CM[0] + 0.5 * q.speed * (t - q.t) and abs(q.d - d) < LOST_CM[1] else None

    def on_road(self, q, lane, road):
        """What the eyes saw -> (cm along the road, cm left of its middle, half its width, how unsure both places are, does it go on beyond the edge of the picture), or None: it is not on the road.
        It is taken for a car that looks along the road: then its middle can be told from its nearest corner and its two sides"""
        x, y, th = (float(z) for z in lane.X[:3])
        c, s, mid, turn = math.cos(th), math.sin(th), 0.5 * (q["left"] + q["right"]), 0.0
        cut = (q["box"][2] >= 637) - (q["box"][0] <= 2)                              # 1 = it goes on beyond the right edge of the picture, -1 = beyond the left one
        for _ in range(2):
            a, b = abs(math.cos(turn)), abs(math.sin(turn))
            a, b = q["ahead"] + 0.5 * LONG * a + WIDE * b, 0.5 * LONG * b + WIDE * a      # its middle is so far away, and it reaches so far to each side
            if cut:                                                                  # only its side towards the middle of the picture is seen
                mid = q["left"] - b if cut > 0 else q["right"] + b
            at, side, head = self.project(road, x + c * a - s * mid, y + s * a + c * mid, lane.at + a)
            turn = turn_back(head - th)
        wide = 0.5 * (q["left"] - q["right"]) - b
        half = WIDE if cut else min(WIDE + max(wide - 0.4, 0.0), 4.0)
        lines = self.width(road, at, lane)
        if side - half > lines[0] + BESIDE or -side - half > lines[1] + BESIDE:
            return None
        far = q["ahead"] - 3.0 + 8.0 * abs(cut)
        c, s = math.cos(turn), math.sin(turn)
        a, b = ERR_AT[0] + ERR_AT[1] * far * far + FAR_LOOK[1] * max(far - FAR_LOOK[0], 0.0), ERR_SIDE[0] + ERR_SIDE[1] * far * far
        return self.at + at - lane.at, side, half, (math.hypot(a * c, b * s) + ERR_BEND[0] * abs(s), math.hypot(a * s, b * c) + ERR_BEND[1] * abs(s)), cut != 0 or q["box"][3] >= BOTTOM

    @staticmethod
    def project(road, x, y, near):
        """The place x, y on the road, about cm near along it: cm along, cm left of its middle, direction of the road there"""
        X, Y, T, S = road["x"], road["y"], road["th"], road["ring"]
        g = near + np.arange(-50, 51) * 0.5
        i = np.minimum(((g % S) * 2).astype(int), len(X) - 1) if S is not None else np.clip(((g - road["s0"]) * 2).round().astype(int), 0, len(X) - 1)
        j = int(((X[i] - x) ** 2 + (Y[i] - y) ** 2).argmin())
        g, i = float(g[j]), int(i[j])
        g += (0.5 * i - g % S + S / 2) % S - S / 2 if S is not None else road["s0"] + 0.5 * i - g
        c, s = math.cos(T[i]), math.sin(T[i])
        return g + c * (x - X[i]) + s * (y - Y[i]), -s * (x - X[i]) + c * (y - Y[i]), float(T[i])

    @staticmethod
    def width(road, at, lane):
        """cm from the middle of the road to the left and to the right line"""
        if road["ring"] is None:
            return [float(q[0]) for q in lane.width(np.array([at]), 6.0)]
        i = int(at * road["scale"] / STEP) % len(road["v"])
        return float(road["wide"][0][i]), float(road["wide"][1][i])

    def still_there(self, t, q, lane, road, step):
        """step = s since the picture before"""
        far = q.s - self.at
        if far + 0.5 * q.long < -TAIL - GONE_CM - q.further or far < 0 and t - q.t_seen > BESIDE_S:
            if q.kind != "human" and q.n >= (STOOD if q.laps else STOOD_N if q.kind == "car" else SMALL_N) and not q.speed and q.usual < STOOD_V and self.ring is not None and (not q.known or q.way < 0.5 * LOOK_CM and q.laps < 2):      # seen in this lap, or else nobody could look there
                self.stood = [z for z in self.stood if self.apart((z[0] - q.s + self.ring / 2) % self.ring - self.ring / 2, z[1] - q.d, q.kind)][-3 if q.kind == "car" else -7:] + [(q.s % self.ring, q.d, q.half, q.laps if q.known else 0, q.kind)]
            return False
        if road["ring"] is None and q.n < FIRST_SIGHT[0] and t - q.t_seen > FIRST_SIGHT[2] and far - 0.5 * q.long - NOSE > FIRST_SIGHT[1]:
            return False
        inside = self.in_sight(q, lane, road)
        if q.known and not inside:                                                   # it is known from the last lap: nobody can say yet that it is gone
            q.t_seen = t
        if not inside and far > 0 and not q.speed and (q.t_seen < t or q.known) and abs(float(lane.X[3])) < CRAWL:
            q.hid += step
        if inside and q.t_seen < t and t - q.t_seen > HIDDEN_S and q.speed and far - 0.5 * LONG - NOSE < BESIDE_CM:
            inside = not self.hold_back(q, lane, road)
        if inside and q.t_seen < t:
            stands = abs(float(lane.X[3])) < STILL[0]
            q.miss += step * (STAYED[2] if stands and self.same_view(q) else STILL[1] if stands and q.n >= FEW and not q.known and q.kind == "car" else 1.0)
            q.way += step * max(float(lane.X[3]), 0.0) if far < 38.0 else 0.0
        elif q.t_seen < t and not q.known and (self.same_view(q) or not self.side and not self.dodged and -LONG < far < SEEN[0] + (0.0 if q.kind == "car" else 1.5) and (q.n < FEW or abs(q.d - self.project(road, float(lane.X[0]), float(lane.X[1]), lane.at)[1]) < 2 * WIDE)):      # or it would have to be under our nose: there the eyes see a car, too
            q.miss += step * (STAYED[2] if q.n >= FEW else 1.0)
        if q.miss > (LOOK_S if q.known else GONE_S if q.sure >= SURE else 0.25) or q.known and q.way > LOOK_CM:
            self.lost = q if q.sure >= SURE else self.lost
            return False
        if q.slow is not None and self.moves and far > 0 and t - q.t_seen > SHORT_S:
            self.lost = q if q.sure >= SURE else self.lost
            return False
        q.done = q.done and far < NOSE + LONG                                        # it is in front of us once more
        return t - q.t_seen < (2 if q.speed else 4) * BESIDE_S

    def same_view(self, q):
        """Has our car not moved since it was seen? Then it has driven out of the picture, or else it would still be there"""
        if q.seen_from is None or self.pose is None:
            return False
        a, b = self.pose[1:4], q.seen_from
        return math.hypot(a[0] - b[0], a[1] - b[1]) < STAYED[0] and abs(turn_back(a[2] - b[2])) < STAYED[1]

    def slows(self, t, lane):
        """Another car was here a moment ago: only so fast that ours can still stop when the eyes see it"""
        return t - self.t_met < MET_S and not (lane.ring and lane.way - self.way_met > MET_LAPS * lane.ring)

    def expects(self, t):
        """Is another car on this road, so that the eyes may take it for one even if it is not whole in the picture? Behind a hairpin it is seen first at the edge of the picture, very near"""
        return t - self.t_met < MET_S

    def hold_back(self, q, lane, road):
        """Our car went past it and nobody saw it for a while. If it were as far on as it should be, it would be in the picture again: so it is slower, and still beside us. True: that can be"""
        s = q.s
        while q.s > s - NOSE - BESIDE_CM:
            q.s -= 0.5
            if not self.in_sight(q, lane, road):
                q.v = min(q.v, max(float(lane.X[3]), 0.0))
                if q is self.watched:
                    self.fix[0] += q.s - s
                return True
        q.s = s
        return False

    def in_sight(self, q, lane, road):
        """Should it be in the picture? In a hairpin it is beside it though it drives before us"""
        g, S = lane.at + q.s - self.at, road["ring"]
        i = int((g % S if S is not None else max(g - road["s0"], 0.0)) * 2) % len(road["x"])
        x, y, th = (float(z) for z in lane.X[:3])
        a, b = float(road["x"][i]) - math.sin(road["th"][i]) * q.d - x, float(road["y"][i]) + math.cos(road["th"][i]) * q.d - y
        a, b = a * math.cos(th) + b * math.sin(th), b * math.cos(th) - a * math.sin(th)
        return SEEN[0] < a < (SEEN[1] if q.kind == "car" else SEES_SMALL) and abs(b) < math.tan(SEEN[2]) * (a - 3.0)

    def next_one(self, then, s):
        """The one that our car meets next (or is just beside)"""
        q = [q for q in self.things if q.real(q.at(then) - 0.5 * q.long - s - NOSE) and not q.done and q.at(then) + 0.5 * q.long > s - TAIL - (PAST if q.kind == "car" else -0.5) - q.doubt - q.further - 1.0]
        return min(q, key=lambda q: q.at(then), default=None)

    @staticmethod
    def named(q):
        """For the screen"""
        return dict(car="CAR AHEAD", object="OBJECT AHEAD", human="HUMAN: STOP")[q.kind]

    def notes(self):
        """For the screen (car = the word) and for drive.csv; empty if nothing is there"""
        if not self.things:
            return {}
        q = min(self.things, key=lambda q: abs(q.s - self.at))
        return dict(car=self.word, car_gap=float(q.s - 0.5 * q.long - self.at - NOSE), car_v=float(q.speed), car_side=float(q.d), car_seen=q.n, **(dict(car_kind=q.kind, car_many=len(self.things)) if q.kind != "car" else {}), **(dict(car_room=float(self.room[0]), car_line=float(self.room[1])) if (self.side or self.dodges) and self.room else {}), **(self.foretells(q) if q is self.watched else {}))

    # ---- behind it
    @staticmethod
    def follow(gap, v, keep, slows=SLOWS):
        """The speed (cm/s) behind a thing that is gap cm before our nose and drives v, if keep cm are to stay"""
        d = gap - keep
        return v + (min(math.sqrt(2 * slows * d), SOFTLY * slows / SLOWS * d) if v else math.sqrt(2 * slows * d)) if d > 0 else max(v + SOFTLY * d, 0.0)

    def behind(self, then, s, plan=None, v=0.0):
        """First lap: how fast at most, s = where along the road the car is at that moment, plan = the way that it will take: (cm along the road, cm left of its middle), v = its speed"""
        s += self.laps(s)
        q = self.next_one(then, s)
        self.word = ""
        if q is None:
            self.t_first = None
            return None
        gap = q.at(then) - 0.5 * q.long - s - NOSE
        self.word = self.named(q) if gap < FAR else ""
        if q.kind == "human":                                                        # a full stop, whatever comes behind that place
            most = self.follow(gap, 0.0, STOPS_FOR, HARD)
            return most if most > CRAWL else 1.0
        if q.n < FIRST_SIGHT[0] and gap > FIRST_SIGHT[1]:
            return max(self.follow(gap, q.slowest, GAP_LEARN[int(q.slowest < CRAWL)]), CALM_V)
        self.t_first = None if q.speed > CRAWL or gap > GAP_STANDS + 8.0 else then if self.t_first is None and v < CRAWL else self.t_first
        if q.kind == "object":                                                       # drive on, past it
            room, side = self.leaves(q, plan) if plan is not None else (None, 0)
            waited = 0.0 if self.t_first is None else then - self.t_first
            if room is None and gap > CONE_FIRST[1] or room is not None and room > CONE_GOOD[0] - 0.2 or waited > CONE_WAITS:
                self.word = self.word if room is None or gap > FAR else "PASS LEFT" if side > 0 else "PASS RIGHT"
                return self.follow(gap, CONE_FIRST[0], CONE_FIRST[1]) if gap > CONE_FIRST[1] else CONE_FIRST[0]
        elif q.speed < CRAWL and plan is not None:                                   # it leaves enough room beside our way: slowly past it
            room, side = self.leaves(q, plan)
            if room is not None and room > (FIRST_LEAST if gap > 0.0 else TOUCH):
                self.word = "" if gap > FAR else "PASS LEFT" if side > 0 else "PASS RIGHT"
                return self.follow(gap, FIRST_V, CALM_CM) if gap > CALM_CM else FIRST_V
        keep = GAP_LEARN[int(q.slowest < CRAWL)]
        if q.slowest < CRAWL and q.hid > PEEK_S:                                     # it stands behind a place that it does not see: nearer, until it sees it
            most = self.follow(gap, 0.0, self.peeks(q))
            return min(most, PEEK_V) if most > CRAWL else 1.0
        most = self.follow(gap, q.slowest, keep)
        return most if most > CRAWL else 1.0

    @staticmethod
    def peeks(q):
        """It has stood for a while behind a thing that is out of the picture: up to so many cm before it (less than 0: through the place where it is believed to be)"""
        return PEEK - PEEK_ON[1] * max(q.hid - PEEK_S - PEEK_ON[0], 0.0)

    @staticmethod
    def leaves(q, plan):
        """So much room is between the thing and our car when it drives this way (cm), and on which side of it we are then (1 = left). None: our way does not come to it yet"""
        long = 0.5 * (LONG + q.long)
        x = np.arange(q.s - long - FIRST_CM, q.s + long + FIRST_CM, 1.0)
        x = x[(x > plan[0][0] + MIDDLE) & (x < plan[0][-1])]
        if not len(x):
            return None, 0
        d = np.interp(x, plan[0], plan[1]) - q.d
        side = 1 if d.mean() > 0 else -1
        return float((side * d).min()) - q.half - WIDE, side

    def narrow_place(self, then, s0, sides, at, side):
        """First lap: does something stand on the road before us (or beside us), and is there room for our car on one side of it? -> the numbers for Beside. sides = room to the left and to the right line at every step from s0 on;
        at, side = where our car is (cm along the road, cm left of its middle)"""
        was, self.first = self.first, 0
        q = self.next_one(then, at)
        if q is not None and q.kind == "object":
            return self.small_places(then, s0, sides, at, side)
        if q is None or q.kind == "human" or q.speed > CRAWL or q.sure < SURE or q.n < FIRST_SIGHT[0]:
            return None
        a, b = (int(math.floor((q.s + z - MIDDLE - s0) / STEP)) for z in (-LONG - FIRST_CM, LONG + FIRST_CM))
        if b < 0 or a >= len(sides[0]) - 1:
            return None
        free, waited = [], self.t_first is not None and then - self.t_first > FIRST_S
        car, line = FIRST_ROOM[int(waited)]
        for z in (1, -1):
            need = z * q.d + q.half + WIDE + car
            free.append((float(np.min(sides[z < 0][max(a, 0):b + 1])) - line - need, need))
        beside = q.s - 0.5 * LONG - at - NOSE < 0.0
        z = (1 if side > q.d else -1) if beside else was if was and free[was < 0][0] > 0.0 else 1 if free[0][0] >= free[1][0] else -1
        if free[z < 0][0] < 0.0 and not beside:
            return None
        self.first = z
        return [(a, b, z, free[z < 0][1] + min(free[z < 0][0], 0.0))]                # already beside it, and too little room: the line counts more

    # ---- small things: on, past them
    def small(self, then, s):
        """The small things that our car meets next, up to the next car or person"""
        there = [z for z in self.things if not z.done and z.real(z.at(then) - 0.5 * z.long - s - NOSE) and z.at(then) + 0.5 * z.long > s - TAIL - 0.5]
        end = min((z.at(then) for z in there if z.kind != "object"), default=1e9)
        return sorted((z for z in there if z.kind == "object" and z.s < end), key=lambda z: z.s)[:MANY]

    @staticmethod
    def choose(Z, lines, at, aside, line, apart):
        """On which side of each of them (1 = left)? Z = small things in the order in which we meet them, lines = for each of them (our planned way there, cm left of the middle of the road; cm to its left line; to its right line),
        at, aside = where our car is now, so far beside its planned way, line = our middle stays so far from the lines, apart = so much between a thing and our car (cm). -> [(price, sides, so much room is missing)], the best first"""
        out = []
        for hands in itertools.product((1, -1), repeat=len(Z)):
            need = [z.half + WIDE + apart for z in Z]
            low = [z.d + n if h > 0 else line - q[2] for z, n, q, h in zip(Z, need, lines, hands)]
            high = [q[1] - line if h > 0 else z.d - n for z, n, q, h in zip(Z, need, lines, hands)]
            price, worst, was = CONE_PRICE[2] * sum(z.hand not in (0, h) for z, h in zip(Z, hands)), 0.0, (at, aside)
            for i, z in enumerate(Z):
                near = [j for j, k in enumerate(Z) if abs(k.s - z.s) < NOSE + TAIL + z.half + k.half]      # our car is beside all of these at the same time
                a, b, mid = max(low[j] for j in near), min(high[j] for j in near), lines[i][0]
                short, off = max(a - b, 0.0), (min(max(mid, a), b) if a <= b else 0.5 * (a + b)) - mid
                price += off ** 2 + CONE_PRICE[1] * short * (1.0 + short) + CONE_PRICE[0] * ((off - was[1]) / max(z.s - was[0], 4.0)) ** 2
                worst, was = max(worst, short), (z.s, off)
            out.append((price, hands, worst))
        return sorted(out, key=lambda q: q[0])

    def small_places(self, then, s0, sides, at, side):
        """First lap: the same, before there is a planned way -> the numbers for Beside"""
        n = len(sides[0])
        Z = [z for z in self.small(then, at) if z.s - MIDDLE - s0 < (n - 2) * STEP]
        if not Z:
            return None
        waited = self.t_first is not None and then - self.t_first > FIRST_S
        apart, line = CONE_FIRST[2] if waited else APART, FIRST_ROOM[0][1]
        k = [min(max(int((z.s - MIDDLE - s0) / STEP), 0), n - 1) for z in Z]
        _, hands, short = self.choose(Z, [(0.0, float(sides[0][i]), float(sides[1][i])) for i in k], at, side, line, apart)[0]
        out = []
        for z, hand in zip(Z, hands):
            z.hand, long = hand, 0.5 * (LONG + z.long) + FIRST_CM
            a, b = (int(math.floor((z.s + q - MIDDLE - s0) / STEP)) for q in (-long, long))
            if b >= 0 and a < n - 1:
                out.append((a, b, hand, hand * z.d + z.half + WIDE + apart))
        self.first = Z[0].hand if short < 0.6 else 0
        return out or None

    def slalom(self, W, road, then, s, v, side):
        """One smooth way past the small things of the next 140 cm, slower beside them if there is little room. None: there is no good one. What comes behind them, a car or a person, is not forgotten"""
        n, c = W["n_"], W["c"]
        Z = [z for z in self.small(then, s) if z.s < W["s"][-2 * KNOT]]
        if not Z:
            return None
        k = [min(int(np.searchsorted(W["s"], z.s - MIDDLE)), n - 1) for z in Z]
        aside, best = 0.0 if side is None else side - float(W["n"][c]), None
        for _, hands, short in self.choose(Z, [(float(W["n"][i]), float(W["left"][i]), float(W["right"][i])) for i in k], s, aside, LINE, APART)[:2]:
            rows = [(z, h, self.beside(W, z, h, then, np.zeros(n), np.full(n, max(v, CRAWL)))) for z, h in zip(Z, hands)]
            rows = [(z, h, *on[:5], np.full(len(on[0]), float(h))) for z, h, on in rows if on is not None]
            if not rows:
                return None
            on = tuple(np.concatenate(q) for q in list(zip(*rows))[2:])
            P = self.judge(W, self.shape(W, W["z"], on, on[5], FIRST_ROUNDS if any(z.hand != h for z, h in zip(Z, hands)) else ROUNDS), None, (*on[:5], -99.0), on[5])
            e, _, sn, at, _ = self.bends(W, P["z"])
            mid, moved = at + MIDDLE * sn, np.abs(e) > 0.15
            moved[:c] = False
            line = np.minimum(W["left"] - mid, W["right"] + mid)
            P["line"] = float(line[moved].min()) if moved.any() else 9.0             # where the planned way is not changed, it is as near to a line as it was planned
            best = best or (P, rows, sn, at, moved, line)
            if self.enough(P, CONE_GOOD):
                break
        else:
            P, rows, sn, at, moved, line = best
            gap = rows[0][0].s - 0.5 * rows[0][0].long - s - NOSE
            if gap > 0.0 and not self.too_late(W, P, gap, v):
                return None
        for z, *_ in rows:                                                           # it can not stop before this one any more: braking beside it is of no use (28 Dec, 60.8 s: it saw the third cone 3 cm before its nose, and stood on the brake)
            gap = z.s - 0.5 * z.long - s - NOSE
            z.late = gap < 0.0 or self.too_late(W, P, gap, v) if z.late is None else z.late
        most = np.full(n, 999.0)
        for z, h, j, front, back, a, b, _ in rows:
            z.hand = h
            if z.late:
                continue
            room = float(np.minimum(h * (at[j] + W["off"][j] + front * sn[j]) - a, h * (at[j] + W["off"][j] + back * sn[j]) - b).min())
            near = (z.s - W["s"] < NOSE + CONE_CM + z.half) & (z.s - W["s"] > -TAIL - z.half)
            most[near] = np.minimum(most[near], min(np.interp(room, *CONE_V), np.interp(float(line[j].min()), *CONE_LINE) if moved[j].any() else 999.0))
        q = min((z for z in self.things if z.kind != "object" and not z.done and z.s > s and z.real(z.at(then) - s - NOSE)), key=lambda z: z.s, default=None)
        goal = self.speeds(W, P["k"], P["d"], q, then, self.keeps(q), None, most, slows=HARD if q is not None and q.kind == "human" else SLOWS)[0]
        self.z, self.dodges, self.room, self.word = (P["z"], W["i0"]), True, (P["room"], P["line"]), self.word if self.gap > FAR else "PASS LEFT" if rows[0][1] > 0 else "PASS RIGHT"
        return self.made(W, road, P, goal, rows[0][0])

    @staticmethod
    def keeps(q):
        """So far (cm) our nose stays behind it"""
        return None if q is None else STOPS_FOR if q.kind == "human" else GAP if q.slowest > CRAWL else GAP_STANDS

    def laps(self, s):
        """From cm of the lap to the cm that this file counts with"""
        return 0.0 if self.ring is None else round((self.at - s) / self.ring) * self.ring

    # ---- the way around it: numbers
    def table(self, n):
        """How the handles move the way: sideways, slope and bend at every step"""
        if n not in self.tables:
            i, f = np.divmod(np.arange(n), KNOT)
            f = f / KNOT
            B = [np.zeros((n, n // KNOT + 3)) for _ in range(3)]
            for j, q in enumerate((((1 - f) ** 3 / 6, -(1 - f) ** 2 / 2, 1 - f), ((3 * f ** 3 - 6 * f ** 2 + 4) / 6, (3 * f ** 2 - 4 * f) / 2, 3 * f - 2),
                                   ((-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, (-3 * f ** 2 + 2 * f + 1) / 2, 1 - 3 * f), (f ** 3 / 6, f ** 2 / 2, f))):
                for M, z, p in zip(B, q, (1, KNOT, KNOT ** 2)):
                    M[np.arange(n), i + j] = z / p
            self.tables[n] = B
        return self.tables[n]

    def free_part(self, n, first):
        """The same for the handles that can still be moved, and for the steps that they move"""
        if (n, first) not in self.tables:
            a = KNOT * (first - 3)
            B = [np.ascontiguousarray(q[a:, first:]) for q in self.table(n)]
            self.tables[n, first] = a, *B, W_HOME * B[0].T @ B[0] + 1e-3 * np.eye(B[0].shape[1])
        return self.tables[n, first]

    def facts(self, road):
        """Of the whole lap, once for every planned way"""
        w = road["way"]
        if self.lines is None or self.lines["way"] is not w:
            a = turn_back(w.H - w.th)
            self.lines = dict(way=w, k=w.bend, dk=0.5 * (np.roll(w.bend, -1) - np.roll(w.bend, 1)), d=w.d, n=w.side, a=a, ca=np.cos(a), turn=turn_back(np.roll(w.th, -1) - w.th) / w.space, left=np.asarray(road["wide"][0]), right=np.asarray(road["wide"][1]))
            c = w.M.shape[1]
            D = np.eye(c) - np.eye(c, k=-1)
            self.lines["M"] = w.M + ((STIFF[0] ** 4 - w.firm ** 4) * BLOCK * np.eye(c) + (STIFF[1] - w.calm) * D.T @ D)[None]
        self.lines["v"] = road["v"]
        return self.lines

    def window(self, road, s, v, side=None, a=0.0):
        """The planned way of the next 140 cm: c = the step where the car is, v0 = its speed, first = the first handle that can still be moved, off = so far beside the way that it drives now it will be at every step"""
        F, m, scale = self.facts(road), len(road["v"]), road["scale"]
        n = min(STEPS, KNOT * ((m - 14) // KNOT))
        x = s * scale / STEP
        i0 = KNOT * int((x - BACK) // KNOT)
        j = (i0 + np.arange(n)) % m
        W = {k: q[j] for k, q in F.items() if k not in ("way", "M")}
        c = int(x - i0) + 1
        W.update(i=j, n_=n, i0=i0, c=c, s=(i0 + np.arange(n)) * STEP / scale, w=road["way"], v0=v, first=c // KNOT + 3, bendy=0.0)
        W["kl"], W["kr"] = (min(q) for q in zip((W["w"].kl, W["w"].kr), (1.0 / q for q in REAL_CIRCLE), self.circle or (9.0, 9.0)))
        W["z"], W["off"] = self.carry(self.z, W), np.zeros(n)                        # the way that the car drives now
        if side is not None:
            e, _, sn, at, _ = self.bends(W, W["z"])
            f, g = np.arange(n) - (x - i0), np.arange(n)
            d, a = max(-3.0, min(3.0, side - float(np.interp(x - i0, g, at)))), max(-0.4, min(0.4, a - math.asin(float(np.interp(x - i0, g, sn)))))
            u = np.maximum(f, 0.0) * STEP / scale / BACK_ON
            W["off"] = np.exp(-u) * (d * (np.cos(u) + np.sin(u)) + a * BACK_ON * np.sin(u))
        return W

    @staticmethod
    def carry(old, W):
        """The handles of an earlier picture (handles, step where they begin), moved on with the car"""
        z = np.zeros(W["n_"] // KNOT + 3)
        if old is not None:
            k = (W["i0"] - old[1]) // KNOT
            a, b = max(k, 0), min(len(old[0]), len(z) + k)
            if b > a:
                z[a - k:b - k] = old[0][a:b]
        return z

    def bends(self, W, z):
        """The way with these handles: how far it is moved, bend, sine of its direction against the road, place of the rear axle beside the middle of the road, cm of every step"""
        B, B1, B2 = self.table(W["n_"])
        e, e1, e2, k0, d = B @ z, B1 @ z, B2 @ z, W["k"], W["d"]
        a = 1 - k0 * e
        p = d * a
        r = np.sqrt(p * p + e1 * e1)
        return e, (p * (d * d * k0 * a + e2) + d * e1 * (W["dk"] * e + 2 * k0 * e1)) / r ** 3, np.sin(W["a"] + np.arctan2(e1, p)), W["n"] + e * W["ca"], r

    def shape(self, W, z, on, side, rounds):
        """Moves the handles until the way fits: every round goes to the lowest point of the prices as they are around here"""
        w, n, first = W["w"], W["n_"], W["first"]
        a0, B, B1, B2, H0 = self.free_part(n, first)
        F, F1, F2 = (q[a0:, :first] @ z[:first] for q in self.table(n))              # what cannot be moved any more
        k0, d, dk, g0, n0, ca, left, right, off = (W[q][a0:] for q in ("k", "d", "dk", "a", "n", "ca", "left", "right", "off"))
        high, low, x, near = np.maximum(SHARE * W["kl"], k0), np.minimum(-SHARE * W["kr"], k0), z[first:].copy(), W["c"] - a0      # where the planned way is tighter already it stays as it is
        BC = B * ca[:, None]
        for _ in range(rounds):
            e, e1, e2 = F + B @ x, F1 + B1 @ x, F2 + B2 @ x
            a = 1 - k0 * e
            p = d * a
            s2 = p * p + e1 * e1
            s3 = s2 * np.sqrt(s2)
            k = (p * (d * d * k0 * a + e2) + d * e1 * (dk * e + 2 * k0 * e1)) / s3
            g = g0 + np.arctan2(e1, p)
            sn, cs = np.sin(g), np.cos(g)
            J = B * ((-d * k0 * e2 - 2 * d ** 3 * k0 * k0 * a + d * e1 * dk) / s3 + 3 * k * p * d * k0 / s2)[:, None] + B1 * (d * (dk * e + 4 * k0 * e1) / s3 - 3 * k * e1 / s2)[:, None] + B2 * (p / s3)[:, None]
            Js = B * (cs * e1 * d * k0 / s2)[:, None] + B1 * (cs * p / s2)[:, None]
            at = n0 + e * ca
            r, D = k - k0, J[1:] - J[:-1]
            over = np.maximum(k - high, 0) + np.minimum(k - low, 0)                  # more than the wheels can
            H = H0 + (J.T * (W_BEND + W_LIMIT * (over != 0))) @ J + W_TURN * D.T @ D
            q = J.T @ (W_BEND * r + W_LIMIT * over) + W_TURN * D.T @ (r[1:] - r[:-1]) + W_HOME * B.T @ e
            mid, JM = at + MIDDLE * sn, BC + MIDDLE * Js                             # our middle and the two lines
            u, o = self.press(mid - left, LINE, LINE + MORE_LINE), self.press(-mid - right, LINE, LINE + MORE_LINE)
            u[0][:near] = u[1][:near] = o[0][:near] = o[1][:near] = 0.0
            H += (JM.T * (u[1] + o[1])) @ JM
            q += JM.T @ (u[0] - o[0])
            if on is not None:                                                       # the front and the back of our car and the other one
                j = on[0] - a0
                for f, need in ((on[1], on[3]), (on[2], on[4])):
                    u = self.press(need - side * (at[j] + off[j] + f * sn[j]), APART, APART + MORE_APART)
                    JF = BC[j] + f[:, None] * Js[j]
                    H += (JF.T * u[1]) @ JF
                    q -= side * JF.T @ u[0]
            step = np.linalg.solve(H, -q)
            most = float(np.abs(step).max())
            x += step * min(1.0, 5.0 / max(most, 1e-9))
            if most < 0.03:
                break
        return np.r_[z[:first], x]

    @staticmethod
    def press(much, must, like):
        """What it costs to be too near (much = cm over the edge): (slope, how the slope grows)"""
        a, b = much + must, much + like
        return W_MUST * np.maximum(a, 0) + W_LIKE * np.maximum(b, 0), W_MUST * (a > 0) + W_LIKE * (b > 0)

    def beside(self, W, q, side, then, T, now):
        """At which steps of the way are the two cars beside each other? T, now = when our car comes to every step (s from then) and how fast. (steps; the points of our car that count there, cm before the rear axle: front, back;
        how far left (right) of the middle of the road they have to stay at least). None: nowhere"""
        f = self.foreseen(q, then, T, side)
        if f is not None:
            return self.beside_it(W, q, side, T, now, f)
        if q.speed < CRAWL:                                                          # T = 99: our car comes to rest before that. What drives is away by then, what stands is still there
            T = np.minimum(T, STAYS_S)
        gap, soon = q.at(then) + q.speed * T - W["s"], PER_V * np.minimum(np.abs(now - q.speed), 60.0) + PER_BEND * np.minimum(np.abs(W["turn"]), 0.15) + q.doubt + (min(UNSURE[0] + UNSURE[1] * q.speed, UNSURE[2]) * np.minimum(T, 3.0) if q.speed > CRAWL else 0.0)
        most = gap + (q.most - q.speed) * T + q.further                              # there it is if it drives as fast as it can
        if q.kind == "car" and q.speed < CRAWL and not q.again:
            most = most + np.where(W["left" if side > 0 else "right"] - side * q.d - q.half - WIDE - LINE > WIDE_ROAD[0], DRIVES_OFF, 0.0)
        on = np.nonzero((gap - 0.5 * q.long < NOSE + BEFORE + soon) & (most + 0.5 * q.long > -TAIL - BEHIND - soon) & (T < 90))[0]
        on = on[on >= W["c"]]
        if not len(on):
            return None
        end = float(gap[-1]) - 0.5 * q.long - NOSE                                   # the gap where the look ahead ends, less than 0 = so far beside it by then
        gap, soon, turn = gap[on], soon[on], W["turn"][on]
        front = np.clip(most[on] + 0.5 * q.long + BEHIND + soon, -TAIL, NOSE)
        back = np.clip(gap - 0.5 * q.long - BEFORE - soon, -TAIL, NOSE)
        out = np.maximum(side * turn, 0)                                             # in a bend the corners of a straight car stick out
        need = side * q.d + q.nearer(side) + q.half + WIDE + 0.5 * (0.5 * q.long) ** 2 * np.maximum(-side * turn, 0) + BENDY * np.minimum(np.abs(turn), 0.12)
        if q.speed > CRAWL:
            need = need + np.clip(WIDE_ROAD[1] * (W["left" if side > 0 else "right"][on] - need - LINE - WIDE_ROAD[0]), 0.0, WIDE_ROAD[2])
        return on, front, back, need + 0.5 * out * front ** 2, need + 0.5 * out * back ** 2, end

    def judge(self, W, z, q=None, on=None, side=0):
        """How good is this way: room = the least room between the cars, line = from our middle to a line, bend = how much of the tightest bend it needs; clear = steps where our nose is beside the other car, not behind it"""
        e, k, sn, at, d = self.bends(W, z)
        mid, c, w = at + MIDDLE * sn, W["c"], W["w"]
        P = dict(z=z, e=e, k=k, d=d, room=9.0, side=side, ends=True, clear=None, line=float(np.minimum(W["left"] - mid, W["right"] + mid)[c:].min()), bend=float((np.maximum(k / W["kl"], -k / W["kr"]) * (np.abs(k - W["k"]) > 0.003))[c:].max()))      # bend: only where it is another way than the planned one
        if on is not None:
            j = on[0]
            P["room"] = float((np.minimum(side * (at[j] + W["off"][j] + on[1] * sn[j]) - on[3], side * (at[j] + W["off"][j] + on[2] * sn[j]) - on[4]) - (on[6] if len(on) > 6 else 0.0)).min())
            P["ends"] = bool(j[-1] < W["n_"] - 2) or on[5] < ENDS                    # is it past it, or nearly, before the look ahead ends?
            P["line"] = min(P["line"], float((np.minimum(W["left"][j] - mid[j], W["right"][j] + mid[j]) - W["bendy"] * np.minimum(np.abs(W["turn"][j]), 0.12)).min()))
        if q is not None:
            P["clear"], P["near"] = side * (at + W["off"] + NOSE * sn - W.get("it", q.d)) > q.half + WIDE + 0.3, self.gap
        return P

    def speeds(self, W, k, d, q, then, keep=None, until=None, most=999.0, boost=False, slows=SLOWS):
        """The speeds for this way (goal), when the car comes to every step (T, s from then) and how fast it is there (now). keep: behind the thing q it stays so far away (cm), until this step. boost: past a car that drives"""
        w, n, c = W["w"], W["n_"], W["c"]
        top, grip = (max(w.top, min(BOOST[0] * w.top, BOOST[2])), BOOST[1] * w.grip) if boost else (w.top, w.grip)
        b = np.maximum(np.abs(k), grip / top ** 2)
        cap = np.minimum(grip / b, np.maximum(WIDER ** 2 * (FIT * np.where(k > 0, W["kl"], W["kr"]) / b - 1.0), w.crawl ** 2))
        if not boost:
            cap = np.where(np.abs(k - W["k"]) < 0.002, W["v"] ** 2, np.minimum(cap, (1.1 * W["v"]) ** 2))
        cap = np.minimum(cap, most ** 2)
        cap[-1] = min(cap[-1], W["v"][-1] ** 2)
        way = 2 * w.gently * np.r_[0.0, np.cumsum(d[:-1])]
        E = np.minimum.accumulate((cap + way)[::-1])[::-1] - way                     # slower in time
        goal, s, d = np.sqrt(np.maximum(E, 1.0)).tolist(), W["s"].tolist(), d.tolist()
        T, now, t, strong, up, until = [99.0] * n, [0.0] * n, 0.0, w.strong, w.up, n if until is None else until
        gap, vr = (q.at(then) - 0.5 * q.long - NOSE, q.slowest if keep >= GAP else max(q.speed, 0.0)) if keep is not None else (0.0, 0.0)
        ahead = self.before_us(q, then, gap, vr) if keep is not None and vr > CRAWL else None
        if keep is not None:                                                         # on the inside of a bend our way is shorter than the road: less way is left to stop, and behind a car that drives we have to be slower than it
            left, stop = np.r_[0.0, np.cumsum(d[:-1])], gap - keep
            left = (np.interp(stop, W["s"], left, right=left[-1] + max(stop - W["s"][-1], 0.0)) - left).tolist()
            inside = np.clip(np.array(d) * (n - 1) / (W["s"][-1] - W["s"][0]), INSIDE, 1.0).tolist()
        T[:c], now[:c], real = [0.0] * c, [W["v0"]] * c, max(W["v0"], 3.0)
        for i in range(c, n):
            e = goal[i]
            if keep is not None and i < until:
                free, vt = gap + vr * t - s[i], vr
                if ahead is not None:
                    j = min(int(10 * t), 30)
                    vt = ahead[1][j]
                    free = ahead[0][j] + (t - 0.1 * j) * vt - s[i]
                e = goal[i] = min(e, max(self.follow(free, vt, keep, slows) * inside[i], ROLLING[0] if free > ROLLING[1] else 0.0) if vr > CRAWL else self.follow(left[i], vr, 0.0, slows))
            if i > c:                                                                # what the car can really do
                h = 2 * d[i - 1]
                real = min(max(e, math.sqrt(max(real * real - BRAKES * h, 0.0))), math.sqrt(real * real + max(strong - real, 0.0) / up * h))
                if real < 2.0:                                                       # here it comes to rest
                    goal[i:] = [min(z, e) for z in goal[i:]]
                    break
                t += 0.5 * h / real
            T[i], now[i] = t, real
        goal[:c] = [goal[c]] * c                                                     # the step where the car is
        return np.array(goal), np.array(T), np.array(now)

    # ---- the way around it: decisions
    def way_past(self, W, q, side, then, old, tight=False):
        """A way past the thing on this side (1 = left), old = the one of an earlier picture"""
        first, drives = W["first"], q.speed > CRAWL
        z = self.carry(old, W)
        z[:first] = W["z"][:first]                                                   # what the car drives now cannot be changed any more
        calm = None if q.proved else np.where(np.abs(q.at(then) - W["s"] - 0.5 * (CALM_CM + NOSE - TAIL)) < 0.5 * (CALM_CM + NOSE + TAIL + LONG), max(CALM_V, q.speed + FASTER), 999.0)      # it stands, or nobody knows yet: near it never fast
        P, most = self.judge(W, z, q, None, side), TIGHT[1] if tight else 999.0
        most = most if calm is None else np.minimum(most, calm)
        until = self.out_at(W, P, max(self.out - W["i0"], W["c"]) if drives else W["n_"] if old is not None else W["c"])      # first out, then past it
        boost = drives and calm is None
        if drives:                                                                   # first out to the side, only then fast
            most = np.minimum(most, self.swings(W, P, q, then, side, until))
        T, now = self.speeds(W, P["k"], P["d"], q, then, CLOSE, until, most, boost, HARD)[1:]
        on = self.beside(W, q, side, then, T, now)
        P = self.judge(W, self.shape(W, z, on, side, FIRST_ROUNDS if old is None else ROUNDS), q, on, side)
        P["long"] = float(T[on[0][-1]] - T[on[0][0]]) if on is not None else 0.0     # so long they are beside each other (s)
        until = self.out_at(W, P, W["n_"])
        spare = min(P["room"] - STILL_GOOD[0], P["line"] - STILL_GOOD[1])
        if spare < NARROW and not tight:                                             # little room: slower, a car that is slow is where it wants to be
            most = np.minimum(most, max(float(np.interp(spare, (0.0, NARROW), NARROW_V[not drives])), max(q.speed, 0.0) + FASTER))
        P["goal"] = self.speeds(W, P["k"], P["d"], q, then, CLOSE, until, most, boost, HARD)[0]
        P["behind"] = until > W["c"] or not drives and spare < NARROW or calm is not None and W["v0"] > CALM_V      # then act() takes the throttle off if the car is too fast
        return P

    def swings(self, W, P, q, then, side, until):
        """How fast at most past a car that drives, while our car swings out from behind it and until it is where it wants to be? It pushed to 53 cm/s at once, swung 3 cm wider than planned, and over the line (28 Dec)"""
        c, wide = W["c"], side * float(W["off"][W["c"]]) > SWING[2]
        most = max(min(q.speed + SWING[0], SWING[1]), q.speed + SWING[3])
        if not wide and self.side == side and P["clear"][c]:                         # beside it and on its way: go
            return 999.0
        if wide:                                                                     # further out than planned: no more throttle, but never as slow as the other car: beside it is no place to stay
            most = max(W["v0"], q.speed + SWING[3]) if P["clear"][c] else min(most, max(W["v0"], q.speed + SWING[3]))
        return np.where(np.arange(W["n_"]) < max(until, c) + SWING[4], most, 999.0)

    @staticmethod
    def too_late(W, P, gap, v):
        """Can the car not stop any more behind a thing, gap cm along the road before its nose, that is v cm/s slower? On the inside of a bend its way to it is shorter than the road"""
        c, step = W["c"], W["s"][1] - W["s"][0]
        return gap * min(float(P["d"][c:c + 8].mean()) / step, 1.0) < max(v, 0.0) * ROLLS_ON + max(v, 0.0) ** 2 / (2 * BRAKES)

    @staticmethod
    def out_at(W, P, latest):
        """The step from which on our nose is beside the thing, not behind it any more"""
        z = P["clear"][W["c"]:]
        return W["c"] if P["near"] < 0 else min(W["c"] + int(z.argmax()), latest) if z.any() else latest

    @staticmethod
    def enough(P, wish):
        return P["ends"] and P["room"] >= wish[0] and P["line"] >= wish[1] and P["bend"] <= wish[2]

    def around(self, then, road, s, v, side=None, a=0.0):
        """The road for act(): the same one if nothing is in the way. s = cm along the lap, side = cm left of the middle of the road, a = direction against it"""
        s += self.laps(s)
        q = self.next_one(then, s)
        self.word, self.roll, self.gap, self.first = "", 0.0, 99.0, 0
        if q is not None:
            gap = self.gap = q.at(then) - 0.5 * q.long - s - NOSE
            self.word = self.named(q) if gap < FAR else ""
        else:
            self.rolls = self.fails = 0
        if self.z is None and self.side == 0 and (q is None or self.far_off(road, q, gap, s, v)):
            return self.free(road)
        W = self.window(road, s, v, side, a)
        W["bendy"] = BENDY_LINE if q is not None and q.speed > CRAWL else 0.0
        if q is not None and q.kind == "object" and self.side == 0:                  # small things: on, past them
            new = self.slalom(W, road, then, s, v, side)
            if new is not None:
                return new
        if q is not None and (gap < -q.long - NOSE - TAIL - PAST - q.doubt - q.further or q.speed > CRAWL and gap < -HALF and side is not None and abs(side - q.d) < q.half + WIDE):      # past it. Or our car is where it would have to be: then it is behind us
            q.done, q = True, None
        person = min((z for z in self.things if z.kind == "human" and z.s + z.half > s + NOSE - 2.0), key=lambda z: z.s, default=None)
        if person is not None and (q is None or q.kind != "object"):                 # a full stop, on the planned way, and no pass before that
            self.side, self.tried, self.bad, first = 0, {}, 0, person if q is None or gap < 0.0 or q.s > person.s else q
            self.word = self.named(first)
            return self.home(W, road, first, then)
        if q is None:
            self.side, self.word = 0, ""
            return self.home(W, road, None, then)
        waits = self.waiting(then, q, gap, v)
        if self.side == 0 and q.speed < CRAWL and gap < 0.0 and side is not None and abs(side - q.d) > q.half + WIDE - 0.5:      # it stands right beside us: past it on this side
            self.side, self.bad, self.out = 1 if side > q.d else -1, 0, W["i0"] + W["c"]      # out: when it drives off just then, way_past() asks for it. It was None: the program ended with an error (simulation, 28 Dec)
        if self.side == 0:
            anyway = self.plain(W, q, then)
            if anyway is not None and AGREE and self.knows(q):
                anyway = self.as_now(W, self.plain, q, then)
            if anyway is not None:
                self.t_behind, self.word = None, ("CAR AHEAD" if 0.0 < gap < FAR else "") if anyway == 0 else "PASS LEFT" if anyway > 0 else "PASS RIGHT"
                return self.home(W, road, None, then)
            if q.speed < CRAWL or side is None or gap > BY_NOW or abs(side - q.d) < q.half + WIDE:
                self.t_behind = then if self.t_behind is None else self.t_behind
                return self.begin(W, road, q, then, waits)
            self.side, self.bad, self.out = 1 if side > q.d else -1, 0, W["i0"] + W["c"]      # it is beside us: not behind it, that would be braking right in front of it
        drives = q.speed > CRAWL
        P = self.way_past(W, q, self.side, then, self.z, waits or not drives and gap < 0.0)
        if drives and P["long"] == 0.0 and gap < -q.long - NOSE - TAIL:                # past it, and they do not come beside each other any more: that is over, for good
            q.done, self.side, self.word = True, 0, ""
            return self.home(W, road, None, then)
        fine = self.enough(P, waits or STILL_GOOD)
        self.bad = 0 if fine else self.bad + 1
        back = gap - LATE * q.speed * max(then - q.t_seen, 0.0)                      # so far behind it may be already
        if fine or self.bad < BAD_N and gap > 4.0 or (back < -HALF if drives else P["room"] > TOUCH and self.too_late(W, P, gap, v)):      # what cannot stop any more goes on
            return self.passing(W, road, P)
        B = self.drop_back(W, q, then) if drives else None                           # it will not fit: back behind it, if that is better
        if drives and min(B["room"], B["line"] + 0.5) <= min(P["room"], P["line"] + 0.5) + 0.2 and not (gap > GIVES_UP and self.bad >= BAD_N and self.knows(q)):
            return self.passing(W, road, P)
        self.side, self.tried, self.fails = 0, {}, self.fails + (not drives)
        return self.home(W, road, q, then, B) if drives else self.begin(W, road, q, then, waits)

    def begin(self, W, road, q, then, waits):
        """Behind a thing: is there a way past it now? One side with every picture"""
        side = self.turn = -self.turn
        old, other = self.tried.get(side), self.tried.get(-side)
        if old is None:
            self.out = W["i0"] + W["c"] + int(math.sqrt(2 * math.pi * SHIFT / SMOOTH) / STEP)
        P = self.way_past(W, q, side, then, None if old is None or then - old[1] > FRESH_S else old[0], waits)
        wish = waits or GOOD
        free = P["line"] > FREE
        if q.speed > CRAWL:
            wish = GOOD[0] if free else float(np.interp(then - self.t_behind, (0.0, PATIENT[1]), PATIENT[0])), GOOD[1], 1.0
        says = self.tells() if ADVICE and q is self.watched and not waits else ("", 0.0)
        if says[0] == "WAIT" and says[1] < SOON * q.speed:
            wish = wish[0] + ADVICE, *wish[1:]
        if not waits and not free:                                                   # with free road on the other side it can still give way when it sees better where the thing is
            wish = wish[0] + min(DOUBT * max(math.sqrt(q.D) - SURE_CM, 0.0), 1.0), *wish[1:]
        good = self.enough(P, wish) and (q.speed < CRAWL or 0.0 < P["long"] < LONGEST[free])
        if good and AGREE and self.knows(q):                                         # the same rules once more, as if it went on as now
            N = self.as_now(W, self.way_past, q, side, then, (P["z"], W["i0"]))
            room = GOOD[0] if N["line"] > FREE else float(np.interp(then - self.t_behind, (0.0, PATIENT[1]), PATIENT[0])) + min(DOUBT * max(math.sqrt(q.D) - SURE_CM, 0.0), 1.0)
            good = self.enough(N, (room, GOOD[1], 1.0)) and 0.0 < N["long"] < LONGEST[N["line"] > FREE]
        score = min(P["room"], 2.5) + min(P["line"], 2.0) - 5 * max(P["bend"] - 1, 0) if good else None
        self.tried[side] = (P["z"], W["i0"]), then, score
        none = bool(waits) and score is None and (other is None or other[2] is None)
        self.n_none = self.n_none + 1 if none else 0
        if self.n_none > AGAIN:
            self.rolls = self.n_none = 0
        self.roll = next((q for q in ROLL[0][self.rolls:] if self.gap < q - 2.0), 0.0) if self.n_none > ROLL[2] or waits and self.fails > FAILS else 0.0
        if good and not self.roll and other is not None and then - other[1] < FRESH_S and (other[2] is None or other[2] <= score):
            self.side, self.bad, self.tried = side, 0, {}
            return self.passing(W, road, P)
        return self.home(W, road, q, then)

    def far_off(self, road, q, gap, s, v):
        """Is it still too far away to think about it?"""
        fast = max(v, float(road["v"][int(s * road["scale"] / STEP) % len(road["v"])]))
        return gap > NEAR and gap * fast > REACH * max(fast - q.speed, 1.0)

    def plain(self, W, q, then):
        """What happens on the planned way? 0: it does not reach it in the next 140 cm; 1 or -1: it drives past it on the left (right) with enough room anyway; None: something has to be done"""
        P = self.judge(W, W["z"])
        _, T, now = self.speeds(W, P["k"], P["d"], q, then)
        for side in (1, -1):
            on = self.beside(W, q, side, then, T, now)
            if on is None:                                                           # far enough before us, or behind us already
                gap = q.at(then) - 0.5 * q.long - W["s"][W["c"]] - NOSE
                return 0 if gap > GAP or gap < -HALF else None
            if self.judge(W, W["z"], None, on, side)["room"] > APART:
                return side
        return None

    def waiting(self, then, q, gap, v):
        """Has the car stood behind a thing for a while? Then that much room has to be enough; the longer it waits, the tighter the bends may be"""
        if q.speed > CRAWL or gap > GAP_STANDS + 8.0 and not self.rolls:             # after it has rolled back it goes on waiting
            self.t_stand = None
        elif self.t_stand is None and v < 8.0:
            self.t_stand = then
        wait = 0.0 if self.t_stand is None else then - self.t_stand
        if wait < LAST[1]:
            return None if wait < WAIT_S else TIGHT[0]
        more = min((wait - LAST[1]) / LAST[4], 1.0)
        return *(a + more * (b - a) for a, b in zip(TIGHT[0][:2], LAST[0][:2])), min(LAST[0][2] + LAST[2] * (wait - LAST[1]), LAST[3])

    # ---- the answer
    def passing(self, W, road, P):
        self.z, self.word, self.room = (P["z"], W["i0"]), "PASS LEFT" if P["side"] > 0 else "PASS RIGHT", (P["room"], P["line"])
        return self.made(W, road, P, P["goal"], P["behind"])

    def drop_back(self, W, q, then):
        """Behind the thing and back to the planned way; where the cars are still beside each other it stays on its side"""
        keep, P = GAP if q.speed > CRAWL else GAP_STANDS, self.judge(W, W["z"])
        side = 1 if W["n"][W["c"]] + P["e"][W["c"]] * W["ca"][W["c"]] + W["off"][W["c"]] > q.d else -1
        on = self.beside(W, q, side, then, *self.speeds(W, P["k"], P["d"], q, then, keep)[1:])
        return self.judge(W, self.shape(W, W["z"], on, side, ROUNDS), None, on, side)

    def home(self, W, road, q, then, P=None):
        """On the planned way or back to it; q = behind this thing, P = this way"""
        keep, most, slows = self.keeps(q), 999.0, HARD if q is not None and q.kind == "human" else SLOWS
        if keep == GAP_STANDS and q.hid > PEEK_S:
            keep, most = self.peeks(q), PEEK_V
        if self.z is None:
            return self.free(road) if q is None else self.made(W, road, None, self.speeds(W, W["k"], W["d"], q, then, keep, None, most, slows=slows)[0], q)
        if P is None:
            P = self.judge(W, self.shape(W, W["z"], None, 0, ROUNDS)) if q is None or q.kind == "human" else self.drop_back(W, q, then)
        self.z = (P["z"], W["i0"]) if np.abs(P["e"][W["c"]:]).max() > 0.15 else None
        return self.made(W, road, P, self.speeds(W, P["k"], P["d"], q, then, keep, None, most, slows=slows)[0], q)

    def free(self, road):
        """The road as it is"""
        self.goes_on(road)
        self.last = None
        return road

    def goes_on(self, road):
        """The steering of the way before goes on calmly on this one"""
        if self.last is not None and self.last is not road["way"]:
            road["way"].extra = self.last.extra
        self.last = road["way"]
        return road

    def made(self, W, road, P, goal, behind):
        """A copy of the road with this way and these speeds. behind = act() may take the throttle off to get slower (that brakes); a thing: only if it is the reason, not a bend that comes anyway"""
        behind = goal[W["c"]] < W["v"][W["c"]] - 1.0 if isinstance(behind, Thing) else bool(behind)
        new, j, m = dict(road, behind=behind, around=P is not None), W["i"], len(road["v"])
        a, b = W["c"] - 4, W["n_"] - 6                                               # from a little behind the car to a little before the end
        new["v"] = road["v"].copy()
        new["v"][j[a:b]] = np.maximum(goal[a:b], 1.0)
        if P is not None:
            w, side, H, e = copy.copy(road["way"]), road["side"].copy(), road["way"].H[j], P["e"]
            w.X, w.Y, w.H, w.bend, w.plan = (q.copy() for q in (w.X, w.Y, w.H, w.bend, w.plan))
            w.X[j], w.Y[j] = w.X[j] - np.sin(H) * e, w.Y[j] + np.cos(H) * e
            w.H[j] = H + np.arctan2(self.table(W["n_"])[1] @ P["z"], W["d"] * (1 - W["k"] * e))
            w.bend[j], side[j] = P["k"], W["n"] + e * W["ca"]
            w.plan[j] = w.bend[(j[:, None] + BLOCKS) % m]                            # as in Line.prepare(); its other tables hardly change
            w.v, w.side, w.M, w.calm, new["side"], new["way"] = new["v"], side, self.lines["M"], STIFF[1], side, w
        return self.goes_on(new)
