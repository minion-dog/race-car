"""What the car does at a sign. No picture and no car in here, only numbers, so every rule can be tested by itself.

    rules = Rules()
    rules.see(t, cm, v, looks, ring)  every picture. t = time (s), cm = how far the car has driven, v = its speed (cm/s), looks = [(name, cm along the road from its rear axle to the sign)] in this picture,
                                    ring = how long one lap is (cm), None = not known yet.
                                    A look can also say (…, which card it is, so many cm before it the car shall stand): the same card is the same sign, also when its place was wrong at first
    rules.somebody(t)               somebody stands beside the sign PEOPLE CROSS HERE, or on the road there
    rules.most                      None = drive as you like, 0 = stand, else drive at most so fast (cm/s)
    rules.stops                     True = it brakes for a place where it has to stand
    rules.word                      what it does and why, for the screen

STOP                stands 2 seconds and goes on. The same sign counts again only after the car has passed it (so once in every lap).
NO ENTRY            stands until the sign is gone.
SPEED 20 to 100     from the sign on not faster than so many percent of the top speed of the car, until another one or END. 100 and END: as fast as it can.
PEOPLE              slow from the sign on until 30 cm behind it. If somebody stands beside the sign: stands before it until they have crossed or are gone, but not longer than 20 seconds.
BUMP                slow from the sign on until 30 cm behind it.
PARKING             slow until it is beside the sign, so that the car finds the place to park. What it does there says parking.py.
LIGHT               red (top lamp) and yellow (middle lamp): stands. Green (bottom lamp): goes. If it is too near to stop before the light, it goes on.

One look is not enough: a sign counts when 3 of the last 5 looks at this place of the road say the same.
A sign behind a bend comes into view late. Where one stood in the last lap the car comes so slowly that it can still stop (Places)."""
import math
from collections import deque

STAND = 18.0                                               # the rear axle stands so many cm before the sign (the nose is 5 cm ahead of it): nearer the sign would leave the picture
NOSE = 5.4                                                 # a speed limit begins when the nose is at the sign (cm)
KEEP_S, AGREE = 0.6, 3                                     # so many looks of the last so many seconds have to say the same
SAME, SAME_NAME = 14.0, 35.0                               # two looks at one sign differ by less than this (cm along the road); if both say the same, by less than this
PASSED, OLD_S = 2.0, 10.0                                  # so many cm behind the rear axle, or not seen for so long: the place is forgotten
STOP_S, LONGEST_S = 2.0, 5.0                               # so long it stands at a STOP sign; and never longer than this, even if the speed is measured wrong
GONE_S, HIDDEN = 3.0, (5.0, 8.0)                           # not seen for so long (s): the sign was taken away. If the car stands so many cm too far, it cannot see the sign any more: then it waits so long, a red light may still be there
STILL, NEAR = 3.0, 9.0                                     # slower than this it stands (cm/s); if it stands so near to its place it stays there (cm)
SLOWS, BRAKES, LATE_S = 130.0, 250.0, 0.17                 # so hard it brakes for a sign, so hard it can (cm/s2), and so much later a command works (s)
EASES, EARLY_S = 70.0, 0.4                                 # so softly it gets slower for a speed limit (cm/s2), and so much earlier it begins (s): it does that with a weaker throttle, not with the brake
READY, READY_CM = 45.0, 52.0                               # where a sign stood: at most so fast (cm/s), from so many cm before it on. In the virtual car a light behind a bend was read only 27 cm before the rear axle: with 58 cm/s the nose came to rest behind it
CRAWL = 9.0                                                # slower than this the car cannot drive: it stands
TOP_V, SLOWEST = 90.0, 20.0                                # 100 % (cm/s): the race program is at most so fast, in its last gear; and slower than this the car does not drive well
LIMITS = dict({"limit_%d" % q: max(q / 100 * TOP_V, SLOWEST) for q in range(20, 100, 10)}, limit_100=None, end=None)
LIGHTS = "light_red", "light_yellow", "light_green"
SLOW, SLOW_CM = dict(people=30.0, bump=26.0), 30.0          # at a warning triangle at most so fast (cm/s), from the sign on until so many cm behind it
SLOW_FROM, CROSS_STAND = dict(people=36.0, bump=NOSE), 25.0  # it is that slow already so many cm before the sign; and if somebody waits there it stands so far before it: nearer, who stands beside the sign would be at the edge of the picture
THERE_S, PATIENT_S = 1.2, 20.0                             # somebody who was not seen for so long (s) has crossed or is gone; and never wait longer than this: maybe it is a post
PARK_V, PARK_CM = 24.0, 75.0                               # near the sign PARKING at most so fast (cm/s), already so many cm before it: the two cars may stand before the sign
TOO_EARLY = 8.0                                            # it stands so far before its place (cm): that is no small mistake any more
WAITS = "no_entry", "light_red", "light_yellow"            # it stands as long as it sees one of these
SAYS = dict(stop="STOP SIGN: stands 2 s", no_entry="NO ENTRY: stands", light_red="RED LIGHT (top lamp): stands", light_yellow="YELLOW LIGHT (middle lamp): stands", light_green="GREEN LIGHT (bottom lamp): goes",
            people="PEOPLE CROSS HERE: slow", bump="BUMP: slow", parking="PARKING: looks for two cars", waits="SOMEBODY WANTS TO CROSS: waits", stood="A SIGN STOOD HERE: ready to stop", end="END OF THE LIMIT")
SAYS.update({q: "LIMIT %s %%" % q[6:] for q in LIMITS if q != "end"})


class Sign:
    """One place beside the road where a sign was seen"""

    def __init__(self, at, card=None):
        self.at, self.looks = at, deque(maxlen=5)          # so many cm the car will have driven when its rear axle is beside it; the last looks: (time, name)
        self.card, self.stand = card, STAND                # on which card or phone it is, if the driver can tell them apart; so many cm before it the rear axle stands
        self.name, self.t_seen = None, None                # which sign it is, None = not sure yet; when this one was seen last
        self.new()

    def new(self):
        self.short = 0                                     # so many looks in a row say that the car stands much too far before it
        self.stands, self.t_zero, self.t_stand, self.done = False, None, None, False      # the car will stand here; since when it is told to; since when it does; this sign has had its turn

    def far(self, name, at, card=None):
        """How far (cm) a look is from this sign, None = it is another one"""
        q = abs(at - self.at)
        if card is not None and self.card is not None:
            return q if card == self.card else None
        alike = self.looks[-1][1] == name or self.looks[-1][1] in LIGHTS and name in LIGHTS
        return q if q < (SAME_NAME if alike else SAME) else None

    def look(self, t, name, at):
        self.looks.append((t, name))
        self.at = at                                       # the newest look is the nearest and so the best one
        if (name != self.name or self.done and name in WAITS) and sum(q == name and t - s < KEEP_S for s, q in self.looks) >= AGREE:
            self.name = name                               # also when somebody shows another sign on the phone, when the light changes, or when NO ENTRY comes back
            self.new()
        if name == self.name:
            self.t_seen = t


class Places:
    """Where on the road signs stood in the last lap. Measured by the way that the car has driven, so it needs no map"""

    def __init__(self, at=()):
        self.at = list(at)                                 # so many cm the car had driven when its rear axle was beside a sign

    def again(self, cm):
        """The next drive counts its way from 0 again: the same places after the car has driven so many cm"""
        return Places(q - cm for q in self.at)

    def see(self, cm, looks):
        for name, along, *_ in looks:
            if name not in LIMITS:                         # nobody has to stop at a speed limit
                self.at = [q for q in self.at if abs(q - cm - along) > SAME_NAME] + [cm + along]

    def ahead(self, cm, ring):
        """So many cm to the next place where a sign stood, None = none is near, or nobody knows yet how long a lap is"""
        if not ring:
            return None
        self.at = [q for q in self.at if cm - q < 1.5 * ring]      # not seen in a whole lap: somebody took it away
        return min((q for q in ((q - cm) % ring for q in self.at) if 0.0 < q < READY_CM), default=None)


class Rules:
    def __init__(self, places=None):
        self.signs, self.limit, self.places = [], None, places or Places()
        self.slow, self.t_there = None, -1e9               # behind a warning triangle: (at most so fast, until the car has driven so many cm, the word); when somebody was seen beside the sign for the last time
        self.most, self.stops, self.word = None, False, ""

    def see(self, t, cm, v, looks, ring=None):
        taken = []                                         # two looks in one picture are two signs, however near to each other they stand
        for name, along, *more in looks:
            card, stand = more or (None, STAND)
            near = [(q.name != name, q.far(name, cm + along, card), i) for i, q in enumerate(self.signs) if i not in taken and q.far(name, cm + along, card) is not None]
            if not near:
                self.signs.append(Sign(cm + along, card))
            taken.append(min(near)[2] if near else len(self.signs) - 1)
            self.signs[taken[-1]].look(t, name, cm + along)
            self.signs[taken[-1]].stand = stand
        self.signs = [q for q in self.signs if q.at > cm - PASSED and t - q.looks[-1][0] < OLD_S]
        orders = [q for q in (self.order(q, t, cm, v) for q in self.signs) if q]
        if self.limit is not None:
            orders.append((LIMITS[self.limit], False, SAYS[self.limit]))
        if self.slow is not None:
            self.slow = self.slow if cm < self.slow[1] else None
            orders += [(self.slow[0], False, self.slow[2])] if self.slow else []
        self.most, self.stops, self.word = min(orders, key=lambda q: 999.0 if q[0] is None else q[0], default=(None, False, ""))
        self.places.see(cm, looks)
        if self.places.ahead(cm, ring) is not None and (self.most is None or self.most > READY):
            self.most, self.word = READY, self.word or SAYS["stood"]

    def not_ours(self, card, at):
        """This NO ENTRY belongs to another road: forget it. at = so many cm the car will have driven when it is beside it. In a quick turn the car may take one sign for two cards: so every NO ENTRY near this place goes"""
        self.signs = [q for q in self.signs if q.card != card and not (q.looks[-1][1] == "no_entry" and abs(q.at - at) < SAME_NAME)]
        self.places.at = [q for q in self.places.at if abs(q - at) > SAME_NAME]

    @property
    def parking(self):
        """Is a place to park near, and the car has not tried it yet?"""
        return any(q.name == "parking" and not q.done for q in self.signs)

    def parked(self):
        """The sign PARKING has had its turn: the car stands there, or it was no place for it"""
        for q in self.signs:
            q.done = q.done or q.name == "parking"

    def somebody(self, t):
        """Somebody stands beside the sign PEOPLE CROSS HERE"""
        self.t_there = t

    def order(self, q, t, cm, v):
        """What one sign wants: (at most so fast, does it have to stand, the word), or None"""
        if q.name is None or q.done:
            return None
        if q.name == "light_green":
            return None, False, SAYS[q.name]
        if q.name in LIMITS:
            return self.slower(q, cm, v)
        if q.name in SLOW:
            return self.warned(q, t, cm, v)
        if q.name == "parking":
            q.done = cm > q.at                             # it drove past the sign and found no place
            left = q.at - PARK_CM - cm - v * LATE_S
            return None if q.done else (math.sqrt(PARK_V ** 2 + 2 * EASES * max(left - v * EARLY_S, 0.0)), False, SAYS[q.name])
        return self.stand(q, t, cm, v)

    def slower(self, q, cm, v):
        """A speed limit counts from the sign on, and the car has slowed down when it gets there"""
        most, left = LIMITS[q.name], q.at - NOSE - cm - v * LATE_S
        if left <= 0:
            self.limit, q.done = None if most is None else q.name, True
        elif most is not None and (self.limit is None or most < LIMITS[self.limit]):
            return math.sqrt(most ** 2 + 2 * EASES * max(left - v * EARLY_S, 0.0)), False, SAYS[q.name]
        return None

    def warned(self, q, t, cm, v):
        """A warning triangle: slow from the sign on. And if somebody stands beside the one for people: stand"""
        if q.name == "people" and t - self.t_there < THERE_S and not (q.t_zero is not None and t - q.t_zero > PATIENT_S):
            q.t_seen, q.stand = t, max(q.stand, CROSS_STAND)       # the sign itself may be out of the picture meanwhile
            out = self.stand(q, t, cm, v)
            if out:
                return out[0], True, SAYS["waits"]
        q.done, most, left = False, SLOW[q.name], q.at - SLOW_FROM[q.name] - cm - v * LATE_S
        if cm > q.at - NOSE:
            self.slow, q.done = (most, q.at + SLOW_CM, SAYS[q.name]), True
            return self.slow[0], False, self.slow[2]
        return math.sqrt(most ** 2 + 2 * EASES * max(left - v * EARLY_S, 0.0)), False, SAYS[q.name]

    @staticmethod
    def stand(q, t, cm, v):
        """A sign at which it has to stand"""
        left = q.at - q.stand - cm
        if not q.stands:
            rest = cm + v * LATE_S + v * v / (2 * BRAKES)  # there it would come to rest if it braked now
            if rest > (q.at - STAND / 2 if q.name == "light_yellow" else q.at):
                return None                                # too late, it would stand behind the sign
            q.stands = True
        if q.t_stand is None and v < STILL and (left < NEAR or q.t_zero is not None):
            q.t_stand = t                                  # it stands at this sign (and not somewhere before it for another reason)
        if q.name == "stop":
            q.done = q.t_stand is not None and t - q.t_stand >= STOP_S or q.t_zero is not None and t - q.t_zero >= LONGEST_S
        else:
            q.done = t - q.t_seen > (GONE_S if left > -HIDDEN[0] else HIDDEN[1])
        if q.done:
            return None
        q.short = q.short + 1 if q.t_zero is not None and left > TOO_EARLY else 0
        if q.short >= AGREE:                               # the first looks were wrong, it stands much too far away: go on to the right place
            q.t_zero = q.t_stand = None
        most = math.sqrt(2 * SLOWS * max(left - v * LATE_S, 0.0))
        if q.t_zero is None and (most < CRAWL or q.t_stand is not None):
            q.t_zero = t                                   # from here on it stands: no more little steps, even if the sign seems to be a cm further away in the next picture
        return most if q.t_zero is None else 0.0, True, SAYS[q.name]
