"""When was each picture taken? The time between two pictures is what the car drove: 0.04 s wrong is 2 cm at 50 cm/s, half a dash.
The camera takes 30 pictures a second and leaves out every 6th: the car drives 33, 33, 33, 33, 67 ms from one to the next. They arrive otherwise: 31, 29, 39, 30, 71 ms, so one of the five is 37 ms late.
After a hole in the WiFi (0.35 s, white board, 26 Dec) two of the five were late. When the laptop is slow, pictures are left out, and the gap says nothing any more.
So nothing is worked out from the gap: every picture has a number, counted where it arrives, also when nobody looks at it. The number says where in the rhythm of five it is, and how the car
drives and turns between the pictures says which one has the long step.

    b = Beat()
    t = b.when(t, n)      picture number n arrived at t: when was it taken? A picture that was not late keeps the time it arrived. Without n: all pictures are looked at
    b.learn(turn, way)    what the car did since the picture before (rad, cm or None): where is the long step?
"""
from collections import deque

STEP, ROUND = 1 / 30, 0.2            # s: between two pictures of the camera; five pictures with one left out
LATE_S, GAP_S = 0.037, 0.055         # until the rhythm is known: after a gap this long the picture is so late
KEEP = 25                            # so many pictures say when the undelayed ones arrive
HOLE_S = 0.3                         # no picture for so long: some may be gone for good and the numbers mean something else now. The rhythm is learned again
MOVED_S, MOVED_N = 0.02, 6           # so many in a row all later than the clock says by this much: a picture was lost on the way without a hole. The rhythm is learned again
SURE, FADE, MOST = 6.0, 0.94, 3.0    # another place of the long step must be so much more likely; older pictures count less and less; one round of five says so much at most
BAD = 5.0                            # so far from any rhythm of five: it says nothing
OLD_N, OLDER = 60, 3.0               # a rhythm that held for so many pictures: in 36 drives it only ever changed in a hole. So many times more must speak against it


class Beat:
    def __init__(self):
        self.n = self.t = None
        self.holes = 0
        self.fresh()

    def fresh(self):
        self.last, self.gaps, self.long, self.base = deque(maxlen=KEEP), [deque(maxlen=5) for _ in range(5)], None, None
        self.near, self.like, self.wait, self.age = deque(maxlen=5), [0.0] * 5, 0, 0

    def ticks(self, n):
        """s from the picture after a long step to picture n"""
        k = (n - self.long) % 5
        return ROUND * ((n - self.long - k) // 5) + STEP * k

    def when(self, t, n=None):
        n = n if n is not None else 0 if self.n is None else self.n + 1
        before, self.n = self.n, n
        gap, self.t = 0.0 if self.t is None else t - self.t, t
        if before is None or n <= before or gap > HOLE_S:
            self.holes += before is not None
            self.fresh()
            gap = 0.0
        self.last.append((n, t))
        if gap and n == before + 1:
            self.gaps[n % 5].append(gap)
        if self.long is None and not self.rhythm():
            return t - LATE_S if gap > GAP_S and n == before + 1 else t
        return self.clock(t, n)

    def rhythm(self):
        """One of the five always comes late, and the long step is the one after it. Only after a hole the way the car moves may say something else"""
        if min(map(len, self.gaps)) < 2:
            return False
        usual = [sorted(g)[len(g) // 2] for g in self.gaps]
        late = max(range(5), key=usual.__getitem__)
        if usual[late] < 0.058 or max(g for k, g in enumerate(usual) if k != late) > 0.05:
            return False
        self.like[(late + 1) % 5] += SURE / 2 if self.holes else 3 * SURE
        self.long = max(range(5), key=self.like.__getitem__)
        return True
    def clock(self, t, n):
        self.age += 1
        off = [b - self.ticks(m) for m, b in self.last]                              # the undelayed ones are the lowest
        low = min(off)
        if self.base is None or low < self.base:
            self.base = low
        elif len(off) >= MOVED_N and min(off[-MOVED_N:]) > self.base + MOVED_S:
            self.holes += 1
            self.fresh()
            self.last.append((n, t))
            return t
        else:
            self.base += min(low - self.base, 0.0005)                                # two clocks never run quite the same
        return min(self.base + self.ticks(n), t)

    def learn(self, turn, way):
        """In five pictures one after the other the long step is where it turned and drove twice as far"""
        if self.near and self.near[-1][0] != self.n - 1:
            self.near.clear()
        self.near.append((self.n, turn, way))
        if len(self.near) < 5:
            return
        self.like = [q * FADE for q in self.like]
        for k, a, b in ((1, 0.006, 0.2), (2, 0.25, 0.2)):
            x = [q[k] for q in self.near]
            if None in x:
                continue
            usual = sum(x) / 6
            s, far = (a + b * abs(usual)) ** 2, max(range(5), key=lambda j: x[j] * usual)
            if sum((z - usual * (2 if j == far else 1)) ** 2 for j, z in enumerate(x)) > BAD * s:      # the car starts, stops or is carried: that is no rhythm
                continue
            for q, z in zip(self.near, x):
                self.like[q[0] % 5] += min(max(usual * (z - usual) / s, -MOST), MOST)
        best = max(range(5), key=self.like.__getitem__)
        self.wait = self.wait + 1 if self.long is not None and self.like[best] > self.like[self.long] + SURE * (OLDER if self.age > OLD_N else 1.0) else 0
        if self.wait >= 3:
            self.long, self.base, self.wait, self.age = best, None, 0, 0
