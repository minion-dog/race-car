"""For the tests of parking.py: a board, and beside its road (or on it) two toy cars side by side with some space between them, and the sign P. The cars are drawn as the virtual car draws them (virtual_car/toy.py)."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for q in ("race_car", "sim", "signs", "virtual_car"):
    if str(ROOT / q) not in sys.path:
        sys.path.insert(0, str(ROOT / q))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import sim  # noqa: E402
import toy  # noqa: E402

import cards  # noqa: E402


class Lot(sim.Race):
    """The two cars stand at the straightest place of the road. at = our car starts so many cm before their near sides; side = the middle of the space is so far left of the middle of the road (cm); wide = the space (cm);
    turn = they are turned so far against the road (rad); cars = how many stand there; sign = the P stands so far (cm along the road from the near sides, cm left of the middle of the road)"""

    def __init__(self, driver, seed=1, shape="Bean", at=130.0, side=-13.0, wide=6.8, turn=0.0, cars=("red", "blue"), sign=(4.0, 10.5), size=4.0, name="parking"):
        super().__init__(sim.Board(seed, shape), driver, seed)
        self.referee = False                                                                         # to park it has to leave the road
        b, c = self.board, self.camera
        i = int(12.0 / b.step)
        self.put(i - int(at / b.step))
        self.way = float(b.way[i]) + turn
        ahead, left = np.array([math.cos(self.way), math.sin(self.way)]), np.array([-math.sin(self.way), math.cos(self.way)])
        self.mouth = b.mid[i] + side * b.normal[i]
        self.wide, self.ahead, self.left = wide, ahead, left
        middles = [self.mouth + k * (wide + toy.WIDE) / 2 * left + toy.LONG / 2 * ahead for k in (1, -1)]
        self.others = [(*m, self.way) for m in middles][:len(cars)]
        paper = float(np.median(c.board[::9, ::9])) * float(c.light.mean())
        self.painters = [toy.Painter(q, light=paper, veil=10.0) for q in cars]
        further, beside, turned = c.mount
        self.upright = cards.Eye((*c.lens, turned), cards.AHEAD + further, beside)
        j = (i + int(sign[0] / b.step)) % b.n
        (x, y), way = b.mid[j] + sign[1] * b.normal[j], float(b.way[j])
        self.things = [cards.sign(name, float(x), float(y), way + math.pi, size, back="phone")] if name else []

    def shot(self, x, y, way, *more):
        img = super().shot(x, y, way, *more)
        if self.things:
            img = self.upright.put(img, (x, y, way), self.things)[0]
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for (x1, y1, way1), painter in sorted(zip(self.others, self.painters), key=lambda q: -math.hypot(q[0][0] - x, q[0][1] - y)):
            self.add(img, (x, y, way), (x1, y1, way1), painter)
        return img

    def add(self, img, ours, its, painter):
        """One standing car into the picture, as virtual_car/car_view.py does it"""
        c = self.camera
        q = complex(its[0] - ours[0], its[1] - ours[1]) * complex(math.cos(ours[2]), -math.sin(ours[2]))
        if q.real < -2.0 or abs(q) > 200:
            return
        shape = painter.shapes([(ours, its)], c.lens, c.mount)
        if painter.box(shape) is None:
            return
        more, p = c.blur[0][0] + 3, painter.around(shape)
        x0, y0 = (max(int(max(z, 0)) - more, 0) for z in p[:2])
        x1, y1 = (min(int(min(z, most)) + more, most) for z, most in zip(p[2:], (640, 360)))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        colour, cover = (cv2.GaussianBlur(z, *c.blur) for z in painter.sprite(shape, x0, y0, x1, y1))
        part = img[y0:y1, x0:x1]
        part[:] = np.clip(part * (1 - cover[..., None]) + colour * c.light[0, x0:x1, None], 0, 255).astype(np.uint8)

    def seen_from(self, x, y, way):
        """The rear axle at x, y as the true space sees it: cm behind the line of the near sides, cm left of the middle, heading against it"""
        d = np.array([x, y]) - self.mouth
        return float(d @ self.ahead), float(d @ self.left), math.remainder(way - self.way, 2 * math.pi)

    def closest(self):
        """The least space between our car and one of the two, on the whole drive (cm); less than 0 = it touched one"""
        return min((apart(toy.corners(x + toy.MIDDLE * math.cos(way), y + toy.MIDDLE * math.sin(way), way), toy.corners(*q)) for _, x, y, way, _ in self.path[::2] for q in self.others
                    if math.hypot(q[0] - x, q[1] - y) < 14.0), default=99.0)

    def stands_at(self):
        """Where it is now, as seen_from()"""
        return self.seen_from(*self.pose()[:3])


def apart(a, b):
    """The space between two rectangles (their corners as complex numbers), less than 0 = they lie over each other so far"""
    best = -99.0
    for p in (a, b):
        for i in range(4):
            n = (p[(i + 1) % 4] - p[i]) * 1j
            n /= abs(n)
            u, v = [(q * n.conjugate()).real for q in a], [(q * n.conjugate()).real for q in b]
            best = max(best, min(v) - max(u), min(u) - max(v))
    return best
