"""What the car believes of the road in its first lap (TC-LAN): race_car/lane.py. The dashes and the solid lines in front of the car are given, no camera and no drive is needed.

Run only this file:  python -m unittest discover -s tests -p test_lane.py -v
"""

import unittest

import cv2
import numpy as np

import helpers  # noqa: F401  # sets the paths for the next three
import lane
import race_driver
from moments import GAP_CM, HALF_CM, remembers

# =====================================================================
# CONSTANTS
# =====================================================================

NOW = 1000.0                        # the clock of the car (s)
TIGHT_CM, GENTLE_CM = (12.0, 20.0), 40.0                            # radius of two tight turns and of a gentle bend (cm)
PAST_CM, MOST_BEND = 12.0, 0.04     # so far past the last dash is looked at; there the road is a guess, and it must not bend more than this (1/cm)
EXACT = 0.03                        # a direction must be right to this (rad)
WIDTH, HEIGHT, HORIZON = 640, 360, 185                              # the picture of the camera; the floor is only in the rows below the horizon
FRAME_S = 1 / 29                    # the camera of this car sends 29 pictures a second
FIRST_CM = 6.5                      # the first dash lies so far ahead of the rear axle (cm)
BEGINS = 4                          # and the car has begun with so many
WRONG = 3, -4.5                     # number of the one that is none, counted from 0: a piece of the right line. So far to the left of the row it lies (cm)
FLICKERS = 3                        # it is in every third picture only
PICTURES = 15                       # after so many pictures, half a second, the road must be right
NEAR_CM = 1.0                       # that well a place must be right (cm)
LINE_CM = 0.35                      # half the width of a solid line (cm)
STRAIGHT_CM, BEND_CM = 10.0, 9.0    # the road goes on straight for so long and then turns to the left, radius of its middle (cm)
LINE_ENDS_CM = 17.0                 # so far ahead of the rear axle the right line can be followed: there it turns, too (cm)
TURNED = 0.5                        # 18 cm further on the road has turned by 0.9. At least so much of it must be left in what the car believes (rad)
BLIND_FOR_S = 0.3                   # for so long there was no dash of its road in the picture (s)
OTHER_ROW = (12.0, 16.5, 21.0), 3.0 # another row of dashes: so far ahead of the rear axle, and so far behind the right line (cm)
DRIVES = 25                         # the car drives 1 cm from picture to picture, for so many pictures
ASTRAY = 8.0, 0.9                   # then everything that it believes more than so far ahead turns away to the left by this angle (cm, rad)
LOOKS_CM = 24                       # so far ahead of the rear axle the test looks (cm). There the wrong road lies 12 cm beside the right one, and the solid line is 6 cm beside it
SECOND_ROW_CM = 9.0                 # a road with three lanes: so far to the left of the first row of dashes the second one lies (cm)
FAR_LINE_CM, FURTHER = 15.0, 35     # a road with more room on the left: there its line lies so far from the dashes (cm). Until the car knows that it has to drive so far (cm)
LEFT, RIGHT = 0, 1                  # the two solid lines, as lane.py counts them
NOWHERE_CM = -60.0                  # so far before its first dash the car believes to be (cm)

# =====================================================================
# PUBLIC
# =====================================================================


class GuessTest(unittest.TestCase):
    """The first lap: past the last dash that it sees the road is a guess (R2, R5)."""

    def test_tc_lan_1_guesses_a_gentle_bend(self) -> None:
        """TC-LAN-1: the known road ends in the middle of a turn. Past the last dash the car guesses that it goes on to the same side, but with a bend of 0.04 at the most (radius 25 cm). A gentle bend goes on as it is.

        In 51 real first laps the road 12 cm further on lay 5.9 cm (median) beside a guess that kept the whole bend, and 4.2 cm beside this one.
        """
        for radius in (*TIGHT_CM, GENTLE_CM):
            for side in (1, -1):
                with self.subTest(radius=radius, side="left" if side > 0 else "right"):
                    at = np.arange(8) * GAP_CM
                    way = at / radius
                    own = seen(np.stack([radius * np.sin(way), side * radius * (1 - np.cos(way))], 1), 5 * GAP_CM)
                    (_, _, direction, _), known = own.path(8.0, 40.0)       # a point every half centimetre, from 8 cm behind the car on
                    last = int((8.0 + known) * 2)
                    turned = side * (direction[last + int(2 * PAST_CM)] - direction[last])
                    self.assertAlmostEqual(min(1 / radius, MOST_BEND) * PAST_CM, turned, delta=EXACT)


class FirstDashesTest(unittest.TestCase):
    """The car was just put down: the first dashes are the only thing that it knows of the road (R2, R5)."""

    def test_tc_lan_3_one_of_the_first_dashes_was_none(self) -> None:
        """TC-LAN-3: the car took a piece of the right line for the fourth dash, and that piece still flickers in the picture. The real fourth dash is in every picture: half a second later it has its place in the row.

        Until Race Car 17 only a dash behind the fourth one could be exchanged for a better one. So the road went on over the line, and the first lap began there.
        """
        row = np.stack([FIRST_CM + np.arange(8) * GAP_CM, np.zeros(8)], 1)
        begin, (wrong, left) = row[:BEGINS].copy(), WRONG
        begin[wrong, 1] = left
        own = seen(begin, -FIRST_CM)
        own.n[wrong], own.sure[wrong] = 2, 0                        # it was seen twice, and only from far
        for k in range(1, PICTURES + 1):
            dashes = np.vstack([row, begin[wrong]]) if k % FLICKERS == 0 else row
            own.see(NOW + k * FRAME_S, in_the_picture(dashes), (), two_lines(), None, 0.0, 0.0)
        self.assertLess(np.hypot(*(own.p[wrong] - row[wrong])), NEAR_CM, f"cm: {own.p.round(1).tolist()}")


class SolidLineTest(unittest.TestCase):
    """The first lap: the car follows the two solid lines from picture to picture, they say where the road goes (R2, R6)."""

    def test_tc_lan_2_line_of_the_other_side(self) -> None:
        """TC-LAN-2: in a U-turn the car followed its right line round the end of the turn, and so into the left line, the wrong way round. On the straight road behind it, it lets go of that line at once, and in the next picture it has found its own right line again.

        That was so in 3.6 % of the pictures of 51 real first laps. Until Race Car 16 the car went on following such a line.
        """
        at = np.arange(-6, 10) * GAP_CM + 27.0
        own = seen(np.stack([at, np.zeros(len(at))], 1), 27.0 - at[0])
        own.X[:3] = 0.0, 0.0, 0.0                                   # the rear axle of the car, it looks along the road
        near = (at > 5) & (at < 30)                                 # these dashes are in the picture
        x, y = at[near] - lane.AHEAD, np.zeros(near.sum())
        far = np.arange(4.0, 40.0)
        own.rim = [None, (np.stack([far[::-1], np.full(len(far), HALF_CM)], 1), NOW)]
        sides = []
        for k in (1, 2):
            own.look_down(two_lines(), np.zeros((len(x), 5)), x, y, True)
            own.follow_lines(two_lines(), x, y, np.hypot(x, y), np.flatnonzero(near), NOW + k * FRAME_S)
            sides.append([None if q is None else round(float(np.median(np.asarray(q[0])[:, 1])), 1) for q in own.rim])
        self.assertIsNone(sides[0][RIGHT], f"cm to the left of the dashes: {sides}")
        self.assertAlmostEqual(-HALF_CM, sides[1][RIGHT], delta=0.5)
        self.assertAlmostEqual(HALF_CM, sides[1][LEFT], delta=0.5)

    def test_tc_lan_9_no_road_there(self) -> None:
        """TC-LAN-9: the car believes to be 60 cm before its first dash, where it knows nothing of the road. Then there is no middle beside which a line could lie: it looks for none, and the program goes on.

        Until Race Car 25 it ended with an error there (simulation, 28 Dec): "array of sample points is empty".
        """
        at = np.arange(8) * GAP_CM
        own = seen(np.stack([at, np.zeros(len(at))], 1), NOWHERE_CM)
        x = np.arange(5.0, 25.0, GAP_CM)
        own.look_down(two_lines(), np.zeros((len(x), 5)), x, 0 * x, True)
        own.follow_lines(two_lines(), x, 0 * x, x, np.arange(len(x)), NOW + FRAME_S)
        self.assertEqual([None, None], own.rim)

    def test_tc_lan_4_a_line_that_ends_near(self) -> None:
        """TC-LAN-4: the car already knows that the road turns to the left in 10 cm. Now, three pictures long, it can follow the right line only as far as the line itself turns, and up to there it is straight. The road ahead stays a turn.

        Until Race Car 17 the straight piece of the line said that the road goes on straight up to its end, and the turn was forgotten just before the car came to it.
        """
        at = np.arange(-6, 3) * GAP_CM + 1.0                        # the dashes on the straight piece
        own = seen(np.stack([at, np.zeros(len(at))], 1), -at[0])
        cm = np.arange(STRAIGHT_CM, STRAIGHT_CM + 20.0)
        way = (cm - STRAIGHT_CM) / BEND_CM
        places = np.stack([STRAIGHT_CM + BEND_CM * np.sin(way), BEND_CM * (1 - np.cos(way))], 1)
        along = (cm - at[0]).round()
        own.fore[along.astype(int) % lane.FORE_N] = np.column_stack([places, np.full((len(cm), 1), 3.0), np.full((len(cm), 1), NOW), along])      # what it saw of the turn until now
        right = np.stack([np.arange(4.0, LINE_ENDS_CM, 0.5) - lane.AHEAD, np.full(26, -HALF_CM)], 1)
        near = np.stack([at, np.zeros(len(at))], 1)[at > 6.0]
        for k in range(1, 4):
            own.see(NOW + k * FRAME_S, in_the_picture(near), (), ink_of(right), None, 0.0, 0.0)
        (_, _, direction, _), _ = own.path(0.0, 30.0)               # a point every half centimetre
        self.assertGreater(direction[2 * 18], TURNED, "rad to the left, 18 cm ahead")

    def test_tc_lan_5_not_behind_a_line_that_it_follows(self) -> None:
        """TC-LAN-5: for a moment no dash of its road is in the picture, only a row of dashes behind the right line: a joint in the floor, or another lane. The car has followed that line all the time, so it knows that this row is not its road, and does not take it.

        Until Race Car 17 it took the only row that was there. Everything that it believed jumped over the line with it.
        """
        at = np.arange(-6, 1) * GAP_CM - 1.0                        # the last dash of its road is already under the car
        own = seen(np.stack([at, np.zeros(len(at))], 1), -at[0])
        own.t_near = NOW - BLIND_FOR_S
        own.rim[RIGHT] = np.stack([np.arange(4.0, 40.0), np.full(36, -HALF_CM)], 1), NOW
        ahead, behind = OTHER_ROW
        row = in_the_picture(np.stack([np.array(ahead), np.full(len(ahead), -HALF_CM - behind)], 1))
        own.see(NOW + FRAME_S, row, (), two_lines(), [row], 0.0, 0.0)
        self.assertGreater(own.p[:, 1].min(), -HALF_CM, f"cm to the left of its road: {own.p.round(1).tolist()}")


class WideRoadTest(unittest.TestCase):
    """Not every road is as wide on both sides of its dashes (R3, R4)."""

    def test_tc_lan_7_a_line_further_away(self) -> None:
        """TC-LAN-7: on the left side the solid line lies 15 cm from the dashes, on the right side 6 cm. After the first 35 cm the car knows both. On a usual road it finds nothing like that.

        Until Race Car 19 it took a line so far away for that of another lane, never followed it, and believed that the road ends 6 cm to the left, too.
        """
        for name, line in (("wide on the left", FAR_LINE_CM), ("usual", HALF_CM)):
            with self.subTest(name):
                driver, _ = goes_straight_on(FURTHER, left=line, measured=False)
                self.assertEqual([line > HALF_CM, False], [q is not None for q in driver.lane.open], "a side with more room")
                left, right = (float(q[0]) for q in driver.lane.width(np.array([driver.lane.at + 5.0]), HALF_CM))
                self.assertLess(max(abs(left - line), abs(right - HALF_CM)), NEAR_CM, f"cm to the left {left:.1f}, to the right {right:.1f}")

    def test_tc_lan_8_a_second_row_of_dashes(self) -> None:
        """TC-LAN-8: a road with three lanes: 9 cm to the left of the dashes that the car follows there is a second row of them, and then the line. The car knows where the second row lies, and not one of its dashes comes into its own row."""
        own = goes_straight_on(FURTHER, left=FAR_LINE_CM, others=SECOND_ROW_CM, measured=False)[0].lane
        self.assertIsNotNone(own.rows[LEFT], "it does not know the second row")
        self.assertLess(abs(own.rows[LEFT] - SECOND_ROW_CM), NEAR_CM, "cm to the left")
        self.assertIsNone(own.rows[RIGHT])
        self.assertLess(np.abs(own.p[:, 1]).max(), NEAR_CM, f"cm: {own.p.round(1).tolist()}")


class MemoryTest(unittest.TestCase):
    """The map from above of the last half metre, scan.py, against what the car believes at this moment (R2, R5)."""

    def test_tc_lan_6_the_old_road_goes_on(self) -> None:
        """TC-LAN-6: the car has driven on a straight road and seen it well. Then its dashes are lost for a moment, and what it believes leads over the left line. The road of a moment ago fits to the map of the last half metre, and the new one does not: the old road goes on. A car without that map believes the wrong road.

        The idea is the student's, 27 Dec: what the car has already understood of a turn it must not forget because of one bad picture.
        """
        for name, forgets in (("with the map", False), ("without it", True)):
            with self.subTest(name):
                driver, t = goes_straight_on()
                self.assertLess(abs(beside(driver, t)), NEAR_CM, "it did not even believe the right road before")
                leads_astray(driver.lane)
                if forgets:
                    driver.lane.new_map()
                self.assertEqual(forgets, beside(driver, t) > HALF_CM)


# =====================================================================
# HELPERS
# =====================================================================


def seen(dashes: np.ndarray, at: float) -> lane.Lane:
    """Returns the memory of a car in its first lap that has surely seen these dashes, one after the other. at = its place on the road, cm from the first dash."""
    own = lane.Lane()
    remembers(own, dashes, np.r_[0.0, np.cumsum(np.hypot(*np.diff(dashes, axis=0).T))], at)
    own.car.t = NOW
    return own


def goes_straight_on(cm: int = DRIVES, left: float = HALF_CM, others: float | None = None, measured: bool = True) -> tuple[race_driver.RaceDriver, float]:
    """The car drives on a straight road in its first lap, and every picture shows the dashes and both lines. left: so far from the dashes the left line lies (cm). others: so far to the left lies a second row of
    dashes (cm). measured: it knows already how far away the left line is. Returns the driver and the time (s)."""
    driver = race_driver.RaceDriver()
    own, driver.running = driver.lane, True
    at = np.arange(-6, 20) * GAP_CM
    remembers(own, np.stack([at[:8], np.zeros(8)], 1), at[:8] - at[0], -at[0])
    own.half[LEFT] = HALF_CM if measured else None
    ahead = np.arange(4.0, 60.0, 0.5)
    own.car.t, own.X[3], ink = NOW, 1 / FRAME_S, two_lines() if left == HALF_CM else ink_of(*(np.stack([ahead, np.full(len(ahead), y)], 1) for y in (left, -HALF_CM)))
    for k in range(1, cm + 1):
        t, near = NOW + k * FRAME_S, at[(at - k > 7.0) & (at - k < 40.0)] - k
        rows = [np.stack([near, np.full(len(near), y)], 1) for y in (0.0, others) if y is not None]
        own.see(t, in_the_picture(np.vstack(rows)), (), ink, None, 0.0, 1.0)
        driver.road = None
        driver.follow(t, t)
    return driver, t


def leads_astray(own: lane.Lane) -> None:
    """What the car believes of the road ahead turns away to the left, and the solid lines have not shown anything."""
    (x, _), (ahead, angle) = own.X[:2], ASTRAY
    far = own.p[:, 0] > x + ahead
    along = own.p[far, 0] - x - ahead
    own.p[far] = np.stack([x + ahead + along * np.cos(angle), along * np.sin(angle)], 1)
    own.fore[:] = 0.0


def beside(driver: race_driver.RaceDriver, t: float) -> float:
    """Returns how far to the left of the right road the road lies that the driver follows now, LOOKS_CM ahead of its rear axle (cm)."""
    driver.road = None
    driver.follow(t, t)
    road = driver.road[0]
    return float(np.interp(driver.lane.X[0] + LOOKS_CM, road["x"], road["y"]))


def in_the_picture(dashes: np.ndarray) -> np.ndarray:
    """Returns these dashes as the eyes give them to lane.py: column and row in the picture, three numbers that do not matter here. dashes = cm ahead of the rear axle, cm to the left; the car looks along the road."""
    column, row = lane.picture(dashes[:, 0] - lane.AHEAD, dashes[:, 1])
    nothing = np.zeros(len(dashes))
    return np.stack([column, row, nothing, nothing, nothing], 1)


def ink_of(*lines: np.ndarray) -> np.ndarray:
    """Returns the ink in the picture of the camera when these solid lines lie on the floor. A line = its points: cm ahead of the camera, cm to the left."""
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    for points in lines:
        along = np.gradient(points[:, 0] + 1j * points[:, 1])
        beside = 1j * along / np.abs(along) * LINE_CM
        sides = [np.stack(lane.picture(points[:, 0] + q.real, points[:, 1] + q.imag), 1) for q in (beside, -beside)]
        cv2.fillPoly(ink, [np.vstack([sides[0], sides[1][::-1]]).round().astype(np.int32)], 255)
    return ink


def two_lines() -> np.ndarray:
    """Returns the ink in the picture of the camera when the car stands on a straight road: only the two solid lines."""
    column, row = np.meshgrid(np.arange(WIDTH) + 0.5, np.arange(HORIZON, HEIGHT) + 0.5)
    ahead, left = lane.floor(column, row)
    ink = np.zeros((HEIGHT, WIDTH), np.uint8)
    ink[HORIZON:] = 255 * ((ahead > 0) & (ahead < 70) & (np.abs(np.abs(left) - HALF_CM) < 0.35))
    return ink


if __name__ == "__main__":
    unittest.main()
