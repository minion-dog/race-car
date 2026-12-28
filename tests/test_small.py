"""Small things on our road, and people (TC-SMA): race_car/small.py, and what race_car/other.py makes of it. These eyes are only on with the start file "... cones and people.bat" (RACE_OTHERS=1 and RACE_SMALL=1).

SIMULATION: the pictures are drawn by the test itself, as in test_other.py: a red cone, a figure with two legs, a red mark on the paper, two strokes at the far edge of the board. The first real ones were in the drive of
28 Dec, 17:28: there Race Car 25 saw the cones never and the figure only from 20 cm.

Run only this file:  python -m unittest discover -s tests -p test_small.py -v
"""

import os
import unittest
from unittest import mock

import cv2
import numpy as np

import helpers  # noqa: F401  # sets the paths for the next lines
import lane
import other
from test_other import FRAME_S, ROAD, picture

# =====================================================================
# CONSTANTS
# =====================================================================

RED, BLUE = (45, 40, 190), (110, 50, 30)                            # colours: blue, green and red part
CONE_CM, TOP_CM, HIGH_CM = 1.6, 0.5, 2.0                            # a cone: so broad at its foot, at its top, and so high (cm)
LEG_CM, GAP_CM, HIP_CM, BODY_CM = 1.1, 0.7, 2.8, 7.5                # a figure: each leg so broad, so much paper between them; so high its body begins and ends (cm)
PLACES = (18.0, 0.0), (22.0, 2.0), (26.0, -2.0), (30.0, 0.0)        # so far in front of our rear axle, and so far to the left of the middle (cm)
BESIDE = (22.0, 10.0), (26.0, -11.0)                                # and these stand behind the solid lines, which lie 6 cm beside the middle
PICTURES = 5                                                        # so many pictures our car stands there and looks
NEAR, SIDE_CM = 0.07, 1.0                                           # so well its distance must be known (a share of it), and its two sides (cm)
LOOKS = 4                                                           # a person counts after so many looks at two legs
MARK_CM = 1.6, 2.5                                                  # a red mark on the paper: so broad and so long (cm)
EDGE_CM, FLOOR, GREY = 28.0, 100.0, (95, 95, 95)                    # the board ends so far in front of our rear axle, the floor behind it is so dark, and a pencil has this colour
STROKE_CM = 0.8, 0.7, 6.0, 2.4                                      # two strokes that touch that edge: each so broad, so far apart, so long, and so far to the left of the dashes (cm)
SITS = tuple(lane.LENS)                                             # how the camera sits when the program begins
ASIDE = (22.0, 2.0), (26.0, -2.0)                                   # two places beside the dashes (cm)
FROM_CM, STEP_CM, KNOWN_CM = 46.0, 1.7, 24.0                        # our car comes from there, drives so far from picture to picture (about 50 cm/s), and knows it at the latest there (cm)

# =====================================================================
# PUBLIC
# =====================================================================


class SmallTest(unittest.TestCase):
    """Cones and people on our road (wish of 28 Dec, outside of R1 to R7)."""

    def setUp(self) -> None:
        """The program learns while it drives how its camera sits today. Tests that ran before this one have changed that, and the pictures here are drawn for a new program."""
        lane.LENS[:] = SITS

    def test_tc_sma_1_sees_a_cone(self) -> None:
        """TC-SMA-1: a red cone, 1.6 cm broad and 2 cm high, stands on the road. After five pictures our car knows that a small thing stands there: how far away it is, and where its two sides are."""
        for ahead, left in PLACES:
            with self.subTest(f"{ahead:.0f} cm away, {left:+.1f} cm to the left"):
                things = looked_at(cone(picture(None), ahead, left))
                self.assertEqual(["object"], [q["kind"] for q in things])
                self.assertLess(abs(things[0]["ahead"] - ahead), NEAR * ahead, "cm away")
                self.assertLess(max(abs(things[0]["left"] - left - CONE_CM / 2), abs(things[0]["right"] - left + CONE_CM / 2)), SIDE_CM, "its sides (cm)")

    def test_tc_sma_2_sees_a_person(self) -> None:
        """TC-SMA-2: a figure stands on the road. After five pictures our car knows that it is a person, and how far away they are."""
        for ahead, left in PLACES:
            with self.subTest(f"{ahead:.0f} cm away, {left:+.1f} cm to the left"):
                things = looked_at(figure(picture(None), ahead, left))
                self.assertEqual(["human"], [q["kind"] for q in things])
                self.assertLess(abs(things[0]["ahead"] - ahead), NEAR * ahead, "cm away")

    def test_tc_sma_6_not_before_four_looks(self) -> None:
        """TC-SMA-6: where nothing but two legs is seen, our car says "a person" after four looks. After three it does not say anything yet: the end of a line below a shoe behind the board looks like two legs, too, but only once or twice."""
        for ahead, left in ASIDE:
            img = figure(picture(None), ahead, left)
            with self.subTest(f"{ahead:.0f} cm away, {left:+.1f} cm to the left"):
                self.assertEqual([], looked_at(img, LOOKS - 1))
                self.assertEqual(["human"], [q["kind"] for q in looked_at(img, LOOKS)])

    def test_tc_sma_7_a_person_on_the_dashes(self) -> None:
        """TC-SMA-7: a figure stands in the middle of the road, on the dashes, and our car drives towards it. Between its legs, and right before its feet, there is ink and not only paper. At the latest 24 cm before it our car knows that it
        is a person.

        With the first number for the paper between two legs (less than 45 % ink) it was a car in the drawn pictures, or nothing at all."""
        for left in (-0.25, 0.0, 0.25):
            with self.subTest(f"{left:+.2f} cm to the left"):
                self.assertGreater(a_person_from(left), KNOWN_CM)

    def test_tc_sma_3_nothing_on_the_road(self) -> None:
        """TC-SMA-3: a red mark that is painted on the paper is no thing, and what stands behind the solid line, a cone or a person, is not on our road."""
        for ahead, left in PLACES:
            with self.subTest(f"a mark {ahead:.0f} cm away"):
                self.assertEqual([], looked_at(flat(picture(None), ahead, left, *MARK_CM, RED)))
        for ahead, left in BESIDE:
            for name, thing in (("cone", cone), ("figure", figure)):
                with self.subTest(f"a {name} {left:+.0f} cm beside the middle"):
                    self.assertEqual([], looked_at(thing(picture(None), ahead, left)))

    def test_tc_sma_4_strokes_at_the_far_edge(self) -> None:
        """TC-SMA-4: the board ends 28 cm in front of our car, and two strokes on the paper go up to that edge. Together with the dark floor behind it they look like two legs, but there is no paper beside them where a leg would go on. So
        there is nobody.

        On road #1 the eyes saw 14 people in one race (drive of 28 Dec, 16:40): all of them were dashes at the edge of the board."""
        img = picture(None, EDGE_CM, FLOOR)
        broad, gap, long, left = STROKE_CM
        for side in (-1, 1):
            img = flat(img, EDGE_CM - long, left + side * (broad + gap) / 2, broad, long, GREY)
        self.assertEqual([], looked_at(img))

    def test_tc_sma_5_only_with_its_start_file(self) -> None:
        """TC-SMA-5: with the start file for two cars (RACE_OTHERS=1) there are no such eyes, so nothing can be seen by mistake. With RACE_SMALL=1 there are."""
        for switch, there in (("", False), ("1", True)):
            with self.subTest(RACE_SMALL=switch), mock.patch.dict(os.environ, RACE_SMALL=switch):
                self.assertEqual(there, other.Others().small is not None)


# =====================================================================
# HELPERS
# =====================================================================


def standing(img: np.ndarray, corners: list[tuple[float, float, float]], colour: tuple[int, int, int]) -> np.ndarray:
    """Paints the outline of these corners into the picture: so far in front of our rear axle, so far to the left, so high (cm)."""
    points = np.stack(other.in_picture(np.array([(a - lane.AHEAD, b, h) for a, b, h in corners]), lane.LENS), 1)
    cv2.fillConvexPoly(img, cv2.convexHull((points * 16).astype(np.float32)).round().astype(np.int32), colour, cv2.LINE_AA, 4)
    return img


def cone(img: np.ndarray, ahead: float, left: float) -> np.ndarray:
    """A red cone stands there."""
    return standing(img, [(ahead, left + side * broad / 2, high) for side in (1, -1) for broad, high in ((CONE_CM, 0.0), (TOP_CM, HIGH_CM))], RED)


def figure(img: np.ndarray, ahead: float, left: float) -> np.ndarray:
    """A toy figure stands there: two legs, and above them a body as broad as both."""
    for side in (1, -1):
        middle = left + side * (LEG_CM + GAP_CM) / 2
        standing(img, [(ahead, middle + edge * LEG_CM / 2, high) for edge in (1, -1) for high in (0.0, HIP_CM)], BLUE)
    return standing(img, [(ahead, left + side * (LEG_CM + GAP_CM / 2), high) for side in (1, -1) for high in (HIP_CM, BODY_CM)], BLUE)


def flat(img: np.ndarray, ahead: float, left: float, broad: float, long: float, colour: tuple[int, int, int]) -> np.ndarray:
    """Something is painted on the paper: from there on so long, and so broad (cm)."""
    return standing(img, [(ahead + a, left + side * broad / 2, 0.0) for a in (0.0, long) for side in (1, -1)], colour)


def a_person_from(left: float) -> float:
    """Our car drives towards a figure that stands so far to the left of the middle (cm). Returns how far away it is when the eyes say for the first time that it is a person, 0 = never."""
    with mock.patch.dict(os.environ, RACE_SMALL="1"):
        eyes = other.Others()
    for k, ahead in enumerate(np.arange(FROM_CM, 13.0, -STEP_CM)):
        if any(q["kind"] == "human" for q in eyes.look(figure(picture(None), float(ahead), left), 1000.0 + k * FRAME_S, lane.LENS, ROAD)):
            return float(ahead)
    return 0.0


def looked_at(img: np.ndarray, pictures: int = PICTURES) -> list[dict]:
    """Our car stands and looks at this picture so many times. Returns what its eyes say about the road at the end."""
    with mock.patch.dict(os.environ, RACE_SMALL="1"):
        eyes = other.Others()
    for k in range(pictures):
        things = eyes.look(img.copy(), 1000.0 + k * FRAME_S, lane.LENS, ROAD)
    return things


if __name__ == "__main__":
    unittest.main()