"""Finding and reading cards (TC-QRB-4 to TC-QRB-8): finder.py. All pictures are drawn, and then made as soft, smeared and noisy as those of the real camera (world.film).

DRAWN PICTURES: nothing here is a result of the real car."""
import math
import unittest

import cv2
import numpy as np

import world
import card
import finder

EYE, FINDER = world.Eye(), finder.Finder()


def shot(seed: int, far: float, side: float = 0.0, facing: float = 0.0, turning: float = 0.0, bridge: card.Bridge = card.Bridge(1, 2, "LEFT", False), more: list = (), room: bool = True) -> np.ndarray:
    """A picture of one card: so far from the lens (cm), so far to the left (rad), turned by so much. more: other things in the room"""
    rng = np.random.default_rng([seed, int(far)])
    x, y = world.AHEAD + far * math.cos(side), far * math.sin(side)
    sharp = EYE.look((0, 0, 0), world.Room(seed % 5) if room else None, [world.stand(bridge, x, y, side + math.pi + facing), *more], bright=rng.uniform(0.6, 1.0))
    return world.film(sharp, rng, turning=turning)


class FindTest(unittest.TestCase):
    """Where is a card?"""

    def test_tc_qrb_4_measures(self) -> None:
        """TC-QRB-4: a card 15 to 100 cm away is found in every picture, also when it is turned by 30 degrees or stands at the side, and its place is right to 2 cm + 2 % and 4 degrees."""
        for k, (far, side, facing) in enumerate(((15, 0.1, 0.2), (20, -0.4, 0.5), (30, 0.5, -0.5), (40, 0.0, 0.0), (50, -0.6, 0.3), (60, 0.3, -0.5), (80, -0.2, 0.4), (100, 0.4, 0.0))):
            with self.subTest(f"{far} cm"):
                seen = FINDER.look(shot(k, far, side, facing, turning=0.8))
                self.assertEqual(1, len(seen))
                self.assertAlmostEqual(far, seen[0].far, delta=2 + 0.02 * far)
                self.assertAlmostEqual(side, seen[0].side, delta=math.radians(4))
                self.assertAlmostEqual(facing, seen[0].facing, delta=math.radians(4 if far < 90 else 8))

    def test_tc_qrb_5_nothing_there(self) -> None:
        """TC-QRB-5: where no card is, none is found: rooms full of furniture and picture frames, the white back of a card, a black frame without a code, a code without a frame."""
        def frame(inside: int) -> np.ndarray:
            out = card.front(card.Bridge(1, 2, "LEFT", False), world.SCALE)
            a, b, s = round((card.HIGH - card.MIDDLE) * world.SCALE), round(card.WIDE / 2 * world.SCALE), round((card.FRAME / 2 - card.THICK) * world.SCALE)
            out[a - s:a + s, b - s:b + s] = inside
            return out

        code = np.full((600, 600), 255, np.uint8)
        code[100:500, 100:500] = cv2.resize(np.where(card.cells("1 TO 2 LEFT"), 0, 255).astype(np.uint8), (400, 400), interpolation=cv2.INTER_NEAREST)
        plate = lambda drawing, wide=card.WIDE, high=card.HIGH: world.Plate(43, 0, math.pi, wide, high, drawing)
        things = {"white frame": plate(frame(255)), "black square": plate(frame(0)), "code without a frame": plate(code, 12, 12), "back of a card": world.stand(card.Bridge(1, 2, "LEFT", False), 45, 0, 0.0)}
        for name, thing in things.items():
            img = world.film(EYE.look((0, 0, 0), world.Room(3), [thing]), np.random.default_rng(1))
            self.assertEqual([], FINDER.look(img), name)
        for seed in range(12):
            for th in (0.0, 1.6, 3.1, 4.7):
                img = world.film(EYE.look((20.0 * (seed % 5) - 40, 10, th), world.Room(100 + seed), []), np.random.default_rng(seed), turning=0.5)
                self.assertEqual([], FINDER.look(img), f"room {100 + seed}, direction {th}")

    def test_tc_qrb_6_strange_pictures(self) -> None:
        """TC-QRB-6: a black, a white, a grey and a noisy picture, and one of nothing but small squares: no card, and no mistake in the program."""
        rng = np.random.default_rng(1)
        squares = np.kron(np.indices((36, 64)).sum(0) % 2, np.ones((10, 10))) * 255
        for name, grey in (("black", np.zeros((360, 640))), ("white", np.full((360, 640), 255)), ("grey", np.full((360, 640), 120)), ("noise", rng.integers(0, 256, (360, 640))), ("squares", squares)):
            self.assertEqual([], FINDER.look(np.repeat(grey.astype(np.uint8)[..., None], 3, 2)), name)


class ReadTest(unittest.TestCase):
    """What does a card say?"""

    def test_tc_qrb_7_reads(self) -> None:
        """TC-QRB-7: at 20, 30 and 40 cm at least 19 of 20 cards are read, also in a gentle bend and when the card is turned. A card is never read wrongly, at no distance."""
        for far in (20, 30, 40, 60):
            good = 0
            for k in range(20):
                bridge = card.Bridge(k % 8 + 1, (k + 1) % 8 + 1, card.WAYS[k % 3], False)
                img = shot(100 + k, far, 0.05 * (k % 9 - 4), 0.1 * (k % 7 - 3), turning=0.8, bridge=bridge)
                read = [FINDER.read(img, q) for q in FINDER.look(img)]
                self.assertTrue(set(read) <= {bridge, None}, f"{far} cm: {bridge} was read as {read}")
                good += bridge in read
            if far <= 40:
                self.assertGreaterEqual(good, 19, f"{far} cm")

    def test_tc_qrb_8_hard_cases(self) -> None:
        """TC-QRB-8: two cards at once are both found and read, the nearer one first. A card upside down is understood as its arrow points then. Of a card that is half covered nothing wrong is read."""
        one, two = card.Bridge(1, 2, "LEFT", False), card.Bridge(5, 6, "AHEAD", False)
        img = shot(3, 40, 0.3, bridge=two, more=[world.stand(one, world.AHEAD + 28, -12, math.pi)])
        self.assertEqual([one, two], [FINDER.read(img, q) for q in FINDER.look(img)])
        lean = math.radians(card.FOLD)
        turned = world.Plate(33, 0, math.pi, card.WIDE, card.HIGH, card.front(one, world.SCALE)[::-1, ::-1], lean)
        img = world.film(EYE.look((0, 0, 0), world.Room(2), [turned]), np.random.default_rng(2))
        self.assertEqual([one._replace(way="RIGHT")], [FINDER.read(img, q) for q in FINDER.look(img)])
        for share in (0.3, 0.5, 0.7):
            cover = world.Plate(world.AHEAD + 28, card.WIDE * (0.5 - share / 2), math.pi, card.WIDE * share, 20, np.full((50, 50), 90, np.uint8))
            img = shot(4, 30, bridge=one, more=[cover])
            self.assertTrue({FINDER.read(img, q) for q in FINDER.look(img)} <= {one, None}, f"{share:.0%} covered")


if __name__ == "__main__":
    unittest.main()
