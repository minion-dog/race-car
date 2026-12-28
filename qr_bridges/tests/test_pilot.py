"""Driving from card to card (TC-QRB-9 to TC-QRB-18, 24, 25 and 28 to 30): pilot.py in the simulated world of world.py.

Most drives here are quick ones: what the finder says is worked out from the places, with errors as big as those in drawn pictures. The last two are drives with drawn pictures, from the picture to the bytes.
SIMULATION: nothing here is a result of the real car."""
import math
import unittest

import numpy as np

import world
import card
import pilot

OFF = pilot.OFF


def alone(bridge: card.Bridge, far: float = 60.0) -> list:
    """One card that stands in front of the car"""
    return [(bridge, far, 0.0, math.pi)]


class RoadTest(unittest.TestCase):
    """Does it find its road?"""

    def test_tc_qrb_9_ring_for_ever(self) -> None:
        """TC-QRB-9: four cards in a ring, to the left and to the right, five cars each: for 60 seconds it drives 1, 2, 3, 4, 1, 2 and so on, at least two rounds, and never touches a card."""
        for way in ("LEFT", "RIGHT"):
            for seed in range(5):
                with self.subTest(f"{way} {seed}"):
                    rng = np.random.default_rng([seed, 1])
                    d = world.Drive(*world.ring(rng.uniform(75, 120), way, rng), seed).go().run(60)
                    self.assertEqual([k % 4 + 1 for k in range(len(d.pilot.path))], d.pilot.path)
                    self.assertGreaterEqual(len(d.pilot.path), 8)
                    self.assertTrue(d.pilot.going)
                    self.assertGreater(d.air, 1.0)

    def test_tc_qrb_10_route_with_an_end(self) -> None:
        """TC-QRB-10: ten roads by chance with five cards, left, right and straight on: it comes to all of them in the right order, stops by itself in front of the last one, and touches none."""
        for seed in range(10):
            with self.subTest(f"road {seed}"):
                d = world.Drive(*world.route(np.random.default_rng([seed, 2])), seed).go().run(100)
                self.assertEqual([1, 2, 3, 4, 5], d.pilot.path)
                self.assertEqual("FINISHED", d.pilot.word)
                self.assertEqual(OFF, d.command[1])
                self.assertGreater(d.air, 1.0)

    def test_tc_qrb_11_another_card(self) -> None:
        """TC-QRB-11: card 1 says that the next one is 2, but there stands card 7: it says so and goes on with card 7."""
        d = world.Drive([(card.Bridge(1, 2, "LEFT", False), 60, 0, math.pi), (card.Bridge(7, None, "", True), 40, 100, -math.pi / 2)], seed=3).go().run(60)
        self.assertEqual([1, 7], d.pilot.path)
        self.assertTrue(any("ANOTHER ONE THAN EXPECTED" in q[2] for q in d.words))
        self.assertEqual("FINISHED", d.pilot.word)

    def test_tc_qrb_12_only_a_number(self) -> None:
        """TC-QRB-12: a card that says only "1": it looks for the next one all around, and finds it behind the place where it came from."""
        d = world.Drive([(card.Bridge(1, None, "", False), 60, 0, math.pi), (card.Bridge(2, None, "", True), -70, 20, 0.0)], seed=4).go().run(60)
        self.assertEqual(([1, 2], "FINISHED"), (d.pilot.path, d.pilot.word))
        self.assertTrue(any("CIRCLE" in q[2] for q in d.words))

    def test_tc_qrb_13_cannot_be_read(self) -> None:
        """TC-QRB-13: a card with a spoilt code: it drives past it without touching it, says so, comes back for one more try, and then looks for another one until the 25 seconds are over. Five cars."""
        for seed in range(5):
            with self.subTest(f"car {seed}"):
                d = world.Drive(alone(None, 70), seed=seed).go().run(70)
                self.assertEqual([], d.pilot.path)
                self.assertGreaterEqual([q[1] for q in d.words].count("CARD NOT READ"), 2)
                self.assertTrue(any("BACK TO THE CARD" in q[2] for q in d.words))
                self.assertIn("NO CARD FOUND", d.pilot.text)
                self.assertGreater(d.air, 1.0)

    def test_tc_qrb_29_the_right_one(self) -> None:
        """TC-QRB-29: four roads that once went wrong after a turn: two cards were in sight and it took the wrong one, or it came to a card from the side and could not read it. Now it reads all five cards in the right order and touches none."""
        for seed in (402, 403, 415, 452):
            with self.subTest(f"road {seed}"):
                d = world.Drive(*world.route(np.random.default_rng([seed, 9])), seed).go().run(100)
                self.assertEqual(([1, 2, 3, 4, 5], "FINISHED"), (d.pilot.path, d.pilot.word))
                self.assertGreater(d.air, 1.0)

    def test_tc_qrb_25_endless_road_with_three_cards(self) -> None:
        """TC-QRB-25: an endless road with only three cards: while the car drives, somebody takes the card that it has left behind and puts it at the end of the road. Five such roads: in 60 seconds it reads 1, 2, 3, 1, 2, 3 and so on, at least 12 cards, and touches none."""
        for seed in range(5):
            with self.subTest(f"road {seed}"):
                rng, moved = np.random.default_rng([seed, 3]), [1]
                cards = [(card.Bridge(1, 2, "LEFT", False), 60.0, 0.0, math.pi)]
                for i, way in ((2, "RIGHT"), (3, "AHEAD")):
                    cards.append((card.Bridge(i, i % 3 + 1, way, False), *world.beyond(cards[-1], rng)))

                def carry(d: world.Drive) -> bool:
                    """It has just read one more card: the one before that is free"""
                    n = len(d.pilot.path)
                    if n > moved[-1]:
                        moved.append(n)
                        d.cards[(n - 2) % 3] = (d.cards[(n - 2) % 3][0], *world.beyond(d.cards[n % 3], rng))
                    return False

                d = world.Drive(cards, seed=seed).go().run(60, carry)
                self.assertEqual([k % 3 + 1 for k in range(len(d.pilot.path))], d.pilot.path)
                self.assertGreaterEqual(len(d.pilot.path), 12)
                self.assertGreater(d.air, 1.0)


class StopTest(unittest.TestCase):
    """The car must stop, whatever happens."""

    def test_tc_qrb_14_no_card(self) -> None:
        """TC-QRB-14: nothing but floor: it drives on a bit, looks around in a circle, and after 25 seconds without a card it stops and says so. SPACE and G begin a new drive."""
        d = world.Drive([], seed=6).go().run(40)
        self.assertEqual(("STOPPED", False, OFF), (d.pilot.word, d.pilot.going, d.command[1]))
        self.assertIn("NO CARD FOUND", d.pilot.text)
        self.assertAlmostEqual(1.0 + pilot.SEARCH_S, d.words[-1][0], delta=0.5)
        self.assertTrue(any("CIRCLE" in q[2] for q in d.words))
        d.pilot.go(d.t)
        self.assertGreater(d.run(2).command[1], 0x88)

    def test_tc_qrb_15_no_picture(self) -> None:
        """TC-QRB-15: no more pictures come, in the middle of a drive: 0.45 seconds after the last one the throttle is off, after 3 seconds it has stopped for good. In no drive there is throttle with an older picture, and never before the first one."""
        for seed in range(5):
            d = world.Drive(*world.ring(100), seed=seed).go().run(6)
            d.blind, last = True, d.last
            d.run(last + 0.36 - d.t)
            self.assertGreater(d.command[1], 0x88, "a short pause of the WiFi must not stop it")
            while d.t < last + 4:
                d.run(0.01)
                if d.t > last + 0.45:
                    self.assertEqual(OFF, d.command[1], f"{d.t - last:.2f} s after the last picture")
            self.assertEqual(("STOPPED", "NO PICTURE FROM THE CAR"), (d.pilot.word, d.pilot.text))
            self.assertLessEqual(d.oldest, 0.40)
        fresh = pilot.Pilot()
        fresh.go(10.0)
        self.assertEqual(OFF, fresh.drive(10.01)[1])

    def test_tc_qrb_24_frozen_video(self) -> None:
        """TC-QRB-24: the video hangs, the same picture comes again and again: that counts as no picture, the throttle goes off just as fast. With drawn pictures and with quick ones."""
        for pictures in (False, True):
            d = world.Drive(alone(card.Bridge(1, 2, "LEFT", False), 90), seed=2, pictures=pictures).go().run(1.5)
            self.assertGreater(d.command[1], 0x88)
            d.frozen, last = True, d.last
            d.run(last + 0.46 - d.t)
            self.assertEqual(OFF, d.command[1])
            d.run(1.0)
            self.assertEqual(OFF, d.command[1])
            self.assertLessEqual(d.oldest, 0.45)
            self.assertEqual(last, d.last)

    def test_tc_qrb_16_something_in_the_way(self) -> None:
        """TC-QRB-16: somebody holds the car: it gets a little more throttle, never more than the most that is allowed, and after 5 seconds it gives up and says so."""
        d = world.Drive(alone(card.Bridge(1, 2, "LEFT", False)), seed=7, power=0.0).go().run(12)
        self.assertEqual(("STOPPED", OFF), (d.pilot.word, d.command[1]))
        self.assertIn("DOES NOT MOVE", d.pilot.text)
        self.assertLess(d.words[-1][0], 9.0)
        self.assertLessEqual(max(q[2] for q in d.pilot.car.cmd), pilot.MOST_GAS)

    def test_tc_qrb_17_weak_and_crooked_cars(self) -> None:
        """TC-QRB-17: a weak car, a strong one, one whose wheels pull to the right and one that sees everything 4 degrees beside where it is: they all drive the ring and touch no card."""
        for name, own, yaw in (("weak", dict(power=0.65), 0), ("strong", dict(power=1.2), 0), ("crooked", dict(pull=1.0), 0), ("looks to the left", {}, 0.07), ("looks to the right", {}, -0.07)):
            with self.subTest(name):
                d = world.Drive(*world.ring(100), seed=8, yaw=yaw, **own).go().run(45)
                self.assertEqual([k % 4 + 1 for k in range(len(d.pilot.path))], d.pilot.path)
                self.assertGreaterEqual(len(d.pilot.path), 4)
                self.assertGreater(d.air, 1.0)


    def test_tc_qrb_30_no_jump(self) -> None:
        """TC-QRB-30: a busy laptop: only 8 pictures a second, in two bends it cannot measure how far the car turned, and at the third one the car turns half a second later than it should. The place on the map never moves further than the car drives. Once it jumped by 18 cm in one picture, and then every card stood on the map twice."""
        p, t = pilot.Pilot(), 0.0
        while t < 14:
            t, x, y = t + 0.12, *p.car.X[:2]
            p.car.cmd.append((t, 0 if 3 < t < 5 or 8 < t < 10 or t > 12 else pilot.STRAIGHT, 0x94))
            p.see(t, [], [] if 3 < t < 5.3 or 8 < t < 10.3 else [0.0 if t < 12.6 else 0.16], 5.0)
            self.assertLess(math.hypot(p.car.X[0] - x, p.car.X[1] - y), p.car.gone + 0.3, f"in the picture after {t:.1f} s")


class PictureTest(unittest.TestCase):
    """The whole chain"""

    def test_tc_qrb_18_with_pictures(self) -> None:
        """TC-QRB-18: a drive with drawn pictures, nothing worked out: from every picture finder.py says where the cards are. The car looks 20 degrees past card 1 when it begins. It drives there, reads it, turns left, reads card 2, turns right and stops in front of card 3, the last one."""
        cards = [(card.Bridge(1, 2, "LEFT", False), 65, 0, math.pi), (card.Bridge(2, 3, "RIGHT", False), 45, 95, -math.pi / 2 + 0.15), (card.Bridge(3, None, "", True), 135, 70, math.pi - 0.1)]
        d = world.Drive(cards, (0.0, 0.0, 0.35), seed=9, pictures=True, room=world.Room(9, size=(700, 700))).go().run(30)
        self.assertEqual(([1, 2, 3], "FINISHED"), (d.pilot.path, d.pilot.word))
        self.assertGreater(d.air, 1.0)
        self.assertLessEqual(d.oldest, 0.45)

    def test_tc_qrb_28_close_past_the_cards(self) -> None:
        """TC-QRB-28: five cards, always straight on, with drawn pictures: it passes four of them so near that they cover half of the picture, touches none and stops in front of the last one. On this road it once touched card 3: it had taken the card that went by for a turn of its own."""
        rng, cards = np.random.default_rng([2, 9]), []
        while {q[0].way for q in cards} != {"AHEAD", ""}:                                   # the first road by chance that is only straight on
            cards, start = world.route(rng)
        d = world.Drive(cards, start, seed=2, pictures=True, room=world.Room(2, size=(700, 700)))
        d.eye = world.Eye(coarse=2)
        d.go().run(45, lambda d: d.room_left() < -1)
        self.assertEqual(([1, 2, 3, 4, 5], "FINISHED"), (d.pilot.path, d.pilot.word))
        self.assertGreater(d.air, 1.0)


if __name__ == "__main__":
    unittest.main()
