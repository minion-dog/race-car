"""Does the simulator tell the truth? (TC-SIM): sim.py. A test with a wrong simulator finds mistakes that the program does not have, and misses real ones.

Run only this file:  python -m unittest discover -s tests -p test_simulator.py -v
"""

import math
import unittest
from types import SimpleNamespace

import helpers  # noqa: F401  (sets the paths for the next one)
import sim

# =====================================================================
# CONSTANTS
# =====================================================================

SEED, SHAPE = 5801, "rectangle"
ROUNDS = 3                          # so many whole circles the car has turned when the hand comes: a circle for every lap
JUMP = math.radians(1.0)            # more than this the walls must not turn between two pictures of a car that stands
CREEP = 0x90                        # some throttle

# =====================================================================
# PUBLIC
# =====================================================================


class HandTest(unittest.TestCase):
    """A hand puts the car down somewhere else. The program reads from the walls of the room how far it turned, so the walls must not say anything wrong then."""

    def test_tc_sim_1_walls_stand_still_after_a_hand(self) -> None:
        """TC-SIM-1: after some laps a hand puts the car down again. The walls that the camera sees are not turned against the truth by that, not when the car stood before and not in the middle of a drive.

        That happened until 27 Dec: the simulator took the whole circles of the laps before for a turn that the car made in one picture. The walls jumped by up to 13 degrees right after G, although the
        car stood, and the driver lost its place through no fault of its own.
        """
        for name, driving in {"the car stood": False, "in the middle of a drive": True}.items():
            with self.subTest(name):
                race, shown = looked_at()
                race.car["th"] += ROUNDS * 2 * math.pi
                race.run(0.5)
                before = shown[-1]
                if not driving:
                    race.driver.go = False
                    race.run(0.5)
                    before = shown[-1]
                race.put(race.place + race.board.n // 2)
                del shown[:]
                if not driving:
                    race.start(0.2)
                race.run(0.15)
                self.assertGreater(len(shown), 1, "no picture after the hand")
                self.assertTrue(all(abs(off - before) < JUMP for off in shown), f"degrees: {[round(math.degrees(off - before), 1) for off in shown]}")


# =====================================================================
# HELPERS
# =====================================================================


def looked_at() -> tuple[sim.Race, list[float]]:
    """Returns a race whose driver only drives slowly straight on, and a list to which every picture adds how far its walls are turned against the truth (radians)."""
    driver = SimpleNamespace(go=True, wait=lambda *_: None, see=lambda *_: None)
    driver.act = lambda _: (0x80, CREEP if driver.go else 0x80, "RACE")
    driver.start = lambda **_: setattr(driver, "go", True)
    race, shown = sim.Race(sim.Board(SEED, SHAPE), driver, SEED), []
    race.referee = False
    race.camera.picture = lambda x, y, way, speed, bend, nod, walls_off: shown.append(walls_off)
    race.start(0.2)
    race.run(0.5)
    return race, shown


if __name__ == "__main__":
    unittest.main()
