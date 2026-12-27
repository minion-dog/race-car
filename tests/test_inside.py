"""The car stays inside the solid lines (TC-INS): R1. race_driver.py: guard(), crossing(). Moments made up without pictures, and SIMULATION: nothing here is a result of the real car.

On 27 Dec Race Car 15 drove the best races so far. Once it came 1.4 cm over a line all the same: the race began in the middle of a sharp S-turn, 7 cm beside the planned way, and the car came back to that
way without a look at the line.

Run only this file:  python -m unittest discover -s tests -p test_inside.py -v
"""

import math
import unittest

import numpy as np

import helpers  # noqa: F401  (sets the paths for the next three)
import car_model
import race_driver
import sim
from moments import knows

# =====================================================================
# CONSTANTS
# =====================================================================

BESIDE_CM, TURNED = -3.0, -0.15     # the race goes on 3 cm to the right of the middle of the road, and the car looks 9 degrees to the right (cm, rad)
PLACES = range(150, 175, 5)         # there on white board 1 (cm along the road)
FASTEST = 40.0                      # and not faster than this (cm/s)
DRIVE_S, LOOK_S = 1.2, 0.035        # it drives so long (s), and gets a new command so often

# =====================================================================
# PUBLIC
# =====================================================================


class GuardTest(unittest.TestCase):
    """In the race the car knows its road and follows its planned way."""

    def test_tc_ins_1_comes_back_without_crossing(self) -> None:
        """TC-INS-1: the car is on the wrong side of the road and looks to the line there. On its way back to the planned way its middle stays inside the line, at five places of white board 1."""
        driver, board = knows("white1")
        for _ in driver.best_way(4, driver.g):
            pass
        for begin in PLACES:
            with self.subTest(f"{begin} cm along the road"):
                self.assertLess(over_a_line(driver, board, begin), 0.0, "cm over the line")


# =====================================================================
# HELPERS
# =====================================================================


def over_a_line(driver: race_driver.RaceDriver, board: sim.Board, begin: int) -> float:
    """The real driver and the car of the simulator go on from this place for DRIVE_S. The driver knows where it is, it needs no pictures. Returns how far its middle comes over a line (cm), less than 0 = it stays inside."""
    plan = driver.plans[4]
    i = int(begin / race_driver.STEP)
    x, y, way = (float(plan[q][i]) for q in ("x", "y", "th"))
    v, t, most = min(float(plan["v"][i]), FASTEST), 1000.0, -math.inf
    car = car_model.new(x - BESIDE_CM * math.sin(way), y + BESIDE_CM * math.cos(way), way + TURNED, v=v)
    driver.running, driver.steer, driver.k_now, driver.back = True, helpers.STOP, 0.0, None                          # nothing is left of the last place
    driver.last_turn, driver.throttle = (0.0, 0.0), race_driver.Throttle(driver.throttle.push)
    driver.lane.car.cmd.clear()
    driver.lane.command(0.0, helpers.STOP, helpers.STOP)
    while t < 1000.0 + DRIVE_S:
        place = car["x"], car["y"], car["th"], car["v"], car["k"], 1.0, 1.0, 0.0
        driver.lane.at = driver.on(plan, *place[:3])[0] % plan["ring"] if most > -math.inf else float(begin)
        driver.lane.X[:], driver.lane.car.t, driver.note = place, t, (t, place, plan, v, "RACE", v, None)
        steer, gas, _ = driver.act(t)
        for _ in range(round(LOOK_S / sim.STEP)):
            car = car_model.step(car, steer, gas, sim.STEP)
        t += LOOK_S
        middle = np.array([car["x"] + sim.MIDDLE * math.cos(car["th"]), car["y"] + sim.MIDDLE * math.sin(car["th"])])
        k = int(np.hypot(*(board.mid - middle).T).argmin())
        left = float((middle - board.mid[k]) @ board.normal[k])
        most = max(most, left - float(board.half_left[k]), -left - float(board.half_right[k]))
    return most


if __name__ == "__main__":
    unittest.main()