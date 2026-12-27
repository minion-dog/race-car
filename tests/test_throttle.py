"""Which throttle does this car need today? (TC-THR): lane.py, class Car: learn(), held(), top() and gas(). race_driver.py: class Throttle. Unit tests, no camera, no window.

The table of the throttle was measured straight ahead, with a good battery. On 27 Dec 23 real drives of five cars showed what was missing in it. Front wheels that are turned only half way hold
the car already. With a weak throttle that is almost all of its speed: with the bytes 0x91 to 0x93 it crawled with 5 to 10 cm/s where the table says 20 to 25. And a car with a weak battery
needs more throttle than 0xB4, the last value of the table. What a step more gives there nobody has measured. So the car learns both from the floor while it drives.

The car of this file is a calculation: it comes to the speed that the test says, as slowly as a real one, and it reads its way from the floor without a mistake.

Run only this file:  python -m unittest discover -s tests -p test_throttle.py -v
"""

import math
import unittest

import helpers
import lane

# =====================================================================
# CONSTANTS
# =====================================================================

STRAIGHT, HALF_RIGHT = 0x80, 0xAD   # steering bytes: straight ahead, and the wheels half way to the right
WEAK_GAS = 0x92                     # with this throttle the table says 22 cm/s straight ahead
HELD_V, FREE_V = 6.0, 20.0          # half right with it: the real cars came to 5 to 10 cm/s. A car whose wheels do not rub would come to 20 (cm/s)
RATE = 30                           # pictures a second
LEARN_S = 3.0                       # after so long it must know it: that is one bend and a half of a warm-up lap (s)
EXACT = 3.0                         # so exactly (cm/s)

# =====================================================================
# PUBLIC
# =====================================================================


class TurnedWheelsTest(unittest.TestCase):
    """Front wheels that are turned hold the car (R6)."""

    def test_tc_thr_1_learns_what_the_wheels_hold(self) -> None:
        """TC-THR-1: the wheels are half right and the throttle is weak. The car comes to 6 cm/s, or it rolls freely with 20. After 3 seconds the program knows that speed,
        and it gives the car that is held more throttle for the same bend."""
        gas = {}
        for name, true in {"held": HELD_V, "free": FREE_V}.items():
            with self.subTest(name):
                car = lane.Car()
                bend = drives(car, HALF_RIGHT, WEAK_GAS, true)
                self.assertAlmostEqual(true, car.top(WEAK_GAS, bend), delta=EXACT)
                gas[name] = car.gas(FREE_V, bend)
        self.assertGreater(gas["held"], gas["free"] + 1, "both cars get the same throttle in this bend")

    def test_tc_thr_2_next_drive_begins_with_the_table(self) -> None:
        """TC-THR-2: the next start forgets what the wheels held: the battery, the floor or the whole car may be another one, and 3 seconds are enough to learn it again."""
        learned, left = after_the_next_start(HALF_RIGHT, WEAK_GAS, HELD_V)
        self.assertGreater(learned, EXACT / 2, "it has learned nothing, so this shows nothing")
        self.assertAlmostEqual(0.0, left, places=6)


# =====================================================================
# HELPERS
# =====================================================================


def drives(car: lane.Car, steer: int, gas: int, true: float) -> float:
    """The car drives for LEARN_S with this command. In the end it would come to `true` cm/s: it gets faster as slowly as a real car. Returns the bend that belongs to its wheels (1/cm, + = left)."""
    v, begin = 0.0, 1000.0
    car.cmd.append((begin - 1.0, steer, gas))                       # a second ago: this command works already
    car.move(begin)
    for k in range(1, int(LEARN_S * RATE) + 1):
        left = math.exp(-1 / RATE / lane.UP_S)                      # so much of what is missing to its speed is still missing after one picture
        way = true / RATE - (true - v) * lane.UP_S * (1 - left)
        v = true - (true - v) * left
        car.move(begin + k / RATE, None, way)
    return car.plan(car.t - 0.02, car.t)[-1][1]


def after_the_next_start(steer: int, gas: int, true: float) -> tuple[float, float]:
    """The car learns that it comes to `true` cm/s with this command. Then comes the next start. Returns how far its idea of that speed was from the table before it, and how far it is after it (cm/s)."""
    own, new = lane.Lane(), lane.Car()
    bend = drives(own.car, steer, gas, true)
    learned = abs(own.car.top(gas, bend) - new.top(gas, bend))
    own.restart()
    return learned, abs(own.car.top(gas, bend) - new.top(gas, bend))


if __name__ == "__main__":
    unittest.main()
