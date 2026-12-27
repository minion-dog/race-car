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
import race_driver

# =====================================================================
# CONSTANTS
# =====================================================================

STRAIGHT, HALF_RIGHT = 0x80, 0xAD   # steering bytes: straight ahead, and the wheels half way to the right
WEAK_GAS = 0x92                     # with this throttle the table says 22 cm/s straight ahead
HELD_V, FREE_V = 6.0, 20.0          # half right with it: the real cars came to 5 to 10 cm/s. A car whose wheels do not rub would come to 20 (cm/s)
TABLE_END = 0xB4                    # the last throttle that was measured
MORE_GAS = 0xC0                     # twelve steps more
STEP_GIVES = 1.2                    # so much faster every step makes the car if it goes on like the last ones of the table (cm/s)
GOOD, WEAK = 1.0, 0.7               # battery: the table was measured with a good one, a weak one leaves 70 % of the speed
RATE = 30                           # pictures a second
LEARN_S = 3.0                       # after so long it must know it: that is one bend and a half of a warm-up lap (s)
EXACT = 3.0                         # so exactly (cm/s)
FASTEST = 80.0                      # no gear that the program chooses by itself plans more than this (cm/s)
SLOWER = 20.0                       # a car that is so much slower than its plan is too slow (cm/s)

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


class WeakBatteryTest(unittest.TestCase):
    """More throttle than the table knows (R6, R7).

    Until Race Car 12 no command had more throttle than 0xB4. The requirement changed on 27 Dec: with a weak battery the car could not reach its planned speed any more. Now the limit is 0xC8.
    """

    def test_tc_thr_3_a_car_that_is_fast_enough_gets_no_more(self) -> None:
        """TC-THR-3: a car with a good battery drives as fast as planned. It never gets more throttle than 0xB4, in no gear that the program chooses by itself."""
        for v in range(20, int(FASTEST) + 1, 5):
            with self.subTest(f"{v} cm/s"):
                self.assertLessEqual(given(GOOD, float(v), float(v)), TABLE_END)

    def test_tc_thr_4_a_car_that_is_too_slow_gets_more(self) -> None:
        """TC-THR-4: with a weak battery the car is 20 cm/s slower than its plan: it gets more than 0xB4. When it has reached a slower plan it does not."""
        self.assertGreater(given(WEAK, FASTEST, FASTEST - SLOWER), TABLE_END)
        self.assertLessEqual(given(WEAK, FASTEST / 2, FASTEST / 2), TABLE_END)

    def test_tc_thr_5_never_more_than_the_limit(self) -> None:
        """TC-THR-5: whatever the plan, the speed, the battery and the bend are: no command has more throttle than 0xC8. Also when the car believes that a step more gives nothing."""
        for power in (0.7, 0.85, 1.0, 1.35):
            for gives in (0.0, lane.ABOVE, lane.ABOVE_MOST):
                for bend in (lane.BEND[0], 0.0, lane.BEND[-1]):
                    for goal in (20.0, 60.0, 95.0):
                        for v in (0.0, 10.0, 40.0, 90.0):
                            self.assertLessEqual(given(power, goal, v, bend, gives), helpers.MOST_GAS, f"battery {power}, plan {goal} cm/s, speed {v} cm/s")

    def test_tc_thr_6_learns_what_a_step_more_gives(self) -> None:
        """TC-THR-6: the car drives straight ahead with 0xC0, twelve steps over the table. Every step gives 1.2 cm/s, or nothing at all because the motor cannot do more. After 3 seconds the program knows that speed."""
        for name, gives in {"goes on like the table": STEP_GIVES, "the motor cannot do more": 0.0}.items():
            with self.subTest(name):
                car = lane.Car()
                car.power = WEAK
                true = WEAK * (lane.SPEED[-1] + 12 * gives)
                bend = drives(car, STRAIGHT, MORE_GAS, true)
                self.assertAlmostEqual(true, car.top(MORE_GAS, bend), delta=EXACT)

    def test_tc_thr_7_next_drive_begins_anew(self) -> None:
        """TC-THR-7: what a step more gives is forgotten at the next start too."""
        learned, left = after_the_next_start(STRAIGHT, MORE_GAS, lane.SPEED[-1] + 12 * STEP_GIVES)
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


def given(power: float, goal: float, v: float, bend: float = 0.0, gives: float | None = None) -> int:
    """Returns the throttle byte after one second for a car that drives v cm/s while its plan says `goal` (cm/s). power: how strong it is. gives: what a step over the table gives, as far as it knows (cm/s)."""
    car, throttle = lane.Car(), race_driver.Throttle()
    car.power = power
    if gives is not None:
        car.above = gives
    return [throttle.byte(goal, v, car, bend, k / RATE, v) for k in range(RATE)][-1]


if __name__ == "__main__":
    unittest.main()
