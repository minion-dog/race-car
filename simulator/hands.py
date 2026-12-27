"""The visitor drives: from the keys (or the mouse) to steering and throttle, with the gears and the steering of Manual Car. sim.race uses it in the place of the driving program"""
import numpy as np

from lane import BEND, WHEEL, Car

GEARS = 20.0, 30.0, 40.0, 55.0, 70.0, 999.0                         # cm/s; the last one is all the throttle there is
BACK = 0x66, 0x62, 0x5C, 0x5C, 0x5C, 0x5C                           # throttle backwards in every gear
FULL = 0.066, 0.085                                                 # wheels all the way to the left, to the right (1/cm)
OUT_S, IN_S = 0.30, 0.12                                            # from the middle to full steering, and back (s): a short tap turns the wheels a little
GRIP = 300.0                                                        # sideways force the tyres hold (cm/s2): faster = it may turn less sharply
KICK, KICK_S = 60.0, 0.45                                           # at most so many steps more throttle when it still stands after so many seconds


class Hands:
    marks, laps, turn_given = (), 0.0, None                         # sim.race asks the driving program for these

    def __init__(self, show):
        self.show, self.car, self.gear, self.wheel, self.kick, self.go, self.since, self.last, self.begun, self.info = show, Car(), 2, 0.0, 0.0, 0, 0.0, None, False, {}

    def start(self):
        pass

    def stop(self):
        pass

    def wait(self, img, t):
        pass

    def see(self, img, t):
        """The visitor looks at the picture, not the program"""

    def seen_map(self):
        return {}

    def act(self, t):
        """The command for now: steering byte, throttle byte, word for the screen"""
        said, dt, self.last = self.show.said, 0.0 if self.last is None else min(t - self.last, 0.1), t
        self.gear, self.info = said["gear"], dict(gear=said["gear"])
        go = said["up"] - said["down"]
        if go != self.go:
            self.go, self.since = go, t
        self.begun = self.begun or go != 0
        v = max(self.show.v, 1.0)
        aim = (said["left"] - said["right"] if said["wheel"] is None else -said["wheel"])      # + = to the left
        aim *= min(1.0, GRIP / v ** 2 / FULL[aim < 0])
        rate = dt / (OUT_S if abs(aim) > abs(self.wheel) and aim * self.wheel >= 0 else IN_S)
        self.wheel += max(-rate, min(rate, aim - self.wheel))
        bend = self.wheel * FULL[self.wheel < 0]
        steer = int(round(64 + 1.28 * float(np.interp(bend, BEND[::-1], WHEEL[::-1])))) if abs(self.wheel) < 0.98 else 0x00 if self.wheel > 0 else 0xFF
        self.kick = min(self.kick + 60 * dt, KICK) if go > 0 and self.show.v < 4.0 and t - self.since > KICK_S else max(self.kick - 160 * dt, 0.0)
        gas = 0x80 if not go else BACK[self.gear - 1] if go < 0 else 0xFF if self.gear == len(GEARS) else int(max(0x8A, min(0xFF, round(self.car.gas(GEARS[self.gear - 1], bend) + self.kick))))
        return max(0, min(255, steer)), gas, "YOU DRIVE" if self.begun else "READY"
