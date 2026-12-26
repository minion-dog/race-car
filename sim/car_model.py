"""The car as a small program: it steers, speeds up, brakes and answers as late as the real one did in the drives that were measured (25 Dec 2026).

    state = new(x, y, heading)                      cm, radians, + = left; the point is the middle of the rear axle
    state = step(state, steer_byte, gas_byte, dt)   what is true dt seconds after this command

A state is a dict: x, y, th = place and direction, v = speed (cm/s, less than 0 = backwards), k = the bend that its wheels ask for now
(1/cm, + = left), t = time (s), line = the commands that are still on their way. The dead times contain the delay of the video: so the
place in a state is what the newest picture shows. On a straight the car is quick, in its tightest bends only about half of the speed is
left. The real car is a bit stronger or weaker from second to second, and its front wheels never come back to exactly the same place: that
is wander and play, the only two things here that need random numbers.

Backwards it was only measured for a moment: about 20 cm/s after a quarter of a second. Here it is as strong backwards as forwards."""

import math

import numpy as np

# =====================================================================
# CONSTANTS (measured)
# =====================================================================

DEAD_STEER, WHEELS = 0.135, 0.02    # s: the wheels begin to move, and then how long they need
DEAD_GAS, UP, DOWN, FREE = 0.15, 0.37, 0.23, 0.13                   # s: speeding up is slow, slowing down is quicker; FREE = throttle let go, that slows down most
ROUGH = dict(slows=1.3, free=0.06, kick=10.0, rub=(0.1, 0.5), holds=((7.0, 16.0), (14.0, 28.0)))
# ROUGH is what six real races of 25 and 26 Dec show in addition, see new() and sim.Race: with a weaker throttle it gets slower only so many times as slowly as DOWN;
# without throttle it loses its speed within free (s); its speed jumps by itself; a bend costs it less than KEEP says; but wheels at their stop hold it, left and right (cm/s)
BRAKE = 300.0                       # cm/s2: so quickly it loses its speed with the throttle against the direction in which it rolls
WHEEL = (-50, -10, 12, 25, 34, 41, 46, 50, 54, 59, 66, 74, 82, 90, 100, 112, 126, 149)           # steering from 0 = left to 100 = right; -50 and 149 are the bytes 0x00 and 0xFF
BEND = (0.0640, 0.0595, 0.0400, 0.0287, 0.0167, 0.0056, -0.0018, -0.0023, -0.0028, -0.0125, -0.0287, -0.0395, -0.0491, -0.0641, -0.0771, -0.0840, -0.0895, -0.0900)
# BEND is the bend that belongs to it (1/cm), from 17 films. From 46 to 54 the wheels hardly move. At noon of 25 Dec something bumped the car: since then it pulls to the right
CROOKED = (0.0580, 0.0500, 0.0317, 0.0183, 0.0033, -0.0048, -0.0050, -0.0047, -0.0062, -0.0294, -0.0470, -0.0600, -0.0716, -0.0843, -0.0959, -0.1080, -0.1150, -0.1100)
GAS = (0x88, 0x89, 0x8D, 0x8F, 0x91, 0x93, 0x95, 0x97, 0x99, 0x9B, 0x9D, 0x9F, 0xA2, 0xA6, 0xAC, 0xB4)
SPEED = (0.0, 2.0, 11.0, 16.7, 22.6, 28.9, 34.2, 40.2, 44.9, 48.6, 52.2, 59.1, 68.0, 76.0, 84.9, 96.3)       # cm/s, before the bend takes its share
KEEP_BEND = (-0.0868, -0.0744, -0.0485, -0.0227, 0.0, 0.0137, 0.0480, 0.0545, 0.0600)
KEEP = (0.47, 0.62, 0.71, 0.82, 0.94, 0.85, 0.75, 0.70, 0.54)       # share of the speed that is left in each of these bends
KEEP_LEAST = 0.12                   # and at least this much is left
STALL = 0x8A                        # a standing car does not start below this
GRIP = 400.0                        # what the tyres hold sideways (cm/s2): faster than that the car drives a wider bend
UNDER, AT_V = 95.0, 20.0            # the faster it is the less it turns: at UNDER only half as much as at walking pace. The table BEND was measured at AT_V (cm/s)
WANDER_S = 0.5                      # so long the car stays a bit stronger or weaker (s)
TIGHT = 0.07                        # in a bend like this (1/cm) and in tighter ones the strength changes twice as much as on a straight: the tyres rub

# =====================================================================
# PUBLIC
# =====================================================================


def new(x: float = 0.0, y: float = 0.0, th: float = 0.0, v: float = 0.0, power: float = 1.0, bend: float = 1.0,
        dead: float = DEAD_STEER, wheels: float = WHEELS, grip: float = GRIP, dead_gas: float = DEAD_GAS, down: float = DOWN,
        wander: float = 0.0, play: float = 0.0, rng: np.random.Generator | None = None, rub: float = 1.0, pull: float = 0.0,
        free: float = FREE, kick: float = 0.0, holds: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Returns the state of a car that was just put down.

    power: battery and floor, between 0.84 and 1.02 in the drives that were measured. bend: how strongly it turns against the table BEND.
    dead, wheels, grip, dead_gas, down, free: this car's own DEAD_STEER, WHEELS, GRIP, DEAD_GAS, DOWN and FREE.
    rub: how much of the speed that KEEP takes away in a bend this car really loses (1 = just as much).
    pull: 0 = its wheels are straight (table BEND), 1 = they are as crooked as they have been since noon of 25 Dec (table CROOKED).
    wander: share by which it is stronger or weaker from second to second. play: how much the bend is off after every new steering command (1/cm).
    kick: how much its speed jumps by itself: with 10 by about 4 cm/s within 0.2 s, as the real one (0 = never).
    holds: the wheels rub when they are turned as far as they go: that eats up so much of the speed that the throttle stands for, full left and full right (cm/s).
    rng: the random numbers for wander, play and kick. Without them the car does the same every time.
    """
    return dict(x=x, y=y, th=th, v=v, k=0.0, t=0.0, power=power, bend=bend, dead=dead, wheels=wheels, grip=grip, dead_gas=dead_gas, down=down,
                wander=wander, play=play, rng=rng, rub=rub, pull=pull, free=free, kick=kick, holds=holds, more=0.0, trim=0.0, last=0x80, line=[(-9.0, 0x80, 0x80)])


def step(state: dict, steer_byte: int, gas_byte: int, dt: float) -> dict:
    """Returns the state dt seconds later, when this command is sent now."""
    s, line = dict(state), state["line"]
    s["line"] = [q for i, q in enumerate(line) if i + 1 >= len(line) or line[i + 1][0] > s["t"] - 0.4] + [(s["t"], steer_byte, gas_byte)]
    n = max(1, int(round(dt / 0.01)))
    h = dt / n
    for _ in range(n):
        t = s["t"]
        steer = arrived(s["line"], t - s["dead"], 1)
        gas = arrived(s["line"], t - s["dead_gas"], 2)
        moods(s, steer, h)
        turned = (steer - 64) / 1.28
        wheel = (1 - s["pull"]) * interp(turned, WHEEL, BEND) + s["pull"] * interp(turned, WHEEL, CROOKED)
        asked = (wheel * s["bend"] + s["trim"]) * (1 + (AT_V / UNDER) ** 2) / (1 + (s["v"] / UNDER) ** 2)
        s["k"] += (asked - s["k"]) * min(h / s["wheels"], 1.0)
        most = s["grip"] / max(abs(s["v"]), 5.0) ** 2               # the tightest bend that the tyres hold at this speed
        bend = max(-most, min(most, s["k"]))
        held = s["holds"][0] * min(max(-turned / 50, 0.0), 1.0) + s["holds"][1] * min(max((turned - 100) / 49, 0.0), 1.0)
        top = top_speed(gas, wheel, s["rub"], held) * s["power"] * max(1 + s["wander"] * s["more"] * (1 + min(abs(wheel) / TIGHT, 1.0) ** 2), 0.3)
        s["v"] = next_speed(s, gas, top, h)
        if s["kick"] and s["v"] > 2.0:                              # by itself it never stops and never rolls backwards
            s["v"] = max(s["v"] + s["kick"] * min(s["v"] / 20.0, 1.0) * math.sqrt(h) * float(s["rng"].normal()), 0.0)
        s["th"] += bend * s["v"] * h
        s["x"] += math.cos(s["th"]) * s["v"] * h
        s["y"] += math.sin(s["th"]) * s["v"] * h
        s["t"] = t + h
    return s


def top_speed(gas: int, bend: float, rub: float = 1.0, held: float = 0.0) -> float:
    """Returns the speed that the car reaches in the end with this throttle while its wheels stand for this bend of the table (cm/s, less than 0 = backwards). rub: see new. held: so much of it the rubbing wheels eat up."""
    strength = max(gas, 0x100 - gas)                                # 0x80 is the middle: 0x5C backwards is as strong as 0xA4 forwards
    if strength <= GAS[0]:
        return 0.0
    speed = max(interp(strength, GAS, SPEED) * max(1 - (1 - interp(bend, KEEP_BEND, KEEP)) * rub, KEEP_LEAST) - held, 0.0)
    return speed if gas > 0x80 else -speed


# =====================================================================
# HELPERS
# =====================================================================


def next_speed(s: dict, gas: int, top: float, h: float) -> float:
    """Returns the speed h seconds later, when the throttle would bring the car to the speed `top` in the end."""
    v = s["v"]
    if abs(v) < 1.0 and max(gas, 0x100 - gas) < STALL:              # it stands, and this is too weak to start
        top = 0.0
    if v * top < 0:                                                 # the throttle works against the direction in which it rolls: first it must stand
        return v - math.copysign(min(abs(v), BRAKE * h), v)
    slow = UP if abs(top) > abs(v) else s["down"] if abs(gas - 0x80) > 8 else s["free"]
    return v + (top - v) * h / slow


def moods(s: dict, steer: int, h: float) -> None:
    """What the car does differently every time, h seconds on: "more" = how much stronger than usual it is now, "trim" = how much its wheels are off."""
    if s["rng"] is None:
        return
    s["more"] += -s["more"] * h / WANDER_S + math.sqrt(2 * h / WANDER_S) * float(s["rng"].normal())
    if abs(steer - s["last"]) >= 4:
        s["trim"], s["last"] = float(s["rng"].normal(0, 1)) * s["play"], steer


def arrived(line: list[tuple], sent: float, which: int) -> int:
    """Returns the steering byte (which = 1) or the throttle byte (2) that works now: that of the last command sent before the moment `sent`."""
    return next((q[which] for q in reversed(line) if q[0] <= sent + 1e-9), 0x80)


def interp(q: float, X: tuple, Y: tuple) -> float:
    """Reads a value between two entries of a table. Outside of it the first or the last value counts."""
    if q <= X[0]:
        return Y[0]
    for a, b, c, d in zip(X, X[1:], Y, Y[1:]):
        if q <= b:
            return c + (d - c) * (q - a) / (b - a)
    return Y[-1]
