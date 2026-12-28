"""The real car (WL_FPV_CAR_64898598) as a small program, version 6 = version 5 (speed read from the floor in seven real drives of 25 Dec 2026) + the throttle against the rolling direction as 26 BACK commands in the films of Race Car 5 show it.
state = new(x, y, heading); state = step(state, steer_byte, gas_byte, dt).  cm, rad, + = left; the point is the middle of the rear axle. The delays contain the delay of the video.
On a straight it is much faster than version 4 believed (45 instead of 31 cm/s with 0x99), and at full steering only half of the speed is left. After a bend it shoots forward."""
import math

DEAD_STEER, WHEELS = 0.135, 0.02
DEAD_GAS, UP, DOWN = 0.15, 0.37, 0.23
LONG = 0.5                                                                            # s, so long it stays stronger or weaker
FREE = 0.13                                                                           # throttle let go
BACK = 0.10                                                                           # throttle backwards while it rolls forward: it brakes (old: this time constant)
BRAKE = 300.0                                                                         # films: from 20 cm/s to 0 in 0.08 s, from 50 in 0.15 s (after the delay): so many cm/s2. Then it does roll backwards: -10 cm/s 0.1 s later, -20 after 0.25 s
WHEEL = (-50, 0, 12, 31, 50, 67, 83, 100, 125, 149)
BEND = (0.0600, 0.0545, 0.0484, 0.0137, -0.0009, -0.0227, -0.0485, -0.0744, -0.0866, -0.0868)
GAS = (0x88, 0x89, 0x8D, 0x8F, 0x91, 0x93, 0x95, 0x97, 0x99, 0x9B, 0x9D, 0x9F, 0xA2, 0xA6, 0xAC, 0xB4)
SPEED = (0.0, 2.0, 11.0, 16.7, 22.6, 28.9, 34.2, 40.2, 44.9, 48.6, 52.2, 59.1, 68.0, 76.0, 84.9, 96.3)       # cm/s, at power 1.0; the drives had 0.84 to 1.0
KEEP = ((-0.0868, -0.0744, -0.0485, -0.0227, 0.0, 0.0137, 0.0480, 0.0545, 0.0600), (0.47, 0.62, 0.71, 0.82, 0.94, 0.85, 0.75, 0.70, 0.54))        # share of the speed left in a bend
STALL = 0x8A
# 27 Dec, lowgas.py (23 real drives, 5 cars, 1444 moments with a steady throttle): wheels that are turned hold the car: so many cm/s of what the throttle stands for are gone, at every speed. With a weak throttle that is almost all: half right, 0x91 to 0x93: 5 to 10 cm/s instead of 20 to 25
STICK_W, STICK = (-50, 0, 25, 34, 44, 59, 74, 90, 100, 149), (1.0, 5.0, 3.0, 0.0, 0.0, 4.0, 8.0, 12.0, 12.0, 2.0)
# how sharply it turns at 20 cm/s (1/cm) at every place of the wheels: 17 films of 25 Dec, read from the walls and the floor (sv\wheelbins.py). HEALTHY until 11:21; BENT since 11:50: something bumped the car, now it pulls to the right.
# Between 44 and 56 the wheels hardly move: play in the steering
WHEEL7 = (-50, -10, 12, 25, 34, 41, 46, 50, 54, 59, 66, 74, 82, 90, 100, 112, 126, 149)
HEALTHY = (0.0640, 0.0595, 0.0400, 0.0287, 0.0167, 0.0056, -0.0018, -0.0023, -0.0028, -0.0125, -0.0287, -0.0395, -0.0491, -0.0641, -0.0771, -0.0840, -0.0895, -0.0900)
BENT = (0.0580, 0.0500, 0.0317, 0.0183, 0.0033, -0.0048, -0.0050, -0.0047, -0.0062, -0.0294, -0.0470, -0.0600, -0.0716, -0.0843, -0.0959, -0.1080, -0.1150, -0.1100)


def interp(q, X, Y):
    if q <= X[0]: return Y[0]
    for a, b, c, d in zip(X, X[1:], Y, Y[1:]):
        if q <= b: return c + (d - c) * (q - a) / (b - a)
    return Y[-1]


def new(x=0.0, y=0.0, th=0.0, v=0.0, power=1.0, bend=1.0, dead=DEAD_STEER, wheels=WHEELS, grip=400.0, dead_gas=DEAD_GAS, down=DOWN, wander=0.0, play=0.0, rng=None, rub=1.0, real=0.0, backs=1.0, under=0.0, pull=0.0, holds=(0.0, 0.0), kick=0.0, stick=0.0, above=0.0):
    """real = 0: version 5, 1: brakes like the films. backs = share of the speed backwards (0 = a car that only brakes and then stands).
    under = at this speed (cm/s) it turns only half as much as when it crawls (0 = never less); the strength bend is meant for 20 cm/s. delay.py, lockv.py: over 28 cm/s 0.88 to 0.96 of the table to the right, under it 0.98 to 1.10"""
    return dict(kick=kick, stick=stick, above=above, holds=holds, pull=pull, dead_gas=dead_gas, down=down, wander=wander, play=play, rng=rng, rub=rub, real=real, backs=backs, under=under, more=0.0, trim=0.0, old=0x80,
                x=x, y=y, th=th, v=v, k=0.0, t=0.0, power=power, bend=bend, dead=dead, wheels=wheels, grip=grip, line=[(-9.0, 0x80, 0x80)])


def top_speed(gas, k, rub=1.0, hold=0.0, above=0.0):
    """gas byte, bend of the wheels (1/cm, of the table) -> speed that it reaches. hold = so much of it (cm/s) is eaten up by wheels that rub at their stop (26 Dec, keepfit3.py)"""
    a = gas if gas >= 0x80 else 0x100 - gas                                           # backwards: the same speeds (not measured)
    if a <= 0x88: return 0.0
    v = (interp(a, GAS, SPEED) + above * max(a - 0xB4, 0)) * max(1 - (1 - interp(k, *KEEP)) * rub, 0.12)      # above = so many cm/s more for every step over 0xB4: not measured, 0 = no faster
    if hold: v = max(v - hold, 0.0)
    return v if gas >= 0x80 else -v


def step(state, steer_byte, gas_byte, dt):
    s = dict(state); s["line"] = [q for i, q in enumerate(s["line"]) if i + 1 >= len(s["line"]) or s["line"][i + 1][0] > s["t"] - 0.4] + [(s["t"], steer_byte, gas_byte)]
    n = max(1, int(round(dt / 0.01))); h = dt / n
    for _ in range(n):
        t = s["t"]; st = next((q[1] for q in reversed(s["line"]) if q[0] <= t - s["dead"] + 1e-9), 0x80); g = next((q[2] for q in reversed(s["line"]) if q[0] <= t - s["dead_gas"] + 1e-9), 0x80)
        if s["wander"]:                                                                # stronger or weaker for half a second or so; in tight bends (tyres rub) more
            s["more"] += -s["more"] * h / LONG + math.sqrt(2 * h / LONG) * float(s["rng"].normal())
        if s["play"] and abs(st - s["old"]) >= 4: s["trim"], s["old"] = float(s["rng"].normal(0, s["play"])), st                  # new place of the wheels with every new command
        w = (st - 64) / 1.28; table = interp(w, WHEEL7, HEALTHY); table += s["pull"] * (interp(w, WHEEL7, BENT) - table); want = table * s["bend"] + s["trim"]
        if s["under"]: want *= (1 + (20.0 / s["under"]) ** 2) / (1 + (s["v"] / s["under"]) ** 2)
        s["k"] += (want - s["k"]) * min(h / s["wheels"], 1.0)
        most = s["grip"] / max(abs(s["v"]), 5.0) ** 2; k = max(-most, min(most, s["k"]))  # faster than the tyres hold: a wider bend
        top = top_speed(g, table, s["rub"], s["holds"][0] * min(max(-w / 50, 0.0), 1.0) + s["holds"][1] * min(max((w - 100) / 49, 0.0), 1.0) + (s["stick"] * interp(w, STICK_W, STICK) if s["stick"] else 0.0), s["above"]) * s["power"] * max(1 + s["wander"] * s["more"] * (1 + 1.0 * min(abs(table) / 0.07, 1.0) ** 2), 0.3)
        v = s["v"]
        if abs(v) < 1.0 and (g if g >= 0x80 else 0x100 - g) < STALL: top = 0.0
        if top < 0: top *= s["backs"]
        if v * top < 0 or v > 0 and g < 0x78 and s["backs"] == 0:
            if not s["real"]: v += (0.0 - v) * h / BACK - (0 if abs(v) > 2 else 2 * v)      # version 5 to the last digit: another order of the same sum already gave another race
            else:
                old = v + (0.0 - v) * h / BACK - (0 if abs(v) > 2 else 2 * v); new = v - math.copysign(min(abs(v), BRAKE * h), v)
                v = old + (new - old) * s["real"]
        else: v += (top - v) * h / (UP if abs(top) > abs(v) else s["down"] if abs(g - 0x80) > 8 else FREE)
        if s["kick"] and v > 2.0: v = max(v + s["kick"] * min(v / 20.0, 1.0) * math.sqrt(h) * float(s["rng"].normal()), 0.0)      # the real speed jumps: two measurements of two races agree on 4.2 cm/s after 0.16 s, 4.8 after 0.3 s, 5.4 after 0.5 s (wander.py)
        s["v"] = v; s["th"] += k * v * h; s["x"] += math.cos(s["th"]) * v * h; s["y"] += math.sin(s["th"]) * v * h; s["t"] = t + h
    return s