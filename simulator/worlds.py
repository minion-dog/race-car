"""The worlds a map can stand in: the same room with another floor, other walls and other light.

Colours are light (red, green, blue; 1 = white). The first world is the lab as it always was.
air: colour of the light in the room; sun: how strong its three colours are; out: what is seen through the windows;
wall, how: paint of the walls and how much of it covers; band, line: the broad and the thin stripe on the walls;
floor: 0 stone tiles, 1 wooden boards with the lines of a sports hall, 2 big squares in two colours; a, b: its colours.

Places outside have more: place = the file place_<name>.py that builds what stands there. sunAt = the way to the sun, sun = its light (not a share of it),
up, low = colour of the sky above and at the horizon, clouds and stars (0 to 1), haze = how much far things fade into the horizon, lens = how soft they are,
lit = share of lit windows, wet = puddles in the street, beam = lamps of the car. For every world: rich = strength of the colours, hard = contrast, shade and light = what is added to dark and
to bright parts (the look of a film), dust and dusty = colour and amount of what the wheels throw up. More kinds of floor: 3 town, 4 grass, 5 sand, 6 platform in space, 7 black rock with lava, 8 snow, 9 race track"""
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

ONE = Lock()
MISSING = {}                                                                                           # places that cannot be read, and why


def place_of(world):
    """What stands in this world, built once (None = the room)"""
    with ONE:
        return built(world["place"], world.get("night", False)) if world.get("place") else None


def usable(world):
    """This world, or the lab when the file of its place is missing or damaged"""
    try:
        place_of(world)
        return world
    except Exception as e:                                                                          # whatever is wrong with the file: a race in the lab is better than no race
        if world["name"] not in MISSING:
            MISSING[world["name"]] = "%s: %s" % (type(e).__name__, e)
            print("The place %s cannot be read, the lab is shown (%s)" % (world["name"], MISSING[world["name"]]))
        return WORLDS[0]


def near_first(v, i, size):
    """The car always looks from the middle outward: with the inner triangles first, the card need not paint what stands hidden behind them"""
    p = v["pos"][:, :2].astype(np.float32)
    q = i.reshape(-1, 3)
    far = (p[q] ** 2).sum(2).max(1)
    return v, q[np.argsort(far, kind="stable")].reshape(i.shape), size


@lru_cache(None)
def built(name, night):
    """Read from the file that bake.py has made"""
    vertex = np.dtype([("pos", "<i2", 4), ("normal", "i1", 4), ("color", "u1", 4), ("stuff", "u1", 4), ("light", "<f2", 4)])
    with np.load(Path(__file__).resolve().parent / "places" / (name + ("_night" if night else "") + ".npz"), allow_pickle=False) as d:
        mesh = lambda k: near_first(d[k + "_v"].view(vertex).reshape(-1), d[k + "_i"], float(d[k + "_size"]))
        return dict(near=mesh("near"), far=mesh("far"), light=d["light"], pools=[(*q[:3], q[3:]) for q in d["pools"].astype(float)])


OUT = dict(air=(1, 1, 1), out=(1, 1, 1), bright=1.0, wall=(1, 1, 1), how=0.0, band=(1, 1, 1), line=(1, 1, 1), sunAt=(0.50, 0.62, 0.60), stars=0.0, clouds=0.5, haze=0.5, lens=0.25, lit=0.0, beam=0.0)

WORLDS = [
    dict(name="LAB", air=(1, 1, 1), sun=(1, 1, 1), out=(1, 1, 1), bright=1.0, wall=(1, 1, 1), how=0.0, band=(1, 1, 1), line=(1, 1, 1), floor=0, a=(0.33, 0.32, 0.30), b=(0.33, 0.32, 0.30)),
    dict(name="SPORTS HALL", air=(1.08, 1.0, 0.90), sun=(1.1, 1.05, 0.95), out=(1, 1, 1), bright=1.0, wall=(0.030, 0.150, 0.480), how=0.92, band=(0.95, 0.58, 0.03), line=(0.85, 0.85, 0.82), floor=1, a=(0.50, 0.27, 0.105), b=(0.04, 0.20, 0.60)),
    dict(name="GARAGE", air=(0.95, 1.0, 1.06), sun=(0.95, 1.0, 1.05), out=(1, 1, 1), bright=1.0, wall=(0.62, 0.64, 0.66), how=0.92, band=(0.62, 0.025, 0.020), line=(0.03, 0.03, 0.035), floor=2, a=(0.060, 0.064, 0.072), b=(0.50, 0.030, 0.022)),
    dict(name="SUNSET", air=(0.86, 0.66, 0.50), sun=(1.45, 0.86, 0.42), out=(1.25, 0.62, 0.26), bright=1.05, wall=(0.050, 0.260, 0.250), how=0.90, band=(0.90, 0.30, 0.03), line=(0.90, 0.70, 0.35), floor=1, a=(0.30, 0.130, 0.050), b=(0.75, 0.70, 0.60)),
    dict(name="NIGHT", air=(0.42, 0.54, 0.80), sun=(0.24, 0.40, 0.80), out=(0.012, 0.030, 0.085), bright=1.30, wall=(0.060, 0.120, 0.300), how=0.90, band=(0.92, 0.55, 0.03), line=(0.80, 0.80, 0.80), floor=2, a=(0.090, 0.110, 0.150), b=(0.030, 0.120, 0.420)),
    dict(OUT, name="CITY", rich=1.18, hard=0.14, shade=(-0.010, 0.002, 0.018), light=(0.020, 0.008, -0.014), place="city", sun=(2.55, 2.08, 1.48), sunAt=(0.50, 0.50, 0.50), up=(0.045, 0.20, 0.60), low=(0.52, 0.68, 0.84), clouds=0.46, haze=0.13, lens=0.15, bright=0.52, floor=3, a=(0.070, 0.074, 0.082), b=(0.40, 0.345, 0.27)),
    dict(OUT, name="CITY AT NIGHT", wet=1.0, rich=1.22, hard=0.12, shade=(-0.004, 0.002, 0.020), light=(0.020, 0.006, -0.016), place="city", night=True, sun=(0.06, 0.085, 0.15), sunAt=(0.50, 0.50, 0.50), up=(0.004, 0.012, 0.038), low=(0.060, 0.062, 0.080), stars=0.35, clouds=0.2, haze=0.30, lens=0.18, bright=0.74, lit=0.34, beam=1.0, floor=3, a=(0.060, 0.062, 0.068), b=(0.30, 0.27, 0.23)),
    dict(OUT, name="SPACE", rich=1.25, hard=0.25, dust=(0.55, 0.75, 1.0), dusty=0.35, shade=(-0.006, 0.000, 0.016), light=(0.010, 0.004, -0.008), place="space", sun=(2.6, 2.4, 2.1), up=(0.003, 0.007, 0.020), low=(0.004, 0.012, 0.030), stars=1.0, clouds=0.0, haze=0.0, lens=0.0, bright=0.47, floor=6, a=(0.050, 0.118, 0.165), b=(0.036, 0.078, 0.122)),
    dict(OUT, name="VOLCANO", rich=1.16, hard=0.10, dust=(0.16, 0.14, 0.13), dusty=0.7, place="volcano", sun=(2.60, 1.95, 1.28), sunAt=(0.33, 0.80, 0.46), up=(0.004, 0.125, 0.205), low=(0.99, 0.41, 0.070), clouds=0.36, haze=0.12, bright=0.56, floor=7, a=(0.048, 0.055, 0.066), b=(0.080, 0.067, 0.059)),
    dict(OUT, name="BEACH", rich=1.15, hard=0.10, dust=(0.80, 0.62, 0.38), dusty=0.7, place="beach", sun=(2.45, 2.12, 1.62), sunAt=(-0.42, 0.62, 0.62), up=(0.030, 0.20, 0.66), low=(0.46, 0.72, 0.86), clouds=0.46, haze=0.24, lens=0.18, bright=0.50, floor=5, a=(0.58, 0.40, 0.210), b=(0.68, 0.53, 0.33)),
    dict(OUT, name="SNOW MOUNTAIN", rich=1.16, hard=0.10, dust=(0.90, 0.95, 1.0), dusty=0.9, place="snow", sunAt=(0.55, 0.62, 0.50), sun=(2.25, 1.98, 1.60), up=(0.030, 0.150, 0.560), low=(0.36, 0.57, 0.86), clouds=0.24, haze=0.15, bright=0.50, floor=8, a=(0.018, 0.085, 0.145), b=(0.085, 0.250, 0.340)),
    dict(OUT, name="RACE TRACK", rich=1.18, hard=0.12, dust=(0.78, 0.78, 0.80), dusty=0.8, place="track", sun=(2.45, 2.12, 1.62), sunAt=(0.46, 0.56, 0.66), up=(0.045, 0.20, 0.64), low=(0.50, 0.67, 0.86), clouds=0.45, haze=0.22, lens=0.18, bright=0.50, floor=9, a=(0.080, 0.190, 0.022), b=(0.10, 0.22, 0.03)),
    dict(OUT, name="JUNGLE", rich=1.15, hard=0.12, dust=(0.52, 0.42, 0.28), dusty=0.6, place="jungle", sunAt=(0.46, 0.56, 0.69), sun=(2.5, 2.12, 1.45), up=(0.045, 0.21, 0.56), low=(0.50, 0.66, 0.74), clouds=0.55, haze=0.34, bright=0.52, floor=4, a=(0.062, 0.135, 0.018), b=(0.30, 0.265, 0.185)),
    # PALM CITY
    dict(OUT, name="PALM CITY", rich=1.20, hard=0.13, shade=(-0.010, 0.002, 0.016), light=(0.026, 0.008, -0.018), dust=(0.80, 0.66, 0.46), dusty=0.6, place="palm", sun=(3.10, 2.04, 1.08), sunAt=(0.78, -0.44, 0.42), up=(0.014, 0.290, 0.600), low=(0.64, 0.87, 0.84), clouds=0.27, haze=0.17, lens=0.14, bright=0.47, floor=10, a=(0.47, 0.415, 0.33), b=(0.080, 0.086, 0.098)),
]
