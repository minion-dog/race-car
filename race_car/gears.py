"""What each gear does on each board. v = cm/s in the bends, v_straight = cm/s where the line is nearly straight.
long_race.npz: planned line that cuts the bends, 303 cm a lap instead of 325 on the dashes, the whole car stays 3 cm away from the solid lines,
no bend tighter than 17 cm radius (the car can do 13), so some steering is always left to correct with."""
BOARD_NAMES = {"long": "LONG WHITE", "pink": "PINK", "white1": "WHITE #1"}
START = {"long": 300, "pink": 264, "white1": 258}           # the start arrow: cm along the lane, always on a straight


def gear(bends, straights, line):
    return {"name": "%d cm/s, straights %d" % (bends, straights), "line": line, "cfg": {"v": float(bends), "v_straight": float(straights)}}


GEARS = {
    "long": {1: gear(25, 35, "long_race.npz"), 2: gear(32, 45, "long_race.npz"), 3: gear(40, 55, "long_race.npz"),
             4: gear(45, 65, "long_race.npz"), 5: gear(50, 70, "long_race.npz")},
}