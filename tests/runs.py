"""The whole runs that several test files look at. SIMULATION, not a result of the real car.

A run costs half a minute of computing. So it is driven once, and every test takes from it what it wants to know.
Every made-up board comes from a seed. The seeds were written down before the first run, and a seed is never changed because its run fails:
a run that fails stays here and fails until the driving code can do it."""

import helpers  # noqa: F401  (sets the paths)
import view2
from simulations import background, whole_run

# =====================================================================
# CONSTANTS
# =====================================================================

TILTED = 0.03                       # somebody pushed the camera: it looks so much higher or lower (radians), a bit less than 2 degrees
RUNS_ON_CM = 18.0                   # so far two pen strokes run on past a corner
SHORT_CM = 6.0                      # so little straight road before the first bend: about one dash
RACE_S = 20.0                       # so much of a race is enough to see how it goes (s)
USUAL_SIGHT = 0.05                  # so far up the camera looked in 16 real drives of 26 Dec, in the middle (radians). In LAB and NEW it sits as in ten drives of 25 Dec, before something bumped it: lower
NIGHT_LANE = dict(view2.PLAIN, road="lane")                         # bright lines on a dark road, the board around it is bright

# =====================================================================
# THE RUNS
# =====================================================================

LAB = {                                                             # the three boards of the lab, as the simulator knows them. The program never gets them
    "long": background(whole_run, 1, "long", RACE_S),
    "pink": background(whole_run, 1, "pink", RACE_S),
    "white1": background(whole_run, 1, "white1", RACE_S),
}
NEW = {                                                             # boards that nobody has ever seen: made from the seed while the test runs
    "rectangle": background(whole_run, 4113, "rectangle", RACE_S, watch=True),
    "bean, against the clock": background(whole_run, 4114, "bean", RACE_S, reverse=True),
    "S": background(whole_run, 4105, "S", slow=True),
    "free, against the clock": background(whole_run, 4106, "free", reverse=True, slow=False),
    "tight L, against the clock": background(whole_run, 4108, "L", tight=True, reverse=True),
    "tight S, blue pen": background(whole_run, 4112, "S", tight=True, look=view2.choose(4112)),
    "triangle, dark road": background(whole_run, 4109, "triangle", look=NIGHT_LANE),
    "S, short straight": background(whole_run, 4117, "S", straight=SHORT_CM),
}
KNOCKED = {
    "looks higher": background(whole_run, 4401, "long", knock=TILTED),
    "looks lower": background(whole_run, 4402, "bean", knock=-TILTED),
}
PEN_RUNS_ON = background(whole_run, 4501, "rectangle", run_on=RUNS_ON_CM)
ROUGH = {                                                           # the car and the camera as six real races of 25 and 26 Dec show them (car_model.ROUGH): the nearest to the real car that there is here
    name: background(whole_run, 1, name, RACE_S, rough=True, sight=USUAL_SIGHT) for name in ("long", "pink", "white1")
}
