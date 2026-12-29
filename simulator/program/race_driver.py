"""The race driver. It knows no board: everything it knows about the road it saw itself, with the car's own camera, since the program was opened.

LEARN   the warm-up lap: lane.py builds the road from the dashes and the solid lines, way.py steers the best way through the piece that is known so far.
        When it has come round, survey.py and road.py work out the exact road from everything it saw in that lap. That happens once: from then on it only drives on it
FIND    the road is known, but not yet where the car is on it (it was put down somewhere), or the fastest path is still being worked out: slowly
RACE    the whole lap is known. line.py works out the path with the lowest lap time from what
        this car can do (bends, speeding up, slowing down gently); place.py keeps several possible places on the road at once and says where the car is
HOLD    no picture fits for a moment (a tight bend hides the line): on along the road as it is remembered
NO LINE nothing known ahead: slowly on, then stop
WRONG WAY  it stands against the direction of the road it has learned: it waits until somebody turns it
BACK    something threw the car off the road and forwards it does not come back (or it hangs on something): it is pulled back a little with the wheels turned the other way.
        In normal driving this never happens: the path that was worked out needs no reverse. Only in a turn that is tighter than its own circle it backs up shortly (rescue)

The camera does not always sit in the same way: a push, and it looks 1 or 2 degrees higher, and every distance comes out a third too short. So in every warm-up lap the driver
first works out from the pictures how the camera is tilted today.

see() runs for every picture, act() about 30 times a second, also from another thread. They only share the finished note self.note."""
import copy
import math
import os
from bisect import bisect_right
from collections import deque

import cv2
import numpy as np

import eyes
import road
from core import TOO_LONG, Core
from line import GENTLY, MIDDLE, NEAR, OUT, Line, comes_out
from lane import AHEAD, BEND, BRAKE_S, DOWN_S, GAS, GAS_LATER, KEEP_BEND, LAG, LENS, MOST_GAS, PULL, ROLLS, SPEED, STEERS, TILTS, UP_S, WHEEL, WIDE_STEP, YAWS, Lane, floor, grip, wrap
from beat import Beat
from moved import Moved
from place import Place, Ring
from rival import NOSE, WIDE as OUR_HALF, CRAWL, CUT_BEHIND, MET_S, ROLL, ROLL_BENDS, ROLL_FAST, ROLL_LEAST, ROLL_LONG, ROLL_ROOM, ROLL_STOPS, PERSON_V, SIGHT_V, Beside, Further, Rival
from seen import line_points
from survey import Survey
from turned import Turned
from way import STEP, Way, speeds

try:
    from other import SIGHT as SEES_ROAD, Others, near_road, straight_on
except ImportError:                                                                  # without the eyes for other cars it drives as before
    Others = None

GEARS = [dict(name="slow", learn=(18.0, 22.0), race=(22.0, 30.0)),              # speed in tight bends, on straights (cm/s): in the warm-up lap, in the race
         dict(name="normal", learn=(20.0, 27.0), race=(28.0, 40.0)),
         dict(name="fast", learn=(20.0, 27.0), race=(33.0, 50.0)),
         dict(name="very fast", learn=(22.0, 32.0), race=(38.0, 60.0)),
         dict(name="all it can", learn=(22.0, 32.0), race=(47.0, 80.0)),         # with 44, 72 the real car drove 9 laps of 4.9 s one after the other, 5.1 s were planned: its throttle came down too late. Now it holds the plan, so the plan is as fast as the car was
         dict(name="flat out", learn=(22.0, 32.0), race=(47.0, 90.0))]           # only the straights are faster than in gear 5. Until version 26 the bends were too, 53: that asks the tyres for 197 cm/s2.
# 598 whole bends of 19 real drives: up to 200 cm/s2 the car turns as its wheels say, from 200 to 225 it is 6 % less, up to 260 15 % less. The real speed is often 10 cm/s over the plan: with 53 it slid out of its lane
FIRST, TOP = 4, 5                           # automatic: the race begins in the first of these gears (one lower if the car had to back up in the warm-up, or if the road has a turn that is tighter than the car can). After a clean lap one higher, after trouble one lower. Gear 6 only by hand: it wins little and comes too near to the lines
EASY_FIRST, EASY_TOP, EASY_ROOM = 4, 6, 1.4  # the same two numbers on an easy road: no turn that is tighter than the car can, and it never had to back up in the warm-up. Above TOP only after a lap that kept so much room to the lines (cm).
                                            # Real drives of 28 Dec on easy boards, gear 5: the planned lap time kept within 1 to 4 %, 2 to 3 cm of room in most laps
AGAIN_LAPS, NEVER, DOWN_GAP_S = 2, 2, 3.0   # a gear that made trouble is tried again after so many clean laps; trouble so often in the same gear: never again. One trouble is one gear: not two of them within so many seconds
CLEAN, TOO_NEAR, TOUCH_S = 0.8, 0.3, 0.7    # a lap was clean if the middle of the car always had so much room to the solid lines (cm); less than this is a touch (it knows its place to about 1 cm); the same touch lasts so long
CARE_CM, CARE_ROOM, CARE_SLOW, CARE_MOST = (36.0, 14.0), 1.0, 0.08, (2.5, 0.3)   # over a line: only this stretch (cm before and after the place) gets so much more room to that line (cm) and so much less speed (share); at most so much
LEARNS, LEARNS_MOST, LEARNS_AT = 0.5, 1.5, (-1, 12)                                # the mistake that comes back at the same place in every lap: so much of it is steered against in the next lap, at most so many cm; mean of these steps from here
TROUBLE_S, TWICE = 0.5, 2                   # it did not know its place for so long: trouble too, but only the second time in a gear (the first time it may be a gap in the road it learned, and that is filled now)
HALF = 4.5                                  # half a lane until the solid lines were measured (cm, as this camera sees them): rather too narrow than too wide
WARM = 38.0, 60.0                             # speeds of the first lap, in tight bends and on straights (cm/s): the 60 seconds may already count. Once it had to back up, and when it learns the road again, it takes the slower ones of its gear
NARROW = (3.9, 4.6), (0.65, 1.0)            # so much slower the warm-up goes on a road with so little room to each side (cm): there a corner has to be begun within a cm of the right place, and it is seen only 20 cm before
DRAWN_CM = 30                               # for the window: the road so far behind the car does not change any more (cm)
FAR = 52.0                                  # so far ahead the road is used (cm)
NEAR_CM = 18.0                              # the car is looked for on this piece of the road before and behind the place where it was (cm)
MORE, MORE_BEND = 7.0, 22.0                 # the last known bend goes on for so long past the last dash (cm); a tight one longer: it may be a U-turn
CAREFUL = 0.28                              # so much slower it goes in the warm-up through a bend that needs all of the steering for long: slower it turns more tightly, and it goes less far before the pictures correct it
HOLD_S, BLIND_CM = 0.22, 26.0               # no dash fits for this long = HOLD; more than this driven without any = NO LINE
STAY_SEES, STAY_KNOWN, STAY_CM = 4, 8.0, 8.0      # in the middle of a tight turn, with fewer dashes in the picture than this and less of it known ahead (cm), the wheels go all the way to that side, for so many cm at most
STAY_TURN, STAY_BEND = 0.25, 0.05           # a tight turn: so much turned in the last 0.3 s (rad), and so sharply (1/cm)
OLD_S = 0.45                                # no new picture for this long: throttle off
OLD_BACK = 0.16                             # the same while it backs up: backwards nobody looks where it goes. In the real drives 99 of 100 pictures are not older than 0.12 (on battery 0.19)
EASE_S, EASE_MOST = (0.15, 0.40), 0.5       # a hole in the WiFi (0.25 to 0.35 s): it steers on along the road from memory, and from so old a picture on it gets slower gently, to this share of the planned speed.
                                            # (Until version 10 the throttle went off after 0.30 s: that is braking, it nearly stood when the pictures came back)
STOP_S, NEVER_S, CREEP_S = 4.0, 2.5, 9.0     # NO LINE for this long: stop; sooner when it never saw a road; later when it never saw one but solid lines show the way: it was put down in or right before a tight turn
DOUBT, DOUBT_SLOW = (0.3, 0.75), 0.65         # how sure it is of its place (0 to 1). 5 good real races: 0.93 and more in 99 of 100 pictures; 3 with a lost place: under 0.7 in 4 to 6 of 100. Then slower gently, down to this share, until it knows again
STAYS = 8.5                                 # a road with more room than usual: in the warm-up lap it uses only so much of it to each side (cm), there it has to see the dashes
CHECK_CM = 15.0                             # so far it drives slowly after it found its place on the known road, until the pictures have proved it
GONE_S = 0.7                                # no road for so long in the warm-up lap: forget it and begin again
LOST_S = 0.8                                # the pictures do not fit the known road for this long: look for the place anew
SEEK_S, AGAIN_CM, STRIKES = 4.0, 8.0, 2     # not found after so long: begin the search again, or after so many cm on which no guess fits; so often a believed place was wrong: it is another road, learn it
OTHER_CM = 100.0                            # on the road it knows it mostly finds its place within 30 to 60 cm (real films; a few searches took 110 to 260)
OTHER, GAPS = 1.12, 25                      # the dashes lie so much further apart (or nearer) than on the known road: it is another road. That counts after so many dashes of this road
PROOFS = (10.0, 0.5, 0.95, 0.75), (16.0, 0.8, 0.85, 0.6)      # a found place is believed after so many cm with a bend of so many rad in it (on another road a straight looks the same), if this share of the dashes and solid lines lay where they must and this share of the known dashes was there
UNFIT, UNSURE_CM = 0.55, 40.0               # a smaller share of the dashes or lines, or not believed after so many cm: look for another place
SPUN, AWAY_S = 1.5, 0.7                      # it stands the wrong way round and waits: turned so far (rad), or no road seen for so long, somebody has it in his hand
BACK_AGAIN, BACK_AGAIN_S = 3.0, 3.0         # the dashes seen now lie on the old ones (cm) that were lost less than so many s ago, but lead against them: in the warm-up it was turned round
KNOWN_CM, KNOWN_MIN = 13.0, 0.012           # on a known road the camera is known as well: it is looked at so much later, and only a bigger change counts (rad): somebody touched it
TRIAL_CM, TRIAL_S = 60.0, 0.25              # it drives on the believed place, but the warm-up lap is kept until so many cm fitted; lost for so long before that: it was wrong, and the warm-up lap goes on as if nothing had been
STAND_CM, STRAIGHT = 26.0, 0.02               # after the warm-up lap (key W) it stops where the next cm bend no more than this (1/cm)
MOVED_N, REST_N, STILL_N, READY_S = 8, 10, 8, 1.5      # it was moved or is covered if in so many pictures it does not see what it saw when it stopped, and in so many pictures after that: the front wheels go back to the middle then, that turns the car a little (up to 3 pixels in 56 real starts); it stands if it does not roll in so many pictures, at the latest after so many s
PIECE, BARE, FEW = 0.7, 3.0, 8              # the same view (see view()): a piece of the picture is as it was if it correlates so well; pieces with less in them than this (steps of 255) say nothing, and fewer pieces than this neither
ROOM, GROUND, ALONE = (0, 4, 0.6), (5, 9, 0.7), 0.9      # rows of pieces, and so many of them must be as they were: above the floor (somebody may walk there), and on it, with its dashes and lines; so many on the floor if there is nothing above it. 58 real drives: a car that was
                                            # left standing had 0.97 to 1.0 of both, one that stood 4 cm away or was turned by 1 degree never enough. The dashes alone did not do: once it had only 4 of them when it stopped, one or two lost, and the place was thrown away
GONE_CM = 5.0                               # so many cm after the start it cannot see that any more
TILT, TILT_CM = 0.05, (12.0, 23.0, 40.0, 75.0, 130.0)      # how far up this kind of camera looks (rad), in the middle of many drives; after so many cm it is worked out how it really sits today, each time more exactly.
                                            # The first time it often comes out too low (19 real drives), but never too high: there only a higher one is believed
TILT_ERR, TILT_MIN = 0.012, (0.002, 0.004, 0.006)      # less sure than this (rad): not believed; so little does not matter (up, turned to the side, looks beside the way of the car)
TILT_N, ROUNDS = 10, 5                      # the other processor core has so many pictures of time for it; so often everything goes through the lens again, until nothing changes any more
FLOOR_END = 4                               # the eyes look for ink up to so many rows above the end of the floor
ROUND_N, LIKE = 10, 1.1                     # has it come round? It looks every so many pictures. The lap it worked out must look at least so much like a road (real ones 1.4 to 1.8)
LOOK_N = 2                                  # the other processor core has so many pictures of time to look for it
WAY_N, WAY_MORE = 12, 12                      # and so many (two for every picture right after the warm-up lap) for the fastest way; so often the search goes on from the best one so far
ROAD_N = 25                                 # the other processor core has so many pictures of time to work out the road (it takes about 1 s)

INK = 25.0                                  # a dash is darker than what is around it by at least so many of 255 steps
CALM, SOON_S = 0.006, 2.0                    # a change of the bend smaller than this (1/cm) is not sent: it only makes the front wheels tremble. Turning back so soon (s), before the pictures show anything of it, takes twice as much
SPARED, FULL = 0.97, 0.985                  # so much of the tightest bend the paths are planned with; who wants more than so much of that gets the wheels turned as far as they go
SOFT, STAND_S, RISE_S, HARD = 0x99, 0.55, 0.05, 0xB0      # driven by hand on 26 Dec: a weak throttle (0x94) is enough to begin to roll, after 0.3 s; the strong push of the versions before had the car at 45 cm/s before the first bend.
                                            # It never begins with more than SOFT; if it still stands after so long the throttle rises one step every so many s, at most to HARD
DROP, LEAST_V = 1.4, 8.0                    # too fast: it takes the throttle of a speed so many times further below the goal, at least the one of so many cm/s. That slows it down without braking (from 27 to 16 cm/s in 0.4 s)
EASE = 4.0                                  # wheels that are turned hold the car, so it needs more throttle in a bend than on a straight. It gets that only when it is as slow as planned: the more it is too fast the less of it, from so many cm/s on nothing.
                                            # (Until version 10 it always got it, and came into tight turns 10 to 25 cm/s too fast. With the wheels at the left stop the real car lost 9 cm/s in 0.2 s with a weak throttle, and nothing with that one)
LEAD_S = 0.22                               # so far ahead (s) the throttle looks on the plan: the car follows it with 0.4 s / (1 + push)
MOST_LATE = 20.0                            # more than so much too slow does not count (cm/s)
CUT = 15.0                                  # only so much too fast (cm/s) it lets go of the throttle, for one or two commands: 0.1 s without throttle halves the speed, 0.15 s nearly stop the car (27 times in the real drives)
SEEN = (3.0, 6.0, 26.0)                    # and in the warm-up it goes no faster than so many cm/s for every cm of the road that is known more than so many cm ahead of the rear axle (the picture begins about 8 cm before it), but at least so fast (cm/s): in front of a tight turn the dashes leave the picture, and it came into it with 47 cm/s and 12 cm of known road
SLOWS = 32.0                                # so quickly it gets slower in the warm-up, without braking (cm/s2)

START_CM, NO_ROAD, AT_NOSE, UNSURE_S = 25.0, 10.0, 3.0, 0.3      # another car right before us at the start: for so many cm the eyes look straight ahead too, not only on the road that it believes; no road is known: no throttle when something is so near before our nose (cm); in the warm-up lap also when a road is known, if it is so near; the first look at it counts for so long after the start (s)
# backing up: never in normal driving, only when something threw the car off the road
OFF, OFF_N = 1.0, 3                         # its middle is so far beyond a solid line (cm), in so many pictures one after the other: it is off the road
RETURN, FURTHER = 24.0, 6.0                 # if steering brings it back on the road within so many cm forwards, and it does not get so much further away on the way: then it drives. Only otherwise it is pulled back
BACK_GAS, BACK_CM, BACK_S = 0x5C, (2.5, 14.0), 2.0      # throttle, at least and at most so many cm, at most so long
BACK_V, BACK_HOLD, BACK_MOST = 18.0, 0x6C, 8.0         # faster backwards than this (cm/s) a weaker throttle only holds the speed; in a turn that does not fit at most so many cm back (it needs 2 to 7): what it believes about its place gets worse with every cm backwards
HANGS_S, HANGS = 0.45, (0x58, 0xA8)         # the throttle is on for so long and the car does not move: the wheels are turned no further than this. Six times the real car stood on the thick outer line of a U-turn with the wheels at the stop.
                                            # Four times they came back to half: it rolled on 0.1 to 0.3 s later with the same weak throttle. Two times they stayed at the stop: much more throttle did nothing, forwards and backwards, for 4 to 6 s
HOLE_CM, HOLE_GAPS, HOLE_LAPS, HOLE_MORE = 10.0, 3.0, 2.6, 5.0      # a closed road with a longer piece than this of which nothing was seen, no dash and no line, in cm and in gaps between dashes, is not believed yet (for so many laps at most): so many cm behind that piece it looks again. In 38 real warm-up laps the good ones had at most 9 cm (two exceptions: 13 cm, but only 2 gaps, and the hard blue board with 9 to 12 cm), the one that went wrong had 30 cm and 6 gaps
MOVES_S = 0.1                               # so lately it moved, else it stands (its throttle is on): then there is nothing to stop. Stopped again and again it would never get the 0.45 s after which the wheels come back
SHAKE_S = 0.6                               # pulled back because it hangs, and backwards it does not move either: so long, then forwards again
AGAIN_S, STUCK_S, STUCK_V = 1.0, 1.2, 6.0                 # not again right after it; the throttle is on for so long and the car does not move: it hangs on something
BACK_ERR = 0.5                              # while it rolls back the way is less sure (cm a picture)
# in the warm-up lap what it believes about its road may be wrong. So there also counts where the dashes and the solid lines lie that it saw a moment ago: is a line between the car and the dashes?
LATELY_CM, DASH_CM = 40.0, (10.0, 14.0)     # seen in the last so many cm of way; a dash so near to the middle of the car and no line between them: it is on a road; so near and a line between them: it is beside it
AWAY_CM, AWAY, ASIDE_CM = 1.65, 0.12, 15.0  # so far beyond the line (half of its width: all of it) and it still drives away from it (sine of the angle): off the road. Or beside the road for so many cm of way and it does not come nearer
FLOOR = 0.6                                 # in this share of the last pictures the floor has to move, else it hangs or a hand carries it: no pulling back
FIRM, TRIES, GOOD_CM = 0.5, 3, 40.0         # it is sure of its road if so many of the dashes near the car lie where they should. Pulled back so often without so many sure cm in between: more of the same does not help
SLOW_CM, SLOW = 25.0, 0.72                  # so far after it was pulled back it drives with only this share of the slow speed: the slower, the more tightly it turns. It was 45 cm: in the real first laps of 28 Dec every back-up cost 3 to 7 s, nearly all of it this crawl, long after the bend was over (road #1: 13 of 24 s)
# a turn that does not fit in one go: the wheels are at the stop and still the car would cross the outer line. Before it is there it backs up a few cm with the wheels turned the other way: that turns it into the bend
WIDER = 0.98                                # full left the real car turned with 17.6 cm radius (12 films of 26 Dec), what it believes is 17.2
LOCKED_N, CROSSES, LAST_CM = 4, -1.0, 3.5   # wheels at the stop in so many pictures; its middle would come so near to the line (cm, minus = before it); so many cm before the line it has to stand
INNER = 0.8, 1.0, 0.9                       # the plan of the first lap in a bend that is tighter than this share of what the car can turn: so many cm less room at the inner line, so many more at the outer one
SURE_CM, LOOKS_CM = 25.0, 15.0              # in such a turn the dashes leave the picture: what it believed of the road where it was last sure of it is good for so many cm more; and the turn has to fit for so many cm, also where the road is a guess
NO_PUSH = 18.0, 7.0, 2                  # first lap: faster than the first number (cm/s), and at most one dash seen in so many pictures in a row (third number): at most the throttle that belongs to so many cm/s more than planned on a straight road (second number). For a tight bend it gave 193 of 200, the bend was over, and it jumped from 25 to 58 cm/s (28 Dec)
TIGHT_CM = 30.0                             # on the learned road: so many cm before and after a turn that is tighter than the car can, it may back up
TIGHT_ROOM = 0.5                            # and there the way stays so much further away from the lines (cm). Simulation, road #1, 8 races each: half of the car over a line 0.6 times a race instead of 2.8, just as many laps. On roads without such a turn it only cost 0.3 to 0.8 laps
SAVE, SAVE_LAST, SAVE_AGAIN = -1.2, 6.0, 0.35         # the same in every other bend of the race: with the wheels at the stop the middle of the car would still come so near to the line (cm, minus = before it): it stops at the latest so many cm before that place, backs up and takes the bend again; again not sooner than so many s after the last time. 10 real races, 105 laps: it would have done that 8 times, 7 times just before a side or the middle of the car really came over a line, and not once in the four clean races
SLIDES, SLIDE_GOAL, SLIDE_CM = (34.0, 45.0), 26.0, 14.0      # faster than this (cm/s; second number: in a turn where it has to back up in any case) it does not stop and back up there: from 52 cm/s, wheels at the stop, that turned the real car round by 82 and 107 degrees in 0.35 s, and two of three times the race was over
                                            # (28 Dec, road #1). Instead the throttle is off for one command (in the real drives that took 65 cm/s down to 38, and it lost its place once in 20 times), then it goes on with at most so many cm/s for so many cm: the slower, the more tightly it turns
FREE_CM, FREE_S = (3.5, 5.5), 0.2           # in the race, more than 2 cm beside its planned way it gets slower: fully if the middle of the car is so near to a line (cm), not at all if it is so far away from both, also so many s later. Before it got slower everywhere: on the printed white board (28 Dec, 3 minutes) the left turn and the way out of it were driven at 22 to 30 instead of 30 to 55 cm/s, with 5 to 8 cm of room
HARD_TOP = 4                                # on a road with a turn that is tighter than the car can: no higher gear than this
LATE_CM = 20.0                              # the dashes leave the picture in a tight turn: for so many cm more the place where it was last sure of itself still counts (0 = only while it is sure)
OVER, LAST = -1.5, 4.0                      # the same two numbers (CROSSES, LAST_CM) in the race, on the road that it has learned: there it is not the middle of the car that has to stay inside but its wheels
# but what it believes about its place and the line can be 2 to 3 cm wrong next to such a turn (the lens beside the middle of the car, an inner line that never was in a picture, the edge of the ink). Hand-drawn white board, simulation of 28 Dec:
# the way pressed itself against the line before the turn (down to 2.2 cm) to make the turn wider, and in the turn it stopped when it was 1.5 cm from the outer line: there it was over the line already. So on a road with such a turn
TIGHT_LEAST, TIGHT_OVER = 3.5, -1.5         # the way of the middle of the car never comes nearer to a line than this (cm); and in the turn itself, where it has to stop and back up in any case, it stops so far before the outer line (cm, minus = before it) instead of OVER. It was -2.5: the path begins such a turn on the outer side, 2 to 2.6 cm from the line, and on road #1 (28 Dec) the car stopped there three times in every lap, twice for nothing. With -1.5 Race Car 13 drove in there with the same car and backed up once a lap
GUARD_CM, GUARD_ROOM, GUARD_OFF, GUARD_HOLD = 16.0, 0.4, 1.2, 6.0      # in the race: so far ahead the way of the middle of the car is worked out; so much inside the lines it has to stay; only when it is so far beside its planned way; a stronger steering is tried for so many cm (all cm)
RAIL_S, RAIL_CM, RAIL_LAG = 0.25, (2.5, 7.0), 0.10     # first lap, the solid lines beside the car: seen so lately (s); after so many cm more as the road wants it the car must still be able to turn away, and once it turns away: after so many; the wheels need so long (s)
RAIL_SHARE, RAIL_ROOM, RAIL_OVER = 0.8, 0.4, 1.0       # with so much of its tightest bend; so far inside the line the middle of the car has to stay (cm); further over it than this: another rule
RAIL_IN, RAIL_SEEN, RAIL_GAP = 4.0, 2, 0.2             # only a line that stays so far beside the road that is known from the dashes (cm), in so many pictures one after the other, with no longer pause between them (s)
RAIL_TRY = (0.5, 0.75, 1.0)                            # these shares of the steering that is left are tried, the smallest one that is enough is taken
GUARD_TRY = (0.35, 0.7, 1.0)                     # these shares of the steering that is left are tried, the smallest one that is enough is taken
GUARD_LOOK = 10.0, 0.7                       # before the long calculation a quick look: turned away from its way so it gets so much further aside (cm for 1 rad), and so much room must be left then (cm). Four real races: long calculation in 6 instead of 45 of 100 commands, and none of 99 lines missed
FITS = 2.5                                  # it goes forward again when the turn fits from there with so much room (cm): the wheels need a cm or two to come round
# how tightly it really turns with the wheels at the stop: the table and what the filter learns are up to 8 % off there (27 Dec: 17.5 to 18.3 cm to the left, 16.5 believed), and in a U-turn that is 4 cm too far out
STOPPED, STOP_V, STOP_R = (0x33, 0xF0), 11.0, (0.040, 0.13)      # steering bytes with the wheels at the left, right stop; slower than this (cm/s) the way over the floor is read too short; bends that can be (1/cm)
STOP_CM, STOP_MOST = 8.0, 6.0               # a piece of the circle is measured from its two ends, at least so far from each other (cm); so many pieces count at most, then newer ones push out the old
CHAIN = "p L n s hit sure miss gap at off way edge half wide now fore rim maybe open looks rows others".split()      # what lane.py knows about the road in front and behind

# the turning test (key T): four circles
CIRCLES = [("LEFT normal", 0x40), ("LEFT more", 0x00), ("RIGHT normal", 0xC0), ("RIGHT more", 0xFF)]
WAIT_S, PUSH_S, ROLL_S = 1.5, 0.3, 4.2      # stand (wheels turn), push, roll


class Throttle:
    """Holds a speed without stuttering: the throttle that belongs to this speed in this bend (a tight bend costs the car half of its speed), a bit more or less when the car will be slower or faster than planned.
    To get slower it takes a weaker throttle, like a lower gear. Only when it is much too fast the throttle is off for a moment: that is braking, and the lost speed has to be won back."""

    def __init__(self, push=0.6):
        self.push, self.late, self.over, self.t = push, 0.0, 0.0, None
        self.t_roll = None

    def byte(self, goal, v, car, bend, t, now, soon=None):
        """goal = the planned speed at the place where this command begins to work, v = the car's speed there, now = its speed at this moment, bend = what the wheels are turned to (1/cm of the table);
        soon = the speed the plan wants LEAD_S later. It steers towards that one: before a bend it gets slower in time, and a car that is already slower than everything that comes gets throttle.
        (Until version 8 the slope of the plan was used: where the plan got slower the throttle stayed weak even when the car hardly moved any more. It died at the same place in every lap.)"""
        soon = goal if soon is None else soon
        dt, self.t = 0.04 if self.t is None else min(max(t - self.t, 0.0), 0.2), t
        share = min(dt / 0.06, 1.0)                                                  # the measured speed trembles a little, the throttle must not
        self.late += (soon - v - self.late) * share
        self.over += (v - goal - self.over) * share
        aim = soon + (self.push * min(MOST_LATE, self.late) if self.late > 0 else DROP * self.late)
        gas = int(round(car.gas(max(aim, LEAST_V), bend * min(max(1.0 - self.over / EASE, 0.0), 1.0))))
        if now > 4.0 or self.t_roll is None:
            self.t_roll = t
        if now < 4.0:                                                                # it stands
            soft = min(int(round(car.gas(car.power * float(np.interp(SOFT, GAS, SPEED)), bend))), HARD)      # turned wheels hold the car: there it needs more to begin
            gas = max(min(gas, soft), min(soft + int((t - self.t_roll - STAND_S) / RISE_S), HARD))
        return 0x80 if v - goal > CUT and self.over > 0.5 * CUT and now > CUT else min(max(gas, 0x80), MOST_GAS)


def slope(v):
    """Speed changes along a closed way with speeds v every STEP cm (cm/s2)"""
    a = (np.roll(v, -1) ** 2 - np.roll(v, 1) ** 2) / (4 * STEP)
    return np.convolve(np.r_[a[-1], a, a[0]], np.ones(3) / 3, "valid")


def kept_as_is(q):
    """A copy of something lane.py keeps, that does not change any more"""
    return q.copy() if isinstance(q, np.ndarray) else [list(z) if isinstance(z, list) else z for z in q] if isinstance(q, list) else q


def view(img):
    """What the camera sees from here, as 9 x 10 pieces of a small picture. Only what stands out from around it: the camera and the lamps make everything brighter or darker. (Every piece with length 1, how much there is in it)"""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (g - cv2.blur(g, (9, 9))).reshape(9, 10, 10, 16).transpose(0, 2, 1, 3).reshape(9, 10, 160)
    much = np.sqrt((g * g).sum(2))
    return g / np.maximum(much, 1e-3)[:, :, None], much / math.sqrt(160)


def same_view(old, new):
    """Does the car still stand where it saw the old view? The room moves in the picture when it was turned or stands a dash further on, the floor when another board lies there"""
    there = np.maximum(old[1], new[1]) > BARE
    good = there & ((old[0] * new[0]).sum(2) > PIECE)
    (room, a), (ground, b) = ((there[i:j].sum(), good[i:j].sum() / max(there[i:j].sum(), 1)) for i, j, _ in (ROOM, GROUND))
    return bool(ground >= FEW and (a >= ROOM[2] and b >= GROUND[2] if room >= FEW else b >= ALONE))


def come_round(V):
    yield
    return V.round(), V.report


OTHERS = 0.035, 0.065, 0.02, 0.08, 0.0, 0.10, -0.02      # it stands in front of the dashes and finds no row of them (3 of 39 real drives began like that, one car stood there for 10 s): perhaps its camera sits differently than usual. These tilts are tried, the nearest first
DASHES = eyes.dashes                        # see() lends its own answer to the eyes for a moment; the search for the tilt needs the real one
EVEN = 0.2                                  # the right tilt shows dashes with even gaps (spread / mean)


def floor_row(tilt):
    """The row of the picture where the floor ends with this tilt of the camera"""
    return int(round(LENS[3] + LENS[0] * math.tan(tilt))) - FLOOR_END


def sits(tilt, roll):
    """How the camera sits: the lens, and the row of the picture where the floor ends"""
    LENS[4:6] = min(max(tilt, TILTS[0]), TILTS[1]), min(max(roll, ROLLS[0]), ROLLS[1])
    eyes.HORIZON = floor_row(LENS[4])


def how_it_sits(lens, V, hope):
    """In the other process: how does the camera sit today? What was seen until now goes through the lens, the tilt that comes out goes into the lens, and so on until it stays the same:
    so it does not matter how wrong it was in the beginning. (tilt, turned to the side, how unsure, how much longer the way is, everything as the right lens sees it)"""
    mine, scale = list(LENS), 1.0
    try:
        LENS[:] = lens
        for _ in range(ROUNDS):
            W = Survey(min(max(V.gap * scale, 3.0), 9.0))
            yield from V.again_through(W, scale)
            yield from W.tilt((hope[0] - LENS[4], hope[1] - LENS[5]))
            up, side, err, longer = W.up
            LENS[4:6] = min(max(LENS[4] + up, TILTS[0]), TILTS[1]), min(max(LENS[5] + side, ROLLS[0]), ROLLS[1])
            scale = min(max(scale * longer, 0.5), 2.0)
            LENS[7] = min(max(LENS[7] + W.yaw, YAWS[0]), YAWS[1])
            if abs(up) < TILT_MIN[0] and abs(side) < TILT_MIN[1] and abs(W.yaw) < TILT_MIN[2]:
                break
        W = Survey(min(max(V.gap * scale, 3.0), 9.0))
        yield from V.again_through(W, scale)
        W.yaw = LENS[7]                                                              # so far to the left of its way the camera looks
        return LENS[4], LENS[5], err, scale, W
    finally:
        LENS[:] = mine


def fastest(facts, more, n):
    """The long search for the fastest way, on the other processor core"""
    way = Line(*facts, **more)
    yield from way.work(n)
    return way


def whole_road(lens, V, same):
    """In the other process: everything the car saw in its lap -> the exact road, and the pictures of it that place.py needs"""
    mine = list(LENS)
    try:
        LENS[:] = lens
        yield from V.fit(same)
        LENS[4:6] = min(max(LENS[4] + float(V.f[2]), TILTS[0]), TILTS[1]), min(max(LENS[5] + float(V.f[3]), ROLLS[0]), ROLLS[1])
        LENS[7] = min(max(LENS[7] + V.yaw, YAWS[0]), YAWS[1])
        yield from road.lay(V, same)
        r, ring = V.road, None
        if r is not None and V.like >= LIKE:
            n = int(round(r["S"] / STEP))
            c = ((np.arange(n) + 0.5) * r["S"] / n / WIDE_STEP).astype(int)
            facts = r["q"], r["size"], r["S"], r["z"], *(np.where(w[c, 1] > 1.0, w[c, 0], np.nan) for w in r["wide"]), r["ghost"]
            yield
            ring = Ring(*facts, wide=any(V.open))
            yield
            ring.against = Ring(*Ring.turned_round(*facts), wide=any(V.open))        # the same road for a car that somebody put down the wrong way round
        return dict(tilt=LENS[4], roll=LENS[5], yaw=LENS[7], road=r, like=V.like, ring=ring, end=tuple(V.P[-1]), t=V.t[-1], went=(np.array(V.t), V.P), hole=road.unseen(r) if ring is not None else (0.0, 0.0))
    finally:
        LENS[:] = mine


class RaceDriver:
    def __init__(self, gear=FIRST, memory=None, planner=None, more=MORE_BEND, push=0.8, learn=None, race=None, outer=2.5, hug=0.1, auto=False, top=TOP, core=None, **price):
        """auto: it changes the gear by itself. memory and planner are not used: nothing is stored for the next drive. learn, race: other speeds than the gear has, only for tests"""
        self.auto, self.top, self.plans, self.leg = auto, top, {}, None                         # the ways worked out for the gears; how this lap went so far
        self.more, self.push, self.other = more, push, dict(((k, q) for k, q in (("learn", learn), ("race", race)) if q))
        self.outer, self.hug = outer, hug                                            # first lap: cm to the outside of a tight bend, and how much it wants to be there
        self.price, self.turn_given = price, "look"                                  # turn_given: only a simulation without walls sets it
        self.set_gear(gear)
        self.core = Core(core, LENS)                                                 # core: the pipe to the process that does the long calculations
        self.flip, self.rows, self.running, self.circles = False, [0.0, 0.0], False, False      # rows: how long the row of dashes is in the picture as it is, and turned round (bright for dark)
        self.marks, self.n_wait = [], 0
        self.parked, self.moved_n, self.stood, self.roads, self.only_learn = None, 0, (0, 0), 0, False      # where it stopped after the warm-up lap (place, what it saw there, bright ink?); the last so many pictures did not show that; since then so many did, of so many (for the log); how many roads it has learned
        self.given, self.others, self.things, self.rival = None, Others() if Others is not None and os.environ.get("RACE_OTHERS") == "1" else None, [], Rival()      # given: what stands on the road (only tests say that); others: the eyes for it; what they saw in this picture; what to do about it
        self.forget()

    # ---- before the start
    def set_gear(self, n):
        self.track = None if n != getattr(self, "gear", n) else getattr(self, "track", None)       # other speeds: other best way
        self.gear = min(max(int(n), 1), len(GEARS))
        self.g = dict(GEARS[self.gear - 1], **self.other)

    def automatic(self, on=True):
        """on: it finds the fastest gear for this road by itself"""
        if on and not self.auto:
            self.set_gear(FIRST)
            self.bad, self.lost_in, self.took = {}, {}, {}
        self.auto = on

    def forget(self, road=True):
        """Ready for the next drive. road = False: the road it saw itself stays known, only where the car stands is open"""
        self.t_touch, self.stands = -9.0, False                                      # stands: the warm-up lap is over and the car has come to rest
        self.rival.t_met = self.rival.t_beside = -1e9                                # nobody knows if the other car is still on the road
        self.passed, self.left, self.before_trial, self.still, self.t_stop = 0.0, None, None, 0, None      # laps since the start; where it lost its place (cm of the lap, cm driven), None = it never knew it; the same as they were before a found place was believed; it stands since so many pictures; since when it stops after the warm-up lap
        if road:
            self.parked = None
            self.care, self.redo = None, False                                       # the stretches that need more room and less speed; the way for this gear is worked out again with them
        elif self.care is not None:
            self.care["last"] = None                                                 # the lessons belong to the road and stay with it; only the car stands somewhere else now
        self.leg, self.more_job, self.down, self.t_down, self.clean = None, None, False, -9.0, 0      # going one gear down as soon as its way is ready; when the last trouble was; clean laps since then
        if road:
            self.plans, self.bad, self.lost_in, self.took = {}, {}, {}, {}           # for every gear: how often there was trouble; how often it did not know its place; its fastest lap (s)
            if self.auto:
                self.set_gear(FIRST)
            LENS[7] *= 0.5
            self.stops = [[0.0, 0.0], [0.0, 0.0]]                                    # wheels at the left, at the right stop: how many pieces of the circle were measured, their mean bend at 20 cm/s (1/cm)
            self.searched = False                                                    # is the tilt it believes one from other_tilt()?
            sits(TILT, 0.5 * LENS[5])                                                # every time the car is carried somebody may touch the camera: it begins in the middle again (16 real drives: that is nearer than the tilt of the drive before)
            self.lane, self.track, self.known, self.gap = Lane(), None, (None, None), None      # known: the closed road as place.py uses it; how far its dashes lay apart when it was learned
        else:
            self.lane.restart()
        self.turned, self.moved, self.beat, self.throttle = Turned(), Moved(), Beat(), Throttle(self.push)
        self.note, self.t_way, self.t_first, self.t_none, self.goal, self.word, self.blocked = None, -9.0, None, None, 0.0, "STOP", False      # blocked: it gives no throttle because something stands right before its nose
        self.bent, self.blind, self.k_now, self.k_way, self.t_go = 0.0, 0.0, None, None, None      # k_now: the bend that is steered now; k_way: the one that the way wanted, before guard() and the others had a say
        self.railed, self.rail_n = None, [(-9.0, 0), (-9.0, 0)]                      # it turns away from this solid line now: 0 = left, 1 = right; the last picture in which it wanted to, how many one after the other
        self.k_free = 0.0                                                            # the bend with which it looks for a road between solid lines
        self.known_cm, self.keep = 99.0, None                                        # so much of the road ahead is known; it keeps the wheels on this side: side, since which cm, the bend
        self.n_see, self.road, self.job, self.steer, self.sides = 0, None, None, 0x80, None
        self.place, self.t_lost, self.walls, self.t_seen, self.t_gone = None, None, None, None, None
        self.turns = deque(maxlen=1500)
        self.arc = []                                                                # the piece of road just now driven with the wheels at the stop
        self.last_turn = -9.0, 0.0                                                    # when the last change of the steering was sent, and to which side
        self.dark = 0.0                                                              # cm driven on the known road without seeing anything of it
        self.wrong, self.spun, self.t_road, self.n_look, self.n_wrong = None, 0.0, None, 0, 0         # it stands the wrong way round (its place on the road turned round, or True); turned since then; when it saw the road last; how many searches
        self.look, self.t_look, self.strikes, self.trial = None, 0.0, 0, None        # the search for the place on the whole known road; the pictures since a found place is believed, until it is certain
        self.back, self.t_back, self.t_move, self.backs, self.n_off = None, -9.0, None, 0, 0     # backing up now; when it ended; when the car moved last; how often; off the road in so many pictures
        self.cm, self.slow_to, self.rolls = 0.0, -1.0, 0.0                            # cm driven, backwards counts minus; slower until this cm; in this share of the last pictures the floor moved
        self.cm_sure = -99.0                                                          # the way driven when it was last sure of its place in the race (cm)
        self.calm_to = -1.0                                                          # until here (cm driven) slowly: too fast for the bend
        self.slips = 0                                                               # so often it was really off the road or hung in the warm-up; stops before the line do not count
        self.n_lock, self.cm_firm = 0, -99.0                                         # wheels at the stop in so many pictures; the cm where it was last sure of its road
        self.few = 0                                                                 # pictures in a row with at most one dash
        self.none, self.rowed, self.picture = 0, {}, None                                                # pictures without a row of dashes; how often another tilt of the camera showed one
        self.good, self.tries = 0.0, 0                                               # cm on which it was sure of its road; pulled back so often without enough of them
        self.hope = LENS[4], LENS[5]                                                  # what it believed about the camera at the start
        self.t_new = None                                                            # the chain that was lost, and when the next one began
        self.n_tilt, self.tilts = 0, []                                              # how often it worked out the tilt of the camera in this drive, and what came out
        self.new_survey()

    def new_survey(self):
        """The lap that will show the whole road begins here"""
        self.survey, self.closing, self.film, self.n_new, self.asked = Survey(), None, None, 0, False
        self.rival.new()
        self.drawn, self.look_cm = None, -1e9                                        # the road seen so far as lines for the window, see seen_road(); before this cm it need not look again whether it has come round
        self.kept, self.undo, self.out, self.off_cm, self.n_out = None, False, None, 0.0, 0      # the road and the survey as they were where it was sure of them last; the trip off the road still has to go out of the survey; what outside() says; for so many cm it is beside the road; in so many pictures it drove away from it

    def even_row(self, img, tilt):
        """Does this picture show a row of dashes with even gaps, if the camera sits like that?"""
        found, row = DASHES(img, floor_row(tilt)), []
        look, eyes.dashes = eyes.dashes, lambda *_: (list(found[0]), found[1])       # both ways round need the same dashes: look only once
        try:
            for eyes.CLOCKWISE in (True, False):
                row = max(row, eyes.middle_line(img, floor_row(tilt)) or [], key=len)
        finally:
            eyes.dashes = look
        if len(row) < 3:
            return False
        lens = list(LENS)
        lens[4] = tilt
        x, y = floor(np.array([q[2] for q in row]), np.array([q[3] for q in row]), lens)
        gaps = np.hypot(np.diff(x), np.diff(y))
        return bool(gaps.std() < EVEN * gaps.mean())                                 # not true for nan either

    def usual_tilt(self, img):
        """The search has found another tilt, perhaps while somebody carried the car: where the usual one shows the road, that one counts"""
        if self.searched and self.even_row(img, TILT):
            sits(TILT, LENS[5])
            self.hope, self.none, self.searched = (LENS[4], LENS[5]), 0, False
        return not self.searched

    def other_tilt(self, img, row):
        """row = the dashes in a row that it sees with the tilt it believes. None for some pictures: it tries one other tilt a picture and takes the first one that shows an even row twice shortly after another"""
        self.none = 0 if row else self.none + 1
        if self.none < 4:
            self.rowed = {}
            return
        tilt = OTHERS[self.none % len(OTHERS)]
        if tilt == LENS[4] or not self.even_row(img, tilt):
            return
        if self.none - self.rowed.get(tilt, -99) <= 2 * len(OTHERS):
            sits(tilt, LENS[5])
            self.hope, self.none, self.searched = (LENS[4], LENS[5]), 0, True
        self.rowed[tilt] = self.none

    def which_ink(self, look, flip):
        """Is it black ink on a bright board or bright ink on a dark road? The right one shows a row of dashes. look = the picture, flip = the other way round than believed. Returns the row in it"""
        row = []
        for eyes.CLOCKWISE in (True, False):
            row = max(row, eyes.middle_line(look) or [], key=len)
        if flip and row:                                                             # real ink stands out from what is around it; the gaps between dark dashes do not
            grey = look.mean(2).astype(np.float32)
            far = cv2.blur(grey, (41, 41)) - grey
            row = row if np.median([far[min(max(int(q[3]), 0), 359), min(max(int(q[2]), 0), 639)] for q in row]) > INK else []
        self.rows[flip] = 0.7 * self.rows[flip] + 0.3 * len(row)
        return row

    def turned_round(self):
        """The other one it is, surely"""
        if self.rows[1] <= 2.5 or self.rows[1] <= 2 * self.rows[0] + 1:
            return False
        self.flip, self.rows = not self.flip, self.rows[::-1]
        return True

    def wait(self, img, t, n=None):
        """The car stands and looks: dark or bright ink, how does the camera sit?"""
        self.beat.when(t, n)
        self.n_wait += 1
        flip = self.n_wait % 3 == 0
        look = 255 - img if flip != self.flip else img
        if not flip:
            ink, walls = eyes.dashes(look)
            self.marks, self.walls = [q for q in ink if q[4] < 0.75], walls
        search = self.lane.track is None                                             # on a road it knows it has measured in a whole lap how the camera sits: in a hand, or in front of few dashes, it would only find a wrong tilt
        if self.n_wait % 6 in (0, 1):
            row = self.which_ink(look, flip)
            if not flip and search:
                self.usual_tilt(look)
                self.other_tilt(look, row)
            self.turned_round()
        elif not flip and search and self.none:                                      # nothing yet: the pictures between are used as well
            self.other_tilt(look, [])
        self.turned.see(img)
        if self.parked is not None:                                                  # is it still where it stopped? A hand or a leg before the camera does not move it: the place is not forgotten, it counts again as soon as it sees the same
            here = self.sees_it(img, REST_N)
            self.moved_n, self.stood = 0 if here else self.moved_n + 1, (self.stood[0] + here, self.stood[1] + 1)

    def start(self, circles=False, learn=False):
        """learn: only the warm-up lap, and all of it anew. It stops by itself as soon as it knows the road and the fastest path. After that the race begins at the very place where it stands, if nobody has moved it"""
        found, lens = self.searched, list(LENS)
        self.forget(road=learn and self.lane.track is not None)
        if found:                                                                    # while it stood it has found how this camera sits: that stays
            LENS[:], self.searched, self.hope = lens, True, (lens[4], lens[5])
        self.circles, self.running, self.only_learn = circles, True, learn
        if circles or learn:
            self.parked = None
        elif self.stays:
            self.from_here()

    def from_here(self):
        """The race begins at the very place where it stopped"""
        (p, _, self.flip), self.parked = self.parked, None                           # what it took for ink while something covered the camera does not count, nor the time until now
        p.t = None
        self.believe(p)

    def sees_it(self, img, rest=0):
        """Does it see what it saw when it stopped? rest: only so many pictures after that it still comes to rest, these are kept as well"""
        views, now = self.parked[1], view(img)
        if len(views) <= rest:
            views.append(now)
        return any(same_view(q, now) for q in views)

    def stop(self):
        ready = self.note is not None and not self.circles and self.note[4] == "MAP READY" and self.place is not None and not self.place.lost
        self.parked, self.moved_n, self.stood = (self.place, [view(255 - self.picture if self.flip else self.picture)], self.flip) if ready else None, 0, (0, 0)
        self.running = False

    @property
    def stays(self):
        """It has stopped after its warm-up lap and still stands there: the race can begin from here at once"""
        return self.parked is not None and self.moved_n <= MOVED_N

    # ---- pictures
    def chains(self):
        """The dashes in front as the eyes connect them, for both ways round"""
        out = []
        for eyes.CLOCKWISE in (True, False):
            q = eyes.middle_line(self.picture)
            if q:
                out.append([(c[2], c[3]) for c in q])
        return out

    def see(self, img, t, n=None):
        """n = the number of the picture, counted where it arrived"""
        if self.circles:
            self.note = (t,)
            return
        if self.parked is not None:                                                  # something was before the camera when the race began: if it still stands there these pictures will show it
            if self.sees_it(img):
                self.from_here()
            elif self.cm > GONE_CM:
                self.parked = None
        if self.searched and not self.n_see and self.lane.track is None:             # the first pictures of a drive: before anything is seen with a wrong tilt
            self.usual_tilt(255 - img if self.flip else img)
        if self.note is not None and self.note[4] == "NO LINE" and not self.n_see and self.lane.track is None and not self.things:       # no road since the start: perhaps something under the car (a chequered line) misled it while it waited
            self.n_wait += 1
            if self.n_wait % 2:
                flip = self.n_wait % 4 == 1
                self.which_ink(255 - img if flip != self.flip else img, flip)
                if self.turned_round():
                    self.lane.fresh()
                    self.new_survey()
                    self.moved = Moved()
        before, t, X = self.t_seen, self.beat.when(t, n), self.lane.X
        self.t_seen = t
        dt = 0.0 if before is None else t - before
        turn = self.turned.see(img) if self.turn_given == "look" else self.turn_given
        self.things = self.on_the_road(img, t, turn, float(X[3]) * dt)
        if self.things and self.others is not None:                                  # nobody shall take another car for dashes, lines or a floor that moves
            img = self.others.hide(img, self.things)
        img = 255 - img if self.flip else img
        way = self.moved.see(img, float(X[4] * X[3]) * dt if turn is None else turn, dt, float(X[3]), X[3] < 6.0 or self.lane.car.back(t), [q["box"] for q in self.things])
        self.beat.learn(turn, None if way is None else float(way))
        found = eyes.dashes(img)
        if self.things and self.others is not None:                                  # the pieces of lines and dashes that go on behind it are no dashes
            found = self.others.whole(found[0], self.things), found[1]
        self.picture = img
        look, eyes.dashes = eyes.dashes, lambda *_: (list(found[0]), found[1])       # chains() needs the same dashes: look only once
        try:
            self.marks, self.walls = [q for q in found[0] if q[4] % 1 < 0.75], found[1]
            self.few = self.few + 1 if len(self.marks) < 2 else 0
            self.think(t, line_points(found[1]), turn, self.chains, way)
        finally:
            eyes.dashes = look

    def on_the_road(self, img, t, turn, gone):
        """Other cars in this picture (see other.py): turned by so much and gone so far since the last one"""
        if self.given is not None:
            return list(self.given(t) if callable(self.given) else self.given)
        if self.others is None:
            return []
        word = self.note[4] if self.note is not None else "NO LINE"
        on = self.rival.things or self.back is None and word in ("LEARN", "FIND", "RACE", "READY")      # in a hand, beside the board or on the way back to the road other things look like a car
        self.others.met = self.rival.expects(t)
        known = near_road(Further(self), turn or 0.0, gone, HALF) if on else None
        if known is not None and word == "RACE" and self.place is not None and not self.place.lost:      # another car right before us hides the dashes: fewer of them fit then, and just then it has to be seen. (Really lost it says so after 0.3 s)
            known["sight"] = 1.0
        blind = self.back is None and word in ("LEARN", "FIND", "HOLD", "NO LINE") and (known is None or known["sight"] <= SEES_ROAD or abs(self.cm) < START_CM)      # it does not know its road, or it has just been put down: a car right before our nose hides the dashes
        return self.others.look(img, t, LENS, known, straight_on(self, turn or 0.0, gone) if blind else None)

    def before_nose(self, things):
        """How many cm before our nose stands something that our car would drive into when it goes straight on? 99 = nothing"""
        return min((z["ahead"] - NOSE for z in things if z["left"] > -OUR_HALF - 0.3 and z["right"] < OUR_HALF + 0.3), default=99.0)

    def stands_before(self, t, word):
        """No throttle: something stands right before our nose, and rival.py can not say where it is, because no road is known (or, in the warm-up lap, perhaps a wrong one)"""
        if self.others is None or word not in ("LEARN", "FIND", "HOLD", "NO LINE") or self.rival.side or self.rival.first and word != "NO LINE":
            return False
        first = self.t_first is None or t - self.t_first < UNSURE_S                  # one look is enough before it begins to drive
        return self.before_nose(self.things + (self.others.raw if first else [])) < (NO_ROAD if word == "NO LINE" or first else AT_NOSE)

    def think(self, t, lines, turn, chains, way=None):
        """What the picture says about the road and the place of the car, and what follows from it for act()"""
        lane = self.lane
        self.turns.append((t, turn, float(lane.X[3])))
        if self.wrong is not None and self.still_wrong(t, lines, turn, way):
            return
        self.rolls = 1.0 if self.back is not None else self.rolls + 0.2 * ((way is not None and abs(way) > 0.1) - self.rolls)
        if self.place is not None:
            self.known_road(t, lines, turn, way)
        else:
            track, lane.track = lane.track, None                                     # lane.py must not lay the known road over what it sees here: this may be another road, and seek() wants a proof first
            try:
                lane.see(t, self.marks, lines, self.walls, chains, turn, way)
            finally:
                lane.track = track
            self.learn_road(t, lines, turn, way)
            if self.place is None and self.knows():
                self.seek(t, lines, turn, way)
            if self.wrong is None and self.turned_back(t):
                self.wrong = True
            if self.wrong is not None:
                self.spun, self.t_road, self.back, self.road, self.job, self.note = 0.0, t, None, None, None, (t, lane.X.copy(), None, 0.0, "WRONG WAY", 0.0)
                return
        self.sides = lane.on_floor(np.asarray(lines, float)) if len(lines) >= 5 else None
        if turn is not None:
            self.bent += turn
        self.t_first = t if self.t_first is None else self.t_first
        none = self.note is not None and self.note[4] == "NO LINE" and len(lane.p) >= 3
        self.t_gone = (t if self.t_gone is None else self.t_gone) if none else None
        if self.t_gone is not None and t - self.t_gone > GONE_S and lane.ring is None:   # off the road or carried away in the warm-up: what it made up there must not stay in the map
            lane.fresh()
            self.new_survey()
            lane.lost, lane.t_near, self.t_gone = lane.lost + 1, None, None
        if len(lane.p) < 3:
            if self.picture is not None and lane.track is None and not self.n_see and not self.things:   # it has not seen any road yet, and no other car hides it
                self.other_tilt(self.picture, [])
            self.note = (t, lane.X.copy(), None, None, "NO LINE")
            self.rescue(t)
            return
        self.n_see += 1
        if lane.ring is None:
            self.job = None
        elif self.track is None or self.track["at"] is not lane.track:               # the lap is closed: work the whole track out, a bit with every second picture
            if self.job is None:
                self.job, self.road = self.learn_track(), None
            for _ in range(2):
                if next(self.job, self) is self:
                    self.job = None
                    break
        near = max(lane.t_near, lane.t_line or lane.t_near) if lane.t_near is not None else t
        self.blind = 0.0 if near == t else self.blind + lane.X[3] * max(0.0, min(t - self.t_way, 0.2))
        self.t_way = t
        if lane.ring is not None and self.track is not None and self.track["at"] is lane.track:
            self.race(t, near)
            if self.note[2] is not self.track and not self.note[2].get("same"):       # around another car, or behind it: that says nothing about the way and the gear
                self.leg, self.care["last"] = None, None
            elif self.auto and not self.only_learn:
                self.shift(t)
        else:
            self.follow(t, near)
        self.rescue(t)

    # ---- off the road
    def beyond(self, road, x, y, th, length):
        """Forward from here with the best steering: how far is the middle of the car beyond a solid line (cm, minus = on the road) every STEP cm, and beyond which one at the beginning (+1 = left)"""
        way, scale, out, first, s = road.get("again", road["way"]), road.get("scale", 1.0), [], 1, None
        for i in range(max(int(length / STEP), 1)):
            s, side, a = self.on(road, x, y, th, s)
            at, mid = (s - road["s0"]) * scale, side + MIDDLE * math.sin(a)
            j = int(at / STEP)
            j = j % len(way.left) if road["ring"] else min(max(j, 0), len(way.left) - 1)
            left, right = mid - float(way.left[j]), -mid - float(way.right[j])
            first = first if i else 1 if left > right else -1
            out.append(max(left, right))
            k = way.steer(at / STEP, x, y, th) if isinstance(way, Line) else way.steer(at, side, a)
            x, y, th = x + STEP * math.cos(th + 0.5 * k * STEP), y + STEP * math.sin(th + 0.5 * k * STEP), th + k * STEP
        return np.array(out), first

    def swing(self, road, x, y, th, turn, known, limit=0.0, v=0.0):
        """With the wheels at the stop from here on (turn 1 = left): how far beyond the outer line of the bend does the middle of the car come before the bend is over or the known road ends (cm, minus = room), and after how many cm is it at that line. v = its speed: the faster, the wider it turns (cm/s, 0 = it starts from standing)"""
        way, most, at, s, scale = road["way"], -99.0, None, None, road.get("scale", 1.0)
        left, right = road.get("wide", (way.left, way.right))
        k = (1.0 if self.stops[turn < 0][0] else WIDER if turn > 0 else 1.0) * turn * self.tightest()[turn < 0]
        for i in range(max(int(min(known, 40.0) / STEP), 1)):
            s, side, a = self.on(road, x, y, th, s)
            j = int((s - road["s0"]) * scale / STEP)
            j = j % len(left) if road["ring"] else min(max(j, 0), len(left) - 1)
            mid = side + MIDDLE * math.sin(a)
            out = -mid - float(right[j]) if turn > 0 else mid - float(left[j])
            most, at = max(most, out), i * STEP if at is None and out > limit else at
            if turn * a > 0.15 and turn * mid > 0.0:                                 # it has come round to the inside: from here on it needs less
                break
            q = k * min(grip(math.sqrt(max(v * v - 2 * GENTLY * i * STEP, 0.0))), 1.0)      # and it gets slower on the way as the plan does
            x, y, th = x + STEP * math.cos(th + 0.5 * q * STEP), y + STEP * math.sin(th + 0.5 * q * STEP), th + q * STEP
        return most, at

    def outside(self):
        """Is a solid line between the middle of the car and the dashes near it? Where they lie the survey knows from the pictures of the last cm of way, whatever the car believes about its road.
        (cm beyond that line, 0 = it is on a road; to which side it has to turn to come back, 1 = left; how much it drives away from the line, sine of the angle), or None: no dash near"""
        V = self.survey
        k, w = np.nonzero((V.N >= 3) & (V.near[:, 0] < DASH_CM[1]) & (V.gone - V.last < LATELY_CM))[0], np.nonzero((V.ZW > 25) & (V.gone - V.zlast < LATELY_CM))[0]
        if not len(k):
            return None
        x, y, a = V.pose[-1]
        turn = np.exp(-1j * a)
        here = x + 1j * y + MIDDLE * np.conj(turn)
        dash, line, along = (V.L[k, 0] + 1j * V.L[k, 1] - here) * turn, (V.Z[w] - here) * turn, V.along(w) * turn      # cm ahead of the middle of the car + 1j left of it
        a, b = -line * np.conj(along), (dash[:, None] - line) * np.conj(along)       # car and dashes, seen from every piece of a line
        at = a.real + (b.real - a.real) * a.imag / np.where(a.imag == b.imag, 1.0, a.imag - b.imag)
        cut = (a.imag * b.imag < 0) & (np.abs(at) < 1.6)
        far, free = np.abs(dash), ~cut.any(1)
        if far[free].min(initial=99.0) < DASH_CM[0]:
            return 0.0, 0, 0.0
        if free.all() or far[~free].min() > DASH_CM[1]:
            return None
        j = np.nonzero(cut[np.where(free, 99.0, far).argmin()])[0]
        j = j[np.abs(a.imag[j]).argmin()]
        side = 1 if a.imag[j] * along[j].real > 0 else -1                            # 1 = it is left of the line, the way the car looks
        return abs(float(a.imag[j])), -side, -side * float(along[j].imag) * (1 if along[j].real > 0 else -1)

    def astray(self, t):
        """Do the pictures of the warm-up lap say that it is off the road and does not come back? 0 = no, else the side to which it has to turn (1 = left)"""
        lane, went = self.lane, self.lane.car.gone
        self.cm += went
        self.out = self.outside() if self.place is None and self.closing is None else None      # while the survey is worked on nothing new goes into it
        if self.rolls < 0.1:                                                         # it stands, or a hand carries it: where it was before says nothing any more
            self.kept = None
        if self.out is None:
            return 0
        far, turn, away = self.out
        if not far:
            self.off_cm, self.n_out = 0.0, 0
            if self.back is None and lane.quality > FIRM and lane.t_near == t and self.note[2] is not None:
                self.good += abs(went)
                self.tries = 0 if self.good > GOOD_CM else self.tries
                if not self.undo and (self.kept is None or abs(self.cm - self.kept[0]) > 3.0):
                    self.kept = self.cm, {q: kept_as_is(getattr(lane, q)) for q in CHAIN}, self.survey.mark(), lane.X[:3].copy(), self.survey.pose[-1].copy()
            return 0
        self.off_cm += abs(went)
        self.n_out = self.n_out + 1 if away > AWAY and far > AWAY_CM or away > -AWAY and self.off_cm > ASIDE_CM else 0
        return turn if self.n_out >= OFF_N and self.kept is not None and self.tries < TRIES and self.rolls > FLOOR else 0

    def pull_back(self, t, turn):
        """Off the road: backwards with the wheels to the other side, and with the road as it was where it was sure of it. What it took for its road since then was perhaps another one,
        and so was the place of the car on it: how it came from there to here the survey knows better"""
        lane = self.lane
        self.back = dict(t=t, turn=turn, at=None, stuck=False, mine=True)
        self.backs, self.slips, self.tries, self.good, self.n_off, self.n_out = self.backs + 1, self.slips + 1, self.tries + 1, 0.0, 0, 0
        for q, z in self.kept[1].items():
            setattr(lane, q, kept_as_is(z))
        (x, y, a), (x0, y0, a0), (x1, y1, a1) = *self.kept[3:], self.survey.pose[-1]
        d = complex(x1 - x0, y1 - y0) * np.exp(1j * (a - a0))
        lane.X[:3], self.road = (x + d.real, y + d.imag, a + a1 - a0), None

    def rescue(self, t):
        """Is the car off the road, and forwards it does not come back? Then it is pulled back. And while it rolls back: does it come back forwards now?"""
        if self.t_stop is not None:                                                  # the warm-up lap is over, it only stops
            return
        note, b, road = self.note, self.back, self.note[2]
        turn = self.astray(t)
        if b is not None and "mine" in b and self.place is None:
            self.lane.t_near = t                                                     # nothing new is hooked on to the road from here
        if turn and b is None and t - self.t_back > AGAIN_S:
            return self.pull_back(t, turn)
        if self.t_move is None or abs(self.lane.X[3]) > STUCK_V or abs(self.lane.car.cmd[-1][2] - 0x80) <= 8 or road is not None and road.get("behind"):      # it stands behind another car: it does not hang
            self.t_move = t
        if b is not None and t - b["t"] > BACK_S:
            b = self.back = self.go_on(t)
        x, y, th, v = self.ahead(note, t)
        if b is not None and "room" in b:                                            # it makes room before a car that stands
            here, behind = (self.beyond(road, x + q * math.cos(th), y + q * math.sin(th), th, STEP)[0][0] for q in (v * BRAKE_S, v * BRAKE_S - 1.5)) if road is not None else (-9.0, -9.0)
            rolled = math.hypot(x - b["at"][0], y - b["at"][1]) if b["at"] is not None else 0.0
            if t - b["t"] > b["long"] or b["at"] is not None and (rolled > ROLL[1] or rolled - v * BRAKE_S > b["far"] - ROLL_STOPS or self.rival.gap - v * BRAKE_S > b["until"] or behind > max(here, 0.7)):       # far enough, or it would leave the road backwards
                self.back = self.go_on(t)
            return
        self.n_lock = self.n_lock + 1 if b is None and road is not None and note[4] == "LEARN" and self.steer in (0x00, 0xFF) else 0
        self.cm_firm = self.cm if self.lane.quality > FIRM else self.cm_firm
        if self.n_lock >= LOCKED_N and self.tries < TRIES and self.cm - self.cm_firm < SURE_CM and self.rolls > FLOOR and t - self.t_back > SAVE_AGAIN and t - self.t_move < MOVES_S:
            turn, known = 1 if self.steer == 0x00 else -1, self.road[2] - (self.lane.at - road["at"])
            far, at = self.swing(road, x, y, th, turn, known, CROSSES)
            if far > CROSSES and at is not None and at < abs(v) * BRAKE_S + LAST_CM:
                self.back = dict(t=t, turn=turn, at=None, stuck=False, mine=True, tight=True, seen=(road, known))
                self.backs, self.tries, self.good, self.n_off, self.n_lock = self.backs + 1, self.tries + 1, 0.0, 0, 0
                return
        self.cm_sure = self.cm if self.lane.quality > 0.8 else self.cm_sure
        if b is None and (note[4] in ("RACE", "READY") or note[4] == "FIND" and road is self.track) and self.k_now is not None and (self.lane.quality > 0.8 or self.cm - self.cm_sure < LATE_CM and self.rolls > FLOOR and not self.place.lost) and t - self.t_back > SAVE_AGAIN and t - self.t_move < MOVES_S and self.rival.may_back_up(t):
            turn = 1 if self.k_way > 0 else -1                                       # not k_now: guard() steers away from the inner line too, that is no turn
            if abs(self.k_way) > 0.8 * self.tightest()[turn < 0] * min(grip(max(v, 0.0)), 1.0):      # nearly as tightly as it can at this speed
                s, side, a = self.on(road, x, y, th)
                j = int(s * road["scale"] / STEP) % len(road["v"])
                over, last = (TIGHT_OVER if road["hard"][j] else OVER, LAST) if road["tight"][j] else (SAVE, SAVE_LAST)      # a turn that is tighter than the car can (hard), the road around it (tight), or any other bend: does it still fit from here?
                far, at = self.swing(road, x, y, th, turn, 40.0, over, max(v, 0.0))
                if far > over and at is not None and at < abs(v) * BRAKE_S + last:
                    if v > SLIDES[bool(road["hard"][j])]:
                        if self.cm > self.calm_to:
                            self.calm_to = self.cm + SLIDE_CM
                            if not road["hard"][j] and road is self.track and self.care is not None and road["at"] is self.care["at"]:
                                self.touched(j, int(turn > 0))
                                self.t_touch, self.clean, self.leg = t, 0, None
                        return
                    self.back = dict(t=t, turn=turn, at=None, stuck=False, tight=True)
                    self.backs, self.n_off = self.backs + 1, 0
                    return
        if road is None:
            self.n_off = 0
            if b is not None and b["at"] is not None and math.hypot(x - b["at"][0], y - b["at"][1]) > BACK_CM[1]:
                self.back = self.go_on(t)
            return
        if b is None:
            if t - self.t_back < AGAIN_S:
                return
            if t - self.t_move > STUCK_S:
                self.back = dict(t=t, turn=1 if (self.k_now or 0.0) > 0 else -1, at=None, stuck=True)
            else:
                sure = self.lane.quality > 0.4 and note[4] in ("LEARN", "FIND", "RACE", "READY") and (self.place is None or not self.place.lost) and self.rolls > FLOOR and (self.out is None or self.out[0] > 0)      # not in a hand, and not while the pictures show a road around it
                out, side = self.beyond(road, *note[1][:3], STEP)
                self.n_off = self.n_off + 1 if sure and out[0] > OFF else 0
                if self.n_off >= OFF_N:
                    way, _ = self.beyond(road, x, y, th, RETURN)
                    if way.min() > 0.0 or way.max() > out[0] + FURTHER:
                        if self.place is None and self.closing is None and self.kept is not None:
                            return self.pull_back(t, -side)
                        self.back = dict(t=t, turn=-side, at=None, stuck=False)
            if self.back is not None:
                self.backs, self.slips, self.n_off = self.backs + 1, self.slips + 1, 0
        elif b["at"] is not None:
            roll = v * BRAKE_S                                                       # so far it still rolls when the throttle turns round
            gone = math.hypot(x - b["at"][0], y - b["at"][1]) - roll
            now, here, behind = (self.beyond(road, x + d * math.cos(th), y + d * math.sin(th), th, STEP)[0][0] for d in (0.0, roll, roll - 1.5))      # where it is, where it will stand when it goes forward now, and a little further back
            way, _ = self.beyond(road, x + roll * math.cos(th), y + roll * math.sin(th), th, RETURN)
            if b["stuck"] and t - b["t"] > SHAKE_S and gone + roll < 1.0:
                self.back = self.go_on(t)
                return
            fine = b["stuck"] or way.min() < -0.5 and way.max() < here + 1.0
            if "tight" in b and (road["ring"] or self.road is not None):
                it, known = (road, 40.0) if road["ring"] else (road, self.road[2] - (self.lane.at - road["at"]))
                if not road["ring"]:                                                 # backwards the dashes ahead are often gone from the picture: then the road as it was when it decided to back up
                    it, known = b["seen"] if "seen" in b and b["seen"][1] > known else (it, known)
                    known = max(known, LOOKS_CM)
                stand = it, x + roll * math.cos(th), y + roll * math.sin(th), th, b["turn"]
                far = self.swing(*stand, known)[0]
                fine = far < -FITS or bool(road["ring"]) and far < self.swing(*stand, STEP)[0] + 0.1      # it fits with room. Or forwards it only gets away from the line: further back would be worse
            beside = "mine" in b and self.out is not None and self.out[0] > 0        # the pictures still show a line between it and the road, whatever it believes
            if gone > (BACK_MOST if "tight" in b else BACK_CM[1]) or not beside and (gone > (BACK_CM[1] / 2 if b["stuck"] else BACK_CM[0]) and fine or gone > 1.0 and (here < 0.0 or here > now + 0.05) and behind > max(here, -0.8)):       # and it must not leave the road backwards
                self.back = self.go_on(t)

    def go_on(self, t):
        """The end of backing up: forward again"""
        self.t_back, self.t_move, self.k_now, self.throttle = t, t, None, Throttle(self.push)
        if "mine" in self.back:
            self.undo, self.off_cm, self.slow_to = True, 0.0, self.cm + SLOW_CM

    # ---- the warm-up lap: learned once, from everything in it together
    def learn_road(self, t, lines, turn, way):
        """survey.py keeps what is seen and driven. When the car has come round, the whole road is worked out from it, a bit with every picture, while the car drives on"""
        lane, V = self.lane, self.survey
        if self.undo and self.closing is None:                                       # nothing of the trip off the road goes into the map, only where the car stands now
            if self.kept is not None:
                V.back_to(self.kept[2], t)
            self.undo, self.asked = False, False
        if self.closing is None:
            V.open = tuple(q or v for q, v in zip(lane.open, V.open))                # a side that was wide only on one piece as well
            V.add(t, lane.car.gone, lane.car.bent, self.marks, lines, turn is not None, self.doubt(t), self.in_front())
            self.n_new += 1
            if self.asked and self.asked != self.core.job:                           # something else was asked since then, that answer would not be this one: it asks again soon
                self.asked = False
            if self.asked:                                                           # the other processor core looks whether the car has come round
                answer = self.core.answer()
                if answer is None:
                    return
                self.asked, (same, V.report) = False, answer[0] or (None, None)
            elif self.back is not None:                                              # first back on the road
                return
            elif self.n_tilt < len(TILT_CM) and V.gone > TILT_CM[self.n_tilt] + KNOWN_CM * self.knows():
                self.film, self.closing = deque(), self.learn_tilt(self.knows())
                return
            elif self.n_new % ROUND_N:
                return
            elif self.cm >= self.look_cm and V.far_enough():
                self.core.ask(LOOK_N, come_round, V.light())
                self.asked = self.core.job
                return
            else:
                same = None
            if same is None:
                return
            car = copy.copy(lane.car)                                                # the car as it is now: from here its way is gone through again on the new road
            car.X, car.P, car.unsure = lane.X.copy(), car.P.copy(), car.unsure.copy()
            self.film, self.closing, self.strikes = deque(), self.close_lap(same, car), STRIKES      # it has come round: no more search, this road is known in a moment
        else:
            self.film.append((t, self.marks, lines, turn, way, lane.car.gone, lane.car.bent, self.doubt(t), self.in_front()))
        try:
            if next(self.closing, self) is self:
                self.closing = None
        except Exception:                                                            # a mistake while the lap was worked out: the pictures of the time since then are missing, so the lap begins anew from here
            lane.fresh()
            lane.track = self.known[0]
            self.new_survey()
            raise

    def doubt(self, t):
        """How unsure is the way of this picture (cm)? While the car is pulled back the wheels slip and it nods"""
        return BACK_ERR if self.lane.car.back(t) else 0.0

    def in_front(self):
        """The middle of the road just in front of the car, as it is believed now: cm ahead of the rear axle + 1j cm left, every 2 cm"""
        if self.road is None or self.road[0]["ring"] or self.blind > 3.0 or self.lane.quality < 0.4:
            return ()
        road, _, known, _ = self.road
        i = int((self.lane.at - road["s0"]) * 2)
        j = np.arange(max(i, 0), min(i + 2 * int(min(known - (self.lane.at - road["at"]), 13.0)), len(road["x"])), 4)
        a, b = self.lane.to_car((road["x"][j], road["y"][j]))
        return a + 1j * b

    def knows(self):
        """Is this, as far as it can tell, the road it has learned?"""
        return self.lane.track is not None and self.strikes < STRIKES and self.like_known()

    def calculate(self, n, what, *facts):
        """answer = yield from calculate(...): the other processor core works it out while the car drives on. Something else may be asked in between (a place was believed and the next way was asked for,
        then the place was wrong): that answer would not be this one, so it asks once more"""
        answer = asked = None
        while answer is None:
            if asked != self.core.job:
                self.core.ask(n, what, *facts)
                asked = self.core.job
            yield
            answer = self.core.answer() if asked == self.core.job else None
        return answer

    def learn_tilt(self, known):
        """How does the camera sit today? If it is not as believed, everything seen until now goes through the right lens once more, and the car drives on with that"""
        V, changed, scale = self.survey, 0, 1.0
        answer = yield from self.calculate(TILT_N, how_it_sits, list(LENS), V.bare(), self.hope)
        self.n_tilt, first = self.n_tilt + 1, self.n_tilt == 0 and not known
        if answer[0] is not None:
            tilt, roll, err, longer, W = answer[0]
            self.searched = self.searched and err >= TILT_ERR                        # worked out from the road: this one stays
            much = abs(tilt - LENS[4]) / (KNOWN_MIN if known else TILT_MIN[0]), abs(roll - LENS[5]) / (KNOWN_MIN if known else TILT_MIN[1]), abs(W.yaw - LENS[7]) / (KNOWN_MIN if known else TILT_MIN[2])
            if err < TILT_ERR and max(much) > 1 and not (first and tilt < LENS[4]):
                changed, scale = len(self.film), longer                              # the way in these pictures was still read with the wrong lens
                power = self.lane.car.power
                self.tilted(tilt, roll, scale, W.yaw)
                self.lane.car.power = min(max(power * scale, min(power, 1.0)), max(power, 1.0))      # how fast it is was known in true cm before this drive, only what it learned since was measured with the wrong lens: back towards 1, never past it
                self.survey = W
            self.tilts.append((V.t[-1], tilt, roll, err, longer, bool(changed)))
        yield from self.catch_up(changed, scale)

    def tilted(self, tilt, roll, scale=1.0, yaw=None):
        """The camera sits differently than was believed"""
        self.lane.tilted(tilt, roll, scale, yaw)
        self.lane.before = None
        sits(tilt, roll)
        self.turns = deque(((t, turn, v * scale) for t, turn, v in self.turns), 1500)
        self.moved, self.road, self.look, self.kept = Moved(), None, None, None

    def catch_up(self, changed=0, scale=1.0):
        """What was seen while something else was worked out goes into the survey"""
        k = 0
        while self.film:
            t, marks, lines, turn, way, gone, bent, err, middle = self.film.popleft()
            self.survey.add(t, gone * (scale if k < changed else 1.0), bent, marks, lines, turn is not None, err, () if k < changed else middle)
            k += 1
            if k % 4 == 3:
                yield

    def close_lap(self, same, car):
        """Work out the road and the place of the car on it"""
        lane, V, answer = self.lane, self.survey, None
        late, road = self.learn_delay(), self.calculate(ROAD_N, whole_road, list(LENS), V, same)
        while answer is None:
            try:
                next(road)
            except StopIteration as e:
                answer = e.value
            else:
                next(late, None)                                                     # how quickly it answers today: meanwhile, not afterwards, the race begins that much sooner
                yield
        q = answer[0]
        if q is None or q["ring"] is None:                                           # that is no road: go on with the lap
            if self.core.error == TOO_LONG:                                          # a tangle: with more pictures it only takes longer. The lap begins anew from here
                self.new_survey()
                return
            yield from self.catch_up()
            return
        hole, end = q["hole"]
        if hole > max(HOLE_CM, HOLE_GAPS * q["road"]["gap"]) and V.gone < HOLE_LAPS * q["road"]["S"]:                  # it was off the road there and has seen nothing of it: that piece is only guessed, and every lap of the race would go wrong there. On with the warm-up until it has seen it
            z, S = q["road"]["z"], q["road"]["S"]
            here = np.abs(z - complex(*q["end"][:2])).argmin() * S / len(z) + sum(f[5] for f in self.film)
            self.look_cm = self.cm + (end - here) % S + HOLE_MORE
            yield from self.catch_up()
            return
        car.X[5:8], car.delay = lane.X[5:8], lane.car.delay                          # what it learned about its steering since
        self.tilted(q["tilt"], q["roll"], yaw=q["yaw"])                                            # a whole lap says it best
        r, ring, V.road, V.like = q["road"], q["ring"], q["road"], q["like"]
        p = Place(ring, (*q["end"], car.X[3], *car.X[5:8], 1.0), q["t"], car=car)
        while True:                                                                  # what was seen since the lap was closed, on the new road
            for _ in range(min(4, len(self.film))):
                p.see(*self.film.popleft()[:5])
            if not self.film:
                break
            yield
        lane.know(r)
        lane.X[:], lane.at, lane.off, lane.quality, lane.t_near = p.X, p.at, p.off, p.quality, p.t
        p.car, p.cmd = lane.car, lane.car.cmd
        sent = list(lane.car.cmd)
        for s, P in zip(*q["went"]):                                                 # the whole lap once more: how tightly did it turn with the wheels at the stop?
            self.full_lock(s, *P, sent)
        self.arc = []
        self.known, self.gap, self.strikes, self.trial = (lane.track, ring), V.gap, 0, None
        self.plans, self.bad, self.lost_in, self.took, self.leg, self.more_job, self.down, self.clean = {}, {}, {}, {}, None, None, False, 0      # another road, or the same one learned anew: what went wrong before says nothing about it
        if self.auto:
            self.set_gear(FIRST - (self.slips > 0) if self.narrow() > 0.8 else 1)    # on a narrow road the race begins in the lowest gear, and a turn it could not take forwards in the warm-up wants care
        self.passed = self.laps                                                      # in a race it was lost and has learned the road anew: what it drove since then counts too
        self.place, self.t_lost, self.look, self.road, self.job = p, None, None, None, None
        self.roads, self.left, self.before_trial = self.roads + 1, None, None

    def start_here(self):
        X = self.lane.X
        return (*X[:4], *X[5:8], 4.0)

    def known_road(self, t, lines, turn, way=None):
        """The road is known: place.py weighs all possible places on it and says where the car is"""
        lane, p = self.lane, self.place
        p.see(t, self.marks, lines, turn, way)
        S = lane.ring
        d = (p.at - lane.at + S / 2) % S - S / 2
        lane.at, lane.off, lane.quality, lane.seen = p.at % S, p.off, p.quality, len(self.marks)
        lane.way, lane.since, self.passed = lane.way + d, lane.since + d, self.passed + d / S
        lane.car.X[:], lane.car.t = p.X, t
        if p.quality > 0.8 and not p.lost:
            self.full_lock(t, *p.X[:3])
        else:
            self.arc = []
        if self.trial is not None and self.on_trial(t, lines, turn, way):
            return
        self.dark = 0.0 if p.near else self.dark + abs(p.gone)
        if not p.lost:
            self.t_lost = None
            if self.dark < BLIND_CM:                                                 # a hand or a dark picture does not speak against the place, but nothing says that it is right either
                lane.t_near = t
        elif self.t_lost is None:
            self.t_lost = t
        elif t - self.t_lost > LOST_S:                                               # a hand moved the car, or this is another board: learn what lies ahead, and look for the place again
            self.strikes = self.strikes + 1 if lane.since < 0.4 * S else 0
            self.left = lane.at, self.cm
            lane.fresh()
            lane.lost, lane.t_near, self.place, self.t_lost, self.road = lane.lost + 1, t, None, None, None
            self.new_survey()

    def on_trial(self, t, lines, turn, way):
        """The found place is believed and driven on. Until it is certain the pictures are kept: if it was wrong, the survey of the warm-up lap goes on with them and nothing is lost"""
        lane, p, film = self.lane, self.place, self.trial
        film.append((t, self.marks, lines, turn, way, lane.car.gone, lane.car.bent, self.doubt(t), ()))
        cm = p.test[0]
        self.t_lost = None if not p.lost else t if self.t_lost is None else self.t_lost
        if cm > TRIAL_CM and not p.lost:
            self.trial = self.before_trial = None
        elif self.t_lost is not None and t - self.t_lost > TRIAL_S or self.unfit(p):
            if self.before_trial is not None:
                self.passed, self.left, self.before_trial = *self.before_trial, None
            lane.fresh()
            lane.lost, lane.t_near, self.strikes = lane.lost + 1, t, self.strikes + 1
            self.place, self.t_lost, self.road, self.look, self.trial = None, None, None, None, None
            if self.closing is not None:
                self.film.extend(film)
            else:
                for q in film:
                    self.survey.add(q[0], q[5], q[6], q[1], q[2], q[3] is not None, q[7], q[8])
            return True

    def like_known(self):
        """Do the dashes lie as far apart as on the known road? A board is drawn by hand: on a short piece they often do not"""
        V = self.survey
        return (V.N >= 3).sum() < GAPS or 1 / OTHER < V.gap / self.gap < OTHER

    @staticmethod
    def unfit(p):
        """Do enough dashes, or points of solid lines, or missing dashes, speak against the found place?"""
        _, a, b, c, d, e, f = p.test
        return b > 12.0 and a < UNFIT * (a + b) or d > 40.0 and c < UNFIT * (c + d) or f > 40.0 and e < 0.3 * (e + f)

    def proven(self, p):
        """Is the found place right? True, False (it was wrong) or None (not known yet). Every wrongly believed one before makes it stricter"""
        cm, a, b, c, d, e, f = p.test
        dash, line, seen, hard = a / max(a + b, 1e-6), c / max(c + d, 1e-6), e / max(e + f, 1e-6), 1.0 + self.strikes + 0.5 * (p.ring is self.known[1].against)
        if p.lost or self.unfit(p) or cm > UNSURE_CM * hard:
            return False
        if p.share < 0.8:
            return None
        for far, bend, most, there in PROOFS:                                        # the better everything fits, the sooner it is believed
            if cm > far * hard and p.bend(p.way, 25.0) > bend * hard and min(dash, line if c + d > 30.0 else 1.0, p.quality) > most and seen >= there:
                return True

    def seek(self, t, lines, turn, way):
        """The road is known, but not where the car is on it: many guesses all over the road, until only one place fits what the car sees on its way. The chain and the survey of the warm-up lap go on
        meanwhile: if this is another road, nothing is lost"""
        lane, p = self.lane, self.look
        if p is None or not p.found and (t - self.t_look > SEEK_S or p.way > AGAIN_CM and p.quality < 0.4):      # or none of the guesses fits what it sees: the right place was not among them
            if self.road is None or len(lane.p) < 3 or lane.quality < 0.3:           # first it has to see a road at all
                return
            car = copy.copy(lane.car)
            car.X, car.P = lane.X.copy(), lane.car.P.copy()
            self.n_look += 1                                                         # every second search is for a car that stands the wrong way round
            p = self.look = Place(self.known[1] if self.n_look % 2 else self.known[1].against, None, t, car=car, like=self.on(self.road[0], *lane.X[:3])[1:])
            p.X[3:], self.t_look = lane.X[3:], t
        p.car.cmd = lane.car.cmd
        p.see(t, self.marks, lines, turn, way)
        right = self.proven(p) if p.found else None
        if right is False:
            self.look = None
        elif right and p.ring is self.known[1].against:                              # many a stretch looks the same both ways round, and the search before this one may have begun with a bad picture. Standing still for nothing costs the race: once more the right way round first
            self.n_wrong, self.look = self.n_wrong + 1, None
            self.wrong = p if self.n_wrong > 1 else None
        elif right:
            self.believe(p)

    def believe(self, p):
        """The car is there on the known road. From now on it drives on that, but what it sees is kept until the place is certain"""
        lane, S = self.lane, self.lane.track[2]
        self.before_trial = self.passed, self.left
        if self.left is None:                                                        # the way from the start to here
            self.passed += self.cm / S
        else:                                                                        # so far it has come while it did not know its place: as far as it drove, but so that it ends here
            on = (p.at - self.left[0]) % S
            self.passed += on / S + round((self.cm - self.left[1] - on) / S)
        lane.X[:], p.car, lane.at = p.X, lane.car, p.at
        p.cmd = lane.car.cmd
        lane.lay(*lane.track)
        lane.since = CHECK_CM                                                        # it has stood the test already
        lane.found, self.place, self.t_lost, self.look, self.trial, self.n_look, self.n_wrong = True, p, None, None, [], 0, 0
        p.test[:], p.t_found = 0.0, p.t_found or 0.0                                 # it counts from here on what fits, also at a place that it never had to look for (key W): else the trial would never be over
        if lane.track_wide is not None:
            lane.wide = lane.track_wide.copy()

    def turned_back(self, t):
        """In the warm-up: the dashes were lost for a moment, and those it sees now are the old ones, but they lead back along the road it came from"""
        lane = self.lane
        if lane.before is None or lane.ring is not None or len(lane.p) < 6:
            return False
        (old, last), new = lane.before, lane.p[:, 0] + 1j * lane.p[:, 1]
        if self.t_new is None or self.t_new[0] is not old:                           # the first look at the new chain
            self.t_new = old, t
        if self.t_new[1] - last > BACK_AGAIN_S or len(new) > 20:
            lane.before = None
            return False
        d = np.abs(new[:, None] - old)
        i = d.argmin(1)
        on = d[np.arange(len(new)), i] < BACK_AGAIN
        same = (np.gradient(new) * np.conj(np.gradient(old)[i])).real / np.maximum(np.abs(np.gradient(new) * np.gradient(old)[i]), 1e-6)
        if on.sum() < 6 or on.mean() < 0.8:
            return False
        lane.before = None if same[on].min() > 0 else lane.before                    # it goes on the right way
        return bool((same[on] < -0.8).mean() > 0.8)

    def still_wrong(self, t, lines, turn, way):
        """It waits until somebody turns it: then it turns, or sees no road for a moment, or what it sees does not fit any more. Then it looks anew"""
        lane, p = self.lane, self.wrong
        lane.car.move(t, turn, way)
        self.spun += turn or 0.0
        self.t_road = t if len(self.marks) > 2 else self.t_road
        if p is not True:
            p.see(t, self.marks, lines, turn, way)
        if abs(self.spun) < SPUN and t - self.t_road < AWAY_S and (p is True or not p.lost):
            self.note = t, lane.X.copy(), None, 0.0, "WRONG WAY", 0.0
            return True
        lane.fresh()
        lane.before, lane.t_near, self.look, self.wrong, self.n_look, self.n_wrong = None, None, None, None, 0, 0
        self.new_survey()
        return False

    def half(self, n, s0=0.0, scale=1.0):
        """Distance to the solid lines left and right, every STEP cm of road"""
        wide = self.lane.width(s0 + (np.arange(n) + 0.5) * STEP / scale, HALF)
        return [np.minimum(q, STAYS) for q in wide] if any(self.lane.open) else wide

    def narrow(self):
        """Share of the usual speed for a road as narrow as this one"""
        return float(np.interp(min([h for h in self.lane.half if h] or [HALF]), *NARROW))

    def full_lock(self, t, x, y, th, cmd=None):
        """The car was at x, y, th at time t. With the wheels at the stop it drives a circle: two places and directions on it say how big it is"""
        cmd, a, side = list(self.lane.car.cmd) if cmd is None else cmd, t - self.lane.car.delay - 2 * LAG, None      # a copy: the other thread sends commands meanwhile
        for s, steer, gas in reversed(cmd[:bisect_right(cmd, (t - self.lane.car.delay, 999))]):      # the command that works now, for some time already
            now = -1 if gas <= 0x88 else 0 if steer <= STOPPED[0] else 1 if steer >= STOPPED[1] else -1
            side = now if side in (None, now) else -1
            if s <= a or side < 0:
                break
        if side not in (0, 1) or self.arc and (self.arc[0][4] != side or t - self.arc[-1][0] > 0.15):
            self.arc = []
        if side not in (0, 1):
            return
        self.arc.append((t, x, y, th, side))
        t0, x0, y0, th0, _ = self.arc[0]
        turn, far = wrap(th - th0) * (1 - 2 * side), math.hypot(x - x0, y - y0)
        if not far >= STOP_CM:                                                       # nor when a place is no number
            return
        self.arc = self.arc[-1:]
        k, v = 2 * math.sin(0.5 * turn) / far, far / (t - t0)
        k /= grip(v)
        if v > STOP_V and STOP_R[0] < k < STOP_R[1]:
            n, mean = self.stops[side]
            n = min(n + 1.0, STOP_MOST)
            self.stops[side] = [n, mean + (k - mean) / n]

    def tightest(self):
        """The tightest bend to the left and to the right as it was measured with the wheels at the stop. The path is still planned with limits(): with the measured circle roads without such a turn were driven slower"""
        return [k + n / (n + 1.0) * (SPARED * mean - k) for k, (n, mean) in zip(self.limits(), self.stops)]

    def limits(self):
        T = self.turning(20.0)
        return SPARED * float(T[0]), -SPARED * float(T[-1])

    def turning(self, v):
        """How sharply this car turns today at every place of the wheels (1/cm) at speed v"""
        X = self.lane.X
        T = BEND * np.where(BEND > 0, X[5], X[6]) + X[7] * PULL
        return np.minimum.accumulate(T * grip(v))

    def wide_way(self, bend, left, right):
        """The room for the plan of the first lap. In a bend that is tighter than the car can turn: a little less at the inner line, a little more outside"""
        sides = [np.broadcast_to(np.asarray(q, float), bend.shape).copy() for q in (left, right)]
        for i, most in enumerate(self.limits()):
            sharp = np.clip(((bend if i == 0 else -bend) / most - INNER[2]) / 0.3, 0.0, 1.0)
            sharp = np.max([np.r_[sharp[j:], [sharp[-1]] * j] if j > 0 else np.r_[[sharp[0]] * -j, sharp[:len(sharp) + j]] for j in range(-2, 4)], 0)      # from 6 cm before it until 4 cm after it
            sides[i] -= INNER[0] * sharp
            sides[1 - i] += INNER[1] * sharp
        return sides

    def follow(self, t, near):
        """The road known so far, from a little behind the car to the last dash"""
        lane = self.lane
        if self.road is not None and self.n_see % 2:                                 # the road of the last picture is still right, only the car went on
            road, goal, known, soon = self.road
            self.say(t, near, road, goal, known - (lane.at - road["at"]), self.learns(), soon)
            return
        found = lane.path(8.0, FAR + 8.0)
        if found is not None and lane.mend(*found[0][:2], found[1]):                 # it suddenly goes somewhere else, and that does not fit to what was seen: the old road
            found = lane.path(8.0, FAR + 8.0)
        if found is None:
            self.note = (t, lane.X.copy(), None, None, "NO LINE")
            return
        (x, y, th, k), known = found
        s0 = lane.at - 8.0
        m = np.convolve(k, np.ones(5) / 5, "same")
        i = min(max(int((8.0 + known) * 2), 0), len(m) - 3)
        last = abs(float(np.mean(m[max(0, i - 8):i + 1])))                           # how tight the road is where it is no longer known
        ahead = min(max(known + float(np.interp(last, [0.03, 0.07], [MORE, self.more])), 14.0), FAR)
        n = int((8.0 + ahead) / STEP)
        bend = m[2:2 + 4 * n].reshape(n, 4).mean(1) if len(m) >= 2 + 4 * n else np.interp(np.arange(n) * STEP + 1.0, np.arange(len(m)) * 0.5, m)
        slow, fast = (q * self.narrow() for q in (WARM if lane.track is None and not self.slips and "learn" not in self.other else self.g["learn"]))
        tight = np.clip((np.abs(bend) - 0.03) / 0.035, 0, 1) * np.sign(bend)         # nobody knows yet how the bend goes on: rather stay outside, from there also a tighter one can be driven
        aim = -self.outer * np.convolve(np.r_[[tight[0]] * 3, tight, [tight[-1]] * 3], np.ones(7) / 7, "valid")
        sides, price = self.wide_way(bend, *self.half(n, s0)), dict(dict(middle=self.hug), **self.price)
        past = self.rival.narrow_place(t + lane.car.delay + 0.5 * LAG, s0, sides, lane.at, float(getattr(lane, "off", 0.0))) if self.others is not None else None
        way = Way(bend, *sides, self.limits(), aim=aim, **price) if past is None else Beside(bend, *sides, self.limits(), aim=aim, past=past, **price)      # something stands there: a narrow place of the road
        road = dict(x=x, y=y, th=th, k=k, s0=s0, way=way, ring=None, at=lane.at, known=known)
        X = self.ahead((t, lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        roll = way.roll(s - s0, side, a, max(ahead - (s - lane.at), 8.0), 4.0)
        full = 4.0 * int((np.where(roll[:, 2] > 0, roll[:, 2] / way.kl, -roll[:, 2] / way.kr)[:8] > 0.93).sum())      # cm with the wheels turned as far as they go, of the next 32
        slow *= 1 - CAREFUL * min(max((full - 4.0) / 8.0, 0.0), 1.0)
        g = np.arange(0.0, max(len(roll) * 4.0 - 2.0, 4.0), STEP)
        v = speeds(np.maximum(np.abs(np.interp(g, np.arange(len(roll)) * 4.0, roll[:, 2])), np.abs(np.interp(s - s0 + g, np.arange(n) * STEP + 1, bend))), slow, fast, SLOWS, end=slow)
        most = math.sqrt(slow ** 2 + 2 * SLOWS * max(known - 8.0, 0.0))                # it must be able to slow down before the unknown
        most = min(most, max(SEEN[0] * (known - SEEN[1]), SEEN[2]))
        goal, soon = min(float(v[0]), most), min(float(np.interp(LEAD_S * X[3], g, v)), most)
        road["plan"] = roll, np.interp(np.arange(len(roll)) * 4.0, g, v)
        self.road = road, goal, known, soon
        self.say(t, near, road, goal, known, self.learns(), soon)

    def learns(self):
        """Another board was put down: nothing says that but that it does not find its place. So far without its place: it says LEARN, not FIND. It has learned since the first cm, and it still looks for its place on the old road"""
        return "LEARN" if self.lane.track is None or self.survey.gone > OTHER_CM else "FIND"

    def say(self, t, near, road, goal, known, word, soon):
        """The note for act()"""
        self.known_cm = known
        if t - near > HOLD_S:
            word, goal = ("HOLD", min(goal, self.g["learn"][0])) if self.blind < BLIND_CM and known > -BLIND_CM else ("NO LINE", 10.0)
        soon = min(soon, goal) if t - near > HOLD_S else soon
        if self.rival.look(t, self.things, self.lane, road):                         # another car: behind it, and not too near
            roll, v = road["plan"][0], float(self.lane.X[3])
            most = self.rival.behind(t + self.lane.car.delay + 0.5 * LAG, self.lane.at + v * self.lane.car.delay, (road["s0"] + roll[:, 0], roll[:, 1]) if len(roll) > 1 else None, v)
            if most is not None:
                goal, soon, road = min(goal, most), min(soon, most), dict(road, behind=most < goal and (most < CRAWL or v > most))
        self.note = (t, self.lane.X.copy(), road, goal, word, soon)

    def learn_track(self):
        """The lap is closed: the best way for this gear"""
        if self.auto and self.gear == FIRST:                                         # nothing went wrong in the warm-up: on an easy road the race begins in this gear
            self.set_gear(max(FIRST, EASY_FIRST))
        yield from self.best_way(self.gear, self.g)
        if self.auto and self.gear == max(FIRST, EASY_FIRST) and self.plans[self.gear]["hard"].any():  # a turn that is tighter than the car can: there the higher gear left the road more often from the first lap on
            self.set_gear(FIRST - 1)
            yield from self.best_way(self.gear, self.g)
        self.track = self.plans[self.gear]

    def best_way(self, gear, g):
        """The path with the lowest lap time for the whole track and the speed at every place of it, worked out in small steps"""
        lane, mine, speed = self.lane, self.lane.track, g["race"]
        S = lane.ring
        at, lane.at = lane.at, 0.0
        (x, y, th, k), _ = lane.path(0.0, S)
        lane.at = at
        g, m = np.arange(len(k)) * 0.5, 5 * round(S / 10)                            # m steps of about 2 cm
        at = np.arange(m) * S / m
        head = np.angle(np.interp(at, g, np.cos(th)) + 1j * np.interp(at, g, np.sin(th)))
        if self.care is None or self.care["at"] is not mine or len(self.care["slow"]) != m:
            self.care = dict(at=mine, room=np.zeros((2, m)), slow=np.zeros(m), aside=np.zeros(m), last=None)
        wide = np.array(lane.width(at, HALF), float)
        facts = np.interp(at, g, x), np.interp(at, g, y), head, *np.maximum(wide - self.care["room"], np.minimum(wide, NEAR + 0.5)), self.limits(), speed[1], 0.07 * speed[0] ** 2
        more = dict(dict(strong=0.95 * SPEED[-1] * lane.car.power, up=UP_S, keep=(KEEP_BEND, [max(lane.car.left(q) - lane.car.held(q) / SPEED[-1], 0.2) for q in KEEP_BEND])), **self.price)
        answer = yield from self.calculate(WAY_N, fastest, facts, more, WAY_MORE)
        way = answer[0]
        if way is None:                                                              # the other core could not do it: the short search, here
            way = Line(*facts, **more)
            yield from way.work()
        tight = self.too_tight(way)
        if tight.any():                                                              # once more with more room to the lines around that turn: only there it pays, elsewhere it costs laps
            left, right = (np.maximum(q - TIGHT_ROOM * tight, np.minimum(q, NEAR + 0.5)) for q in facts[3:5])
            answer = yield from self.calculate(WAY_N, fastest, (*facts[:3], left, right, *facts[5:]), dict(more, least=TIGHT_LEAST if (way.out > OUT).any() else 0.0), WAY_MORE)      # a turn that just fits when the road is used up to the line stays as it is: the floor would make a turn of it where it has to back up
            way = answer[0] or way
            tight |= self.too_tight(way)
        hard = way.out > OUT                                                         # here the car has to back up in every gear: that says nothing about the speed
        hard = np.array([hard[np.arange(i - 8, i + 9) % m].any() for i in range(m)])
        v = self.careful(way)
        self.plans[gear] = dict(tight=tight, x=x, y=y, th=th, k=k, s0=0.0, way=way, again=copy.copy(way), ring=S, scale=m * STEP / S, v=v, change=slope(v), side=way.side, at=mine, time=way.time, hard=hard, wide=wide)

    def too_tight(self, way):
        """At every step of the way: is a turn near that this car cannot drive in one go, with the circle that was measured today? There it has to back up"""
        tight, r = comes_out(way.bend, way.d, *self.tightest()) > OUT, min(int(TIGHT_CM / STEP), len(way.bend) // 2 - 1)
        return np.convolve(np.r_[tight[-r:], tight, tight[:r]], np.ones(2 * r + 1), "valid") > 0.5

    def careful(self, way):
        """The speeds of the way, lower where the car was over a line, and coming down to that gently"""
        v = way.v * (1 - self.care["slow"])
        for i in range(2 * len(v) - 1, -1, -1):
            i %= len(v)
            v[i] = min(v[i], math.sqrt(v[(i + 1) % len(v)] ** 2 + 2 * GENTLY * STEP))
        return v

    def touched(self, i, side):
        """The middle of the car was over a line at step i of the lap (side 0: left, 1: right): more room to that line and a bit less speed there from now on, the rest of the lap stays as fast as it is"""
        road, care = self.track, self.care
        m = len(care["slow"])
        d = ((np.arange(m) - i + m // 2) % m - m // 2) * STEP / road["scale"]
        hill = np.clip(1.5 * (1 - np.where(d < 0, -d / CARE_CM[0], d / CARE_CM[1])), 0, 1)
        care["room"][side] = np.minimum(care["room"][side] + CARE_ROOM * hill, CARE_MOST[0])
        care["slow"] = np.minimum(care["slow"] + CARE_SLOW * hill, CARE_MOST[1])
        road["v"] = self.careful(road["way"])
        road["change"] = slope(road["v"])
        self.plans, self.more_job, self.redo = {}, None, True                        # every way has to be worked out again; until then it goes on with this one, slower here
        if self.auto and self.gear > self.top and not self.down:                     # over a line in the gear above the highest one: back
            self.bad[self.gear], self.down = self.bad.get(self.gear, 0) + 1, True

    def shift(self, t):
        """The automatic gear. The way for the next gear is worked out while it drives, a bit with every picture"""
        lane, road = self.lane, self.track
        self.plans = {g: q for g, q in self.plans.items() if q["at"] is lane.track}
        if self.leg is None or self.leg["road"] is not road:
            self.leg = dict(road=road, way=lane.way, least=9.0, t=None, began=t, alone=True, told=False)
        leg = self.leg
        leg["alone"] = leg["alone"] and self.note[2] is road                                # slower because another car may be near: that lap says nothing about the gear
        s, side, a = self.on(road, *lane.X[:3])
        i, mid = int(s * road["scale"] / STEP) % len(road["v"]), side + MIDDLE * math.sin(a)
        if self.note[4] != "RACE" or self.back is not None:
            leg["t"] = t if leg["t"] is None else leg["t"]
        else:
            leg["t"] = None
            self.learn_side(road, i, side)
            if not road["hard"][i]:
                room = float(road["wide"][0][i]) - mid, float(road["wide"][1][i]) + mid
                if min(room) < TOO_NEAR and t - self.t_touch > TOUCH_S:              # over a line, or nearly
                    self.touched(i, int(room[1] < room[0]))
                    self.t_touch, self.clean, self.leg = t, 0, None
                elif t - self.t_touch > TOUCH_S and not road["tight"][i]:       # there it is near to the lines in every gear
                    leg["least"] = min(leg["least"], *room)
        trouble = False
        if leg["t"] is not None and t - leg["t"] > TROUBLE_S and not road["hard"][i]:       # it did not know its place for a while
            self.lost_in[self.gear], self.leg = self.lost_in.get(self.gear, 0) + 1, None
            trouble = trouble or self.lost_in[self.gear] >= TWICE
        if trouble:
            self.leg = None
            if t - self.t_down > DOWN_GAP_S:
                self.bad[self.gear], self.down = self.bad.get(self.gear, 0) + 1, self.gear > 1
            self.t_down, self.clean = t, 0
        clean = self.leg is not None and lane.way - leg["way"] > lane.ring           # a whole lap without trouble
        if clean and leg["alone"] and not leg["told"]:                                # every lap in a faster gear is a try: it has to beat the best lap of the gear below, else one gear back
            took, leg["told"] = t - leg["began"] - (lane.way - leg["way"] - lane.ring) / max(float(lane.X[3]), 10.0), True
            self.took[self.gear] = min(took, self.took.get(self.gear, 99.0))
            if self.auto and self.gear > self.top and took >= self.took.get(self.gear - 1, 99.0) and not self.down:
                self.bad[self.gear], self.down, self.leg, self.clean, self.t_down, clean = self.bad.get(self.gear, 0) + 1, True, None, 0, t, False
        if clean and self.gear > self.top and self.auto and leg["least"] <= CLEAN and not self.down:      # too near to a line in the gear above the highest one: back
            self.bad[self.gear], self.down, self.leg, self.clean, self.t_down, clean = self.bad.get(self.gear, 0) + 1, True, None, 0, t, False
        up = self.gear if self.redo and not self.down else self.gear + (-1 if self.down else 1)
        bad = self.bad.get(up, 0)
        if not self.down and up != self.gear and (up > (min(self.top, HARD_TOP) if road["hard"].any() else max(self.top, EASY_TOP) if self.auto else self.top) or bad >= NEVER or bad and self.clean + clean < AGAIN_LAPS):
            if clean:
                self.clean, self.leg = self.clean + 1, None
            return
        if up not in self.plans:
            if self.more_job is None or self.more_job[0] != up:
                self.more_job = up, self.best_way(up, dict(GEARS[up - 1], **self.other))
            if next(self.more_job[1], self) is self:
                self.more_job = None
        elif self.down or self.easy(road, i, clean) and (self.redo or clean and leg["least"] > (EASY_ROOM if up > self.top else CLEAN)):
            self.gear, self.g, self.track, self.leg, self.down, self.redo = up, dict(GEARS[up - 1], **self.other), self.plans[up], None, False, False
        elif clean:                                                                  # near to a line, but not over it: this gear is the right one for now
            if leg["least"] <= (EASY_ROOM if up > self.top else CLEAN):
                self.clean, self.leg = self.clean + 1, None

    def learn_side(self, road, i, side):
        """How far beside its way was the car here (cm, left +)? What comes back at the same place in every lap (a bend a bit stronger or weaker than the table says, a pull to one side) is steered against beforehand in the next lap"""
        care, off, m = self.care, side - float(road["side"][i]), len(road["v"])
        last, care["last"] = care["last"], (i, off)
        n = (i - last[0]) % m if last else 0
        if 0 < n <= 6 and self.lane.quality > 0.8 and abs(off) < 4.0:
            j = (last[0] + 1 + np.arange(n)) % m
            care["aside"][j] = np.clip(care["aside"][j] + LEARNS * np.linspace(last[1], off, n + 1)[1:], -LEARNS_MOST, LEARNS_MOST)

    def aside(self, road, i):
        """What it learned about this place, a bit ahead because the car needs some cm to answer"""
        if self.care is None or road["at"] is not self.care["at"] or road.get("around"):      # around another car it drives another way: there this is wrong
            return 0.0
        return float(self.care["aside"][(int(round(i)) + np.arange(*LEARNS_AT)) % len(self.care["aside"])].mean())

    def easy(self, road, i, clean):
        """Can it change over to the new way here? On an easy stretch, and where the two ways are not far from each other"""
        j = np.arange(i, i + 8) % len(road["v"])
        new = self.plans[self.gear if self.redo else self.gear + 1]
        return np.abs(road["way"].bend[j]).max() < 0.03 and np.abs(new["side"][j] - road["side"][j]).max() < (3.0 if clean else 1.2)

    def learn_delay(self):
        """How long does it take today from a steering command until the pictures show the car turning? It is a bit different in every drive (radio, camera), and 0.03 s more
        mean 1.5 cm too late into every corner. Every delay is tried on what was sent and how far the walls really turned since the start; the one that fits best is used,
        and with it today's strength of the steering and the pull to one side"""
        P = [(a[0], b[0], b[1], 0.5 * (a[2] + b[2])) for a, b in zip(self.turns, list(self.turns)[1:]) if b[1] is not None and 0.01 < b[0] - a[0] < 0.15 and b[2] > 6.0]
        C = [q for q in list(self.lane.car.cmd) if q[0] > -1e8]
        if len(P) < 150 or len(C) < 150:
            return
        P, h = np.array(P), 0.005
        g = np.arange(P[0, 0] - 0.5, P[-1, 1] + h, h)
        wheel = (np.array([q[1] for q in C], float) - 64) / 1.28
        at = np.clip(np.searchsorted([q[0] for q in C], g, "right") - 1, 0, len(C) - 1)
        lag = np.exp(-np.arange(0, 0.3, h) / LAG)
        bend, pull = (np.convolve(np.interp(wheel, WHEEL, q)[at], lag / lag.sum())[:len(g)] for q in (BEND, PULL))
        T = np.array([q[0] for q in self.turns])
        speed = np.interp(g, T, [q[2] for q in self.turns])
        speed = speed * grip(speed)
        i, j = ((P[:, k] - g[0]) / h for k in (0, 1))
        late, err, found = np.arange(0.06, 0.2201, 0.01), [], []
        R = np.diag(0.015 / np.array([0.06, 0.06, 0.012]))                           # what is known before: strength about 1, pull about 0
        for d in late:
            k, p = (np.r_[np.full(int(round(d / h)), q[0]), q][:len(g)] for q in (bend, pull))
            A = []
            for q in (np.maximum(k, 0) * speed, np.minimum(k, 0) * speed, p * speed):
                c = np.r_[0.0, np.cumsum(q) * h]
                A.append(np.interp(j, np.arange(len(c)), c) - np.interp(i, np.arange(len(c)), c))
            A, w = np.stack(A, 1), np.ones(len(P))
            for _ in range(3):                                                       # a wrong reading of the walls counts little
                z = np.linalg.lstsq(np.r_[A * w[:, None], R], np.r_[P[:, 2] * w, R @ (1.0, 1.0, 0.0)], rcond=None)[0]
                e = P[:, 2] - A @ z
                w = 1.0 / np.maximum(np.abs(e) / 0.02, 1.0) ** 0.5
            err.append(float((np.minimum(np.abs(e), 0.06) ** 2).sum()))
            found.append(np.clip(z, *STEERS))
            yield
        m = int(np.argmin(err))
        self.lane.car.X[5:8] = found[m]
        if 0 < m < len(late) - 1:
            a, b, c = err[m - 1:m + 2]
            d = float(late[m] + 0.01 * 0.5 * (a - c) / max(a - 2 * b + c, 1e-12))
            self.lane.car.delay = min(max(d, 0.09), 0.19)

    def race(self, t, near):
        road = self.track
        X = self.ahead((t, self.lane.X.copy()), t)
        s, side, a = self.on(road, X[0], X[1], X[2])
        if self.others is not None:
            self.rival.circle = self.tightest()
        if self.rival.look(t, self.things, self.lane, road):                         # another car: a way around it, or behind it
            road = self.rival.around(t + self.lane.car.delay + 0.5 * LAG, road, float(s), float(X[3]), float(side), float(a))
            if self.rival.roll and self.back is None and abs(X[3]) < CRAWL and t - self.t_back > AGAIN_S:                                # it stands too near to another car to get around it: a little back, as it came
                bends, far = self.way_back(self.track, s, *X[:3])
                if far >= ROLL_LEAST:
                    self.back = dict(t=t, turn=1, at=None, stuck=False, until=self.rival.roll, long=ROLL_LONG[min(self.rival.rolls, 2)], room=bends, far=far)
                self.rival.rolls, self.rival.n_none, self.rival.fails = self.rival.rolls + 1, 0, 0
        i = int((s * road["scale"] + GAS_LATER * X[3]) / STEP) % len(road["v"])      # the throttle works a little later than the steering
        goal = plan = float(road["v"][i])
        soon = float(road["v"][int(i + LEAD_S * X[3] / STEP) % len(road["v"])])
        if road is self.track and self.rival.slows(t, self.lane):                      # another car is somewhere on this road: only so fast that it can still stop when the eyes see it
            road = self.rival.on_sight(road)
            goal, soon = (min(q, SIGHT_V, float(road["v"][int(j) % len(road["v"])])) for q, j in ((goal, i), (soon, i + LEAD_S * X[3] / STEP)))
        if t - self.rival.t_person < MET_S:                                          # people are on this road: only so fast that it can still stop when the eyes see somebody
            goal, soon = min(goal, PERSON_V), min(soon, PERSON_V)
        off = abs(side - road["side"][int(s * road["scale"] / STEP) % len(road["v"])])
        if off > 2.0:                                                                # beside the planned way: slower until it is back, if a line is near
            goal = max(min(goal, self.g["learn"][0]), goal * (1 - 0.15 * self.near_line(road, s, side, X[3] * math.sin(a)) * (off - 2.0)))
        goal = max(min(goal, self.g["learn"][0]), goal * float(np.interp(self.place.sure, DOUBT, (DOUBT_SLOW, 1.0))))
        word = "RACE"
        if self.lane.since < CHECK_CM or self.lane.since < 100 and self.lane.quality < 0.5:
            word, goal = "FIND", min(goal, self.g["learn"][1])
        if t - near > HOLD_S:
            word, goal = ("HOLD", max(0.8 * goal, 15.0)) if self.blind < 2 * BLIND_CM else ("NO LINE", 10.0)
        if self.only_learn and word == "RACE" and self.t_stop is None:               # the warm-up lap is all that was wanted: slowly on to the next straight, there it stops and remembers where it stands
            word, goal = "READY", min(goal, self.g["learn"][0])
            self.t_stop = t if self.calm_place(road, i) else None
        if self.t_stop is not None:
            self.still = self.still + 1 if abs(X[3]) < 1.5 else 0
            self.stands = self.stands or self.still > STILL_N or t - self.t_stop > READY_S       # once it stands it stands: the measured speed trembles a little
            word, goal = "MAP READY" if self.stands else "STOPPING", 0.0
        self.note = (t, self.lane.X.copy(), road, goal, word, min(soon, goal), goal / plan if word == "RACE" else None)

    def near_line(self, road, s, side, drift):
        """How much does it matter that the car is beside its planned way? 1 = a line is near, or another car is; 0 = plenty of room to both lines, also a moment later (drift: cm/s to the left)"""
        if road is not self.track or road.get("wide") is None:
            return 1.0
        left, right = (float(q[int(s * road["scale"] / STEP) % len(q)]) for q in road["wide"])
        soon = side + drift * FREE_S
        return float(np.interp(min(left - max(side, soon), right + min(side, soon)), FREE_CM, (1.0, 0.0)))

    def way_back(self, road, s, x, y, th):
        """How it bends while it rolls back (1/cm, every STEP cm): as it came, or first and then so much more to one side that it stays between the lines and ends straight on its way. And how far it can roll like that (cm)"""
        (left, right), n, (kl, kr), scale, many = road["wide"], len(road["v"]), self.limits(), road["scale"], int(ROLL[1] / STEP) + 1
        first, then = (q.ravel() for q in np.meshgrid(ROLL_BENDS, ROLL_BENDS))
        X, Y, T, K, far, fits, edge = x + 0 * first, y + 0 * first, th + 0 * first, [], 0 * first, first == first, None
        near = (int(2 * s) + 10 - np.arange(60)) % len(road["x"])                    # the road behind it, every half cm
        for c in range(many):
            k = np.clip(road["way"].bend[(int(s * scale / STEP) - c) % n] + np.where(c < many / 2, first, then), -kr, kl)
            X, Y, T = X - STEP * np.cos(T - k * STEP / 2), Y - STEP * np.sin(T - k * STEP / 2), T - k * STEP
            i = near[((X[:, None] - road["x"][near]) ** 2 + (Y[:, None] - road["y"][near]) ** 2).argmin(1)]
            side, turned, j = np.cos(road["th"][i]) * (Y - road["y"][i]) - np.sin(road["th"][i]) * (X - road["x"][i]), wrap(T - road["th"][i]), (0.5 * i * scale / STEP).astype(int) % n
            mid = side + MIDDLE * np.sin(turned)
            out = np.maximum(mid - left[j], -mid - right[j])                         # so far beyond a line, minus = inside
            edge = np.maximum(out + 0.1, -ROLL_ROOM) if edge is None else edge       # if it stands nearer to the line already: not even nearer
            fits = fits & (out < edge)
            far = far + STEP * fits
            K.append(k)
        bad = many * STEP - far + np.abs(side - road["side"][j]) + 6.0 * np.abs(turned) + 5.0 * (np.abs(first) + np.abs(then))
        best = int(bad.argmin())
        return np.array(K)[:, best], 99.0 if fits[best] else float(far[best])

    @staticmethod
    def calm_place(road, i):
        """Is the way straight enough from step i on to stop here? On a straight it sees the dashes while it stands, and it can start with full throttle. On a road without straights: the calmest tenth of it"""
        bend, n = np.abs(road["way"].bend), int(STAND_CM / STEP)
        most = np.lib.stride_tricks.sliding_window_view(np.r_[bend, bend[:n - 1]], n).max(1)
        return bool(most[i % len(bend)] <= max(STRAIGHT, np.quantile(most, 0.1)))

    # ---- where the car will be
    def ahead(self, note, t):
        """x, y, direction, speed when a command that is sent at time t begins to work; the commands sent before are still on their way"""
        t0, X = note[0], note[1]
        x, y, th, v, k = X[:5]
        for dt, bend, gas, pull in self.lane.car.plan(t0, t + self.lane.car.delay + 0.5 * LAG):
            v = self.lane.car.push(v, bend, gas, dt)[0]
            k += ((bend * (X[5] if bend > 0 else X[6]) + pull * X[7]) * grip(v) - k) * min(dt / LAG, 1.0)
            d = v * dt
            x, y, th = x + d * math.cos(th + 0.5 * k * d), y + d * math.sin(th + 0.5 * k * d), th + k * d
        return x, y, th, v

    def on(self, road, x, y, th, near=None):
        """cm along the road, cm left of its middle, direction against it. near = about there (cm along), else where the car is"""
        X, Y, T = road["x"], road["y"], road["th"]
        d = (X - x) ** 2 + (Y - y) ** 2 + 40.0 * (1 - np.cos(T - th))
        if road["ring"]:
            g = np.abs((np.arange(len(X)) * 0.5 - self.lane.at + road["ring"] / 2) % road["ring"] - road["ring"] / 2)
            d = d + 9e9 * (g > 45)
        else:                                                                        # past the last dash the road goes on in a circle and may come back to the car: there it is not
            d = d + 9e9 * (np.abs(road["s0"] + 0.5 * np.arange(len(X)) - (self.lane.at if near is None else near)) > NEAR_CM)
        i = int(d.argmin())
        c, s = math.cos(T[i]), math.sin(T[i])
        return road["s0"] + 0.5 * i + c * (x - X[i]) + s * (y - Y[i]), -s * (x - X[i]) + c * (y - Y[i]), wrap(th - T[i])

    # ---- commands
    def act(self, t):
        """The command for now: steering byte, throttle byte, word for the screen"""
        note = self.note
        if not self.running or note is None:
            return 0x80, 0x80, "STOP"
        if self.circles:
            return self.circle(t)
        steer, gas, word = 0x80, 0x80, note[4]
        if word in ("STOPPING", "MAP READY"):
            self.word = word
            self.lane.command(t, self.steer, 0x80)
            return self.steer, 0x80, word
        if word == "NO LINE":
            self.t_none = t if self.t_none is None else self.t_none
        else:
            self.t_none = None
        road = note[2]
        if word == "NO LINE" and self.blind > BLIND_CM:                              # too far without a dash: what is remembered does not help any more
            road = None
        back = self.back
        if back is not None:
            x, y, _, v = self.ahead(note, t)
            if back["at"] is None and v < 2.5:                                       # it stands: now the wheels go to the other side
                back["at"] = x, y
            left = (back["turn"] > 0) == (back["at"] is None)
            held = back["stuck"] or self.t_move is not None and t - self.t_move > HANGS_S      # backwards too the wheels at the stop can hold it
            steer, gas, word = self.steer, _, _ = (HANGS if held else (0x00, 0xFF))[not left], BACK_GAS if v > -BACK_V else BACK_HOLD, "BACK"
            if "room" in back:                                                       # the bend of the way where it will be then
                bend = back["room"][min(int(0.5 * ROLL_FAST * (t - back["t"] + LAG) ** 2 / STEP), len(back["room"]) - 1)]
                steer = self.steer = int(min(max(round(64 + 1.28 * float(np.interp(-bend, -self.turning(v), WHEEL))), 0), 255))
        elif road is not None:
            X = note[1]
            x, y, th, v = self.ahead(note, t)
            s, side, a = self.on(road, x, y, th)
            scale = road.get("scale", 1.0)
            at = (s - road["s0"]) * scale, side, a
            k = road["way"].steer(at[0] / STEP, x, y, th, self.k_now, self.aside(road, at[0] / STEP)) if isinstance(road["way"], Line) else road["way"].steer(*at, self.k_now)
            self.k_way = k
            k = self.rails(road, t, x, y, th, v, self.keeps(k)) if road["ring"] is None else k if road.get("around") else self.guard(road, x, y, th, k)
            self.k_now = k
            T = self.turning(v)
            steer = int(min(max(round(64 + 1.28 * float(np.interp(-k, -T, WHEEL))), 0), 255))
            kl, kr = self.limits()
            if k > FULL * kl or k < -FULL * kr:                                      # as tight as was planned at most: then really all that the car can
                steer = 0x00 if k > 0 else 0xFF
            more = k - float(np.interp((self.steer - 64) / 1.28, WHEEL, T))
            if abs(more) < (2 * CALM if more * self.last_turn[1] < 0 and t - self.last_turn[0] < SOON_S else CALM) and 0 < steer < 255:
                steer = self.steer
            if self.t_move is not None and t - self.t_move > HANGS_S:                # it hangs: wheels at the stop hold it. Last of all, else the rule above would leave them there
                steer = min(max(steer, HANGS[0]), HANGS[1])
            if steer != self.steer:
                self.steer, self.last_turn = steer, (t, more)
            self.goal, soon = note[3], note[5]
            if len(note) > 6 and note[6] is not None:                                # the plan for the place where this command works, not for the one of the last picture
                i = int((s * scale + GAS_LATER * v) / STEP) % len(road["v"])
                self.goal, soon = (max(note[6] * q, min(q, self.g["learn"][0])) for q in (float(road["v"][i]), float(road["v"][int(i + LEAD_S * v / STEP) % len(road["v"])])))
            elif self.cm < self.slow_to:                                             # it was pulled back: the same bend once more
                self.goal = min(self.goal, SLOW * self.g["learn"][0]); soon = min(soon, self.goal)
            if self.cm < self.calm_to:
                self.goal = min(self.goal, SLIDE_GOAL); soon = min(soon, self.goal)
            if self.keep is not None and road["ring"] is None:                       # a tight turn, and nobody knows how it goes on: slowly
                self.goal = min(self.goal, self.g["learn"][0]); soon = min(soon, self.goal)
            if self.railed is not None and road["ring"] is None:                         # what it believes of the road is wrong here: slowly
                self.goal = min(self.goal, self.g["learn"][0]); soon = min(soon, self.goal)
            ease = float(np.interp(t - note[0], EASE_S, (1.0, EASE_MOST)))
            self.goal, soon = self.goal * ease, soon * ease
            if self.t_none is None or t - self.t_none < STOP_S:                      # there was a road
                gas = self.throttle.byte(self.goal, v, self.lane.car, float(np.interp((steer - 64) / 1.28, WHEEL, BEND)), t, X[3], soon)
                if road["ring"] is None and X[3] > NO_PUSH[0] and self.few >= NO_PUSH[2]:   # first lap, and it hardly sees the road
                    gas = min(gas, max(int(round(self.lane.car.gas(self.goal + NO_PUSH[1], 0.0))), 0x80))
            if road.get("behind") and (self.goal < CRAWL or v - self.goal > CUT_BEHIND):      # behind another car: without throttle it brakes
                gas = 0x80
        elif word == "WRONG WAY":                                                    # it stands until somebody turns it
            self.steer, self.t_move = 0x80, None
        elif self.t_first is not None and t - self.t_first > 0.6 and (self.t_none is None or t - self.t_none < (STOP_S if self.n_see else CREEP_S if self.sides is not None else NEVER_S)):      # no dashes: slowly on between the solid lines, then they show
            wheel = float(np.interp(-self.free_way(), -self.turning(note[1][3]), WHEEL))
            steer = self.steer = int(min(max(round(64 + 1.28 * wheel), 0), 255))
            gas = self.throttle.byte(10.0, note[1][3], self.lane.car, 0.0, t, note[1][3])
        self.word = word
        if t - note[0] > (OLD_BACK if word == "BACK" else OLD_S):
            gas = 0x80
        self.blocked = back is None and self.stands_before(t, word)
        if self.blocked:                                                             # it waits: the time that it may look for a road begins anew when the way is free
            gas, self.t_none, self.t_move = 0x80, None, None
        self.lane.command(t, steer, gas)                                             # place.py reads the same list
        return steer, gas, word

    def guard(self, road, x, y, th, k):
        """The planned way is followed as if there were no lines. When the car is beside its way (the race begins in the middle of a sharp turn, a slip), that can lead over a line although it could steer
        more (27 Dec, Race Car 15: 1.4 cm over the line that way). Then it steers as much more as it takes to stay inside"""
        scale = road.get("scale", 1.0)
        if not isinstance(road["way"], Line):
            return k
        s, side, _ = self.on(road, x, y, th)
        if abs(side - road["side"][int(s * scale / STEP) % len(road["side"])]) < GUARD_OFF or self.far_inside(road, s * scale / STEP, x, y, th):
            return k
        bad, first = self.crossing(road, x, y, th, s, None)
        if bad > 0.0:
            most, best = -first * self.tightest()[first > 0], (bad, k)               # away from the line that is in the way: to the right (minus) when it is the left one
            for share in GUARD_TRY:
                q = k + share * (most - k)
                if (q - k) * first < 0.0:
                    much = self.crossing(road, x, y, th, s, q)[0]
                    if much < best[0] - 0.05:
                        best = much, q
                    if much <= 0.0:
                        break
            k = best[1]
        return k

    @staticmethod
    def far_inside(road, i, x, y, th):
        """The quick look of guard(): so far beside its way and turned like this, is there room enough to both lines beside the way that lies ahead?"""
        way = road["way"]
        i, off, a = way.off(i, x, y, th)
        j = (int(i) + np.arange(int(GUARD_CM / STEP) + 1)) % len(way.mid)
        left, right = road.get("wide", (way.left, way.right))
        return bool(off + GUARD_LOOK[0] * max(a, 0.0) < (left[j] - way.mid[j]).min() - GUARD_LOOK[1] and -off - GUARD_LOOK[0] * min(a, 0.0) < (right[j] + way.mid[j]).min() - GUARD_LOOK[1])

    def crossing(self, road, x, y, th, s, hold):
        """The next GUARD_CM forward, the first of them with the bend hold (None = as the way wants it): how much too near to a line does the middle of the car come, summed up (0 = it stays inside), and which line is it (+1 = left)"""
        way, scale, bad, first, much = road.get("again", road["way"]), road.get("scale", 1.0), 0.0, 1, 0.0        # again: a copy for thoughts, the real one remembers its last step
        wide = road.get("wide", (way.left, way.right))
        for d in range(int(GUARD_CM)):
            s, side, a = self.on(road, x, y, th, s)
            i = s * scale / STEP; j, mid = int(i) % len(wide[0]), side + MIDDLE * math.sin(a)
            left, right = mid - float(wide[0][j]) + GUARD_ROOM, -mid - float(wide[1][j]) + GUARD_ROOM
            bad += max(left, right, 0.0)
            if max(left, right) > much:
                much, first = max(left, right), 1 if left > right else -1
            k = hold if hold is not None and d < GUARD_HOLD else way.steer(i, x, y, th)
            x, y, th = x + math.cos(th + 0.5 * k), y + math.sin(th + 0.5 * k), th + k
        return bad, first

    def rails(self, road, t, x, y, th, v, k):
        """First lap: the road ahead may be a wrong guess, but a solid line that the camera is following right now is really there. If the car, after a few more cm as the road wants it, could not turn away from that
        line any more, it turns away now, as much as it takes (27 Dec, Race Car 15, pink board: dashes lost in a sharp turn, the guess went on across the outer line, and the car with it)"""
        most = self.tightest()
        for i, sign in ((0, 1.0), (1, -1.0)):
            q = self.lane.rim[i]
            if q is None or t - q[1] > RAIL_S or len(q[0]) < 6 or sign * k <= -RAIL_SHARE * abs(most[i ^ 1]):       # no line, or it turns away from it already
                if self.railed == i:
                    self.railed = None
                continue
            T, away = np.asarray(q[0], float), -sign * abs(most[i ^ 1])
            over = self.over(T, sign, x, y, th, v, k, RAIL_CM[self.railed == i], RAIL_SHARE * away)
            if over is None or over < -RAIL_ROOM or not self.own_line(road, T, sign):
                self.rail_n[i] = -9.0, 0
                if self.railed == i:
                    self.railed = None
                continue
            seen, n = self.rail_n[i]
            if q[1] != seen:                                                         # a new picture says the same
                self.rail_n[i] = seen, n = q[1], n + 1 if q[1] - seen < RAIL_GAP else 1
            if n < RAIL_SEEN:
                continue
            self.railed = i
            for share in RAIL_TRY:                                                   # the smallest bend that is enough
                want = k + share * (away - k)
                over = self.over(T, sign, x, y, th, v, want, 99.0, want)
                if over is None or over < -RAIL_ROOM:
                    break
            return want
        return k

    def over(self, T, sign, x, y, th, v, first, cm, then):
        """So many cm with the bend first, from there on with the bend then: how far does the middle of the car come over the line T (cm, minus = it stays inside)? None = that way does not come near the piece of line that is seen"""
        d = np.arange(1, 53) * 0.5; k = np.where(d <= cm, first, then); k0 = self.k_now if self.k_now is not None else first
        a = np.exp(-0.5 / max(v * RAIL_LAG, 1.0)); w = np.empty(len(d)); q = k0
        for i in range(len(d)):                                                      # the wheels need a moment
            q = k[i] + (q - k[i]) * a; w[i] = q
        h = th + np.cumsum(w) * 0.5
        side, ends = self.past_line(T, sign, x + np.cumsum(np.cos(h)) * 0.5 + MIDDLE * np.cos(h), y + np.cumsum(np.sin(h)) * 0.5 + MIDDLE * np.sin(h))
        ends |= np.abs(h - th) > 2.2
        if ends.all() or not ends[0] and side[0] > RAIL_OVER:                        # over it already: other rules bring it back
            return None
        return float(side[~ends].max())

    def own_line(self, road, T, sign):
        """Is it the line of this lane? The road that is known from the dashes stays well inside it. A line that crosses the dashes further on went over to the line of another lane (51 real first laps: that was wrong 5 of 6 times when the guard wanted to steer away from such a line)"""
        e = max(2 * int(road["at"] - road["s0"] + road["known"]) + 1, 0)
        side, ends = self.past_line(T, sign, road["x"][:e:2], road["y"][:e:2])
        if ends.all() or side[~ends].max() >= -RAIL_IN:
            return False
        a, b = np.flatnonzero(~ends)[[0, -1]]; P = np.stack([road["x"][:e:2][[a, b]], road["y"][:e:2][[a, b]]], 1)
        i, j = np.hypot(T[:, None, 0] - P[None, :, 0], T[:, None, 1] - P[None, :, 1]).argmin(0)
        return j > i                                                                 # it runs the way the road runs. Backwards = the line of the other side, followed the wrong way round

    @staticmethod
    def past_line(T, sign, px, py):
        """For each of these places: cm beyond the line T (minus = inside); is it past one of its ends?"""
        g = np.diff(T, axis=0); L = np.maximum(np.hypot(g[:, 0], g[:, 1]), 1e-6); u = g / L[:, None]
        X, Y = px[:, None] - T[None, :-1, 0], py[:, None] - T[None, :-1, 1]
        s = np.clip(X * u[:, 0] + Y * u[:, 1], 0.0, L); X, Y = X - s * u[:, 0], Y - s * u[:, 1]; r = np.hypot(X, Y); j = r.argmin(1); i = np.arange(len(px))
        return sign * np.sign(u[j, 0] * Y[i, j] - u[j, 1] * X[i, j]) * r[i, j], (j == 0) & (s[i, j] <= 0.0) | (j == len(L) - 1) & (s[i, j] >= L[j])

    def keeps(self, k):
        """In the middle of a tight turn the camera sees hardly a dash for a moment. A road drawn from those few goes straight on, and the wheels went back or to the other side in the middle of the turn
        (27 Dec, Race Car 13 and 14: both off the road that way in the first lap). But the dashes left the picture on the inner side: the road is further in. So all the way to that side until they show
        again. In an S-bend it has seen the other bend before"""
        if self.known_cm > STAY_KNOWN or len(self.marks) >= STAY_SEES:
            self.keep = None
            return k
        if self.keep is None:
            q, turn, way = list(self.turns)[-12:], 0.0, 0.0
            for a, b in zip(q, q[1:]):
                if q[-1][0] - b[0] < 0.3 and b[1] is not None:
                    turn, way = turn + b[1], way + max(b[2], 0.0) * (b[0] - a[0])
            if abs(turn) < STAY_TURN or abs(turn) < STAY_BEND * way:
                return k
            self.keep = 1 if turn > 0 else -1, self.cm
        side, cm = self.keep
        return side * max(k * side, self.tightest()[side < 0]) if self.cm - cm < STAY_CM else k

    def free_way(self):
        """No dashes known: the bend that stays away from the solid lines for the longest, as tightly as the car can. A line right ahead says nothing about the side: then it goes on as it has begun"""
        if self.sides is None:
            return 0.0
        x, y = self.sides[0] + AHEAD, self.sides[1]
        ok = np.hypot(x, y) < 40
        x, y, d, best = x[ok], y[ok], np.arange(4.0, 30.0, 2.0), (0.0, 0.0)
        if len(x) < 5:
            return 0.0
        left, right = self.tightest()
        for k in np.linspace(-right, left, 30) + 1e-4:                               # never exactly 0
            px, py = np.sin(k * d) / k, (1 - np.cos(k * d)) / k
            gap = np.hypot(px[:, None] - x[None], py[:, None] - y[None]).min(1)
            good = float((np.minimum(gap, 5.0) * np.cumprod(gap > 2.2)).sum()) - 20.0 * abs(k) - 80.0 * abs(k - self.k_free)
            if good > best[0]:
                best = good, float(k)
        self.k_free = best[1]
        return best[1]

    def circle(self, t):
        self.t_go = t if self.t_go is None else self.t_go
        k, s = divmod(t - self.t_go, WAIT_S + PUSH_S + ROLL_S)
        if k >= len(CIRCLES):
            return 0x80, 0x80, "TEST DONE"
        name, steer = CIRCLES[int(k)]
        return steer, 0x80 if s < WAIT_S else 0xA4 if s < WAIT_S + PUSH_S else 0x96, "TEST " + name

    # ---- for the window and the log
    @property
    def laps(self):
        """Laps since the start, also the part that it drives while it looks for its place. In the warm-up lap: how much of a full turn it has made"""
        if self.lane.track is None:
            return abs(self.bent) / (2 * math.pi)
        S = self.lane.track[2]
        return max(self.passed + (0.0 if self.place is not None else (self.cm - (self.left[1] if self.left else 0.0)) / S), 0.0)

    def seen_road(self):
        """The road seen so far as smooth lines, a row for every cm: the middle, the left and the right edge (x, y of each). Only the piece around the car still changes, the rest is kept.
        And the same of older pieces, before the car lost the dashes"""
        lane, q = self.lane, self.drawn
        if q is None or q["survey"] is not self.survey:                              # another lap, or another tilt of the camera: everything lies somewhere else
            q = self.drawn = dict(survey=self.survey, at=0.0, old=[], r=0, T=None)
        if len(lane.p) >= 3 and lane.ring is None and (q["T"] is None or self.n_see % 2):
            if q["T"] is None or lane.at < q["at"] - DRAWN_CM:                       # the dashes begin anew
                q["old"], q["r"], q["T"] = q["old"] + [q["T"]] * (q["T"] is not None), int(lane.s[0]), np.zeros((0, 6))
            i = min(max(int(lane.at) - DRAWN_CM - q["r"], 0), len(q["T"]))
            a = q["r"] + i
            found = lane.path(0.0, max(int(lane.s[-1]) - a, 1), 1.0, at=a)
            if found is not None:
                x, y, th, _ = found[0]
                mid, out = x + 1j * y, [x, y]
                for d, side in zip(lane.width(a + np.arange(len(x)), HALF), (1j, -1j)):
                    e = mid + side * np.exp(1j * th) * d
                    e[np.abs(e[:, None] - mid).min(1) < d - 0.5] = np.nan            # inside a sharp corner the edge would run in a loop
                    out += [e.real, e.imag]
                q["T"], q["at"] = np.vstack([q["T"][:i], np.stack(out, 1)]), lane.at
        return [T for T in (*q["old"], q["T"]) if T is not None and len(T) > 1]

    def seen_map(self):
        """For the window: the middle of the road, its edges, the planned path (x, y, speed), the car. In the warm-up lap: what it has seen of the road so far, old = pieces of the middle from before it lost the dashes"""
        lane = self.lane
        car = tuple(float(q) for q in lane.X[:3])
        if lane.ring is None:
            roads, line = self.seen_road(), None
            if self.road is not None and "plan" in self.road[0] and self.note is not None and self.note[4] in ("LEARN", "FIND", "HOLD"):
                road, (roll, v) = self.road[0], self.road[0]["plan"]
                i = np.clip((roll[:, 0] * 2).round().astype(int), 0, len(road["x"]) - 1)
                line = np.stack([road["x"][i] - np.sin(road["th"][i]) * roll[:, 1], road["y"][i] + np.cos(road["th"][i]) * roll[:, 1], v], 1)
            return dict(mid=roads[-1][:, :2] if roads else np.zeros((0, 2)), line=line, car=car, closed=False, edges=[T[np.isfinite(T[:, k]), k:k + 2] for T in roads for k in (2, 4)], old=[T[:, :2] for T in roads[:-1]])
        edges = lane.lines_map()
        if lane.ring is not None and self.track is not None:
            r, way = self.track, self.track["way"]
            return dict(mid=np.stack([r["x"], r["y"]], 1), line=np.stack([way.X, way.Y, way.v], 1), car=car, closed=True, edges=edges)
        return dict(mid=lane.p[:len(lane.p) // 3].copy(), line=None, car=car, closed=True, edges=edges)

    @property
    def info(self):
        lane, X = self.lane, self.lane.X
        n = len(lane.p) // 3 if lane.ring is not None else len(lane.p)
        return dict(v=float(X[3]), along=float(lane.at), beside=float(getattr(lane, "off", 0.0)), angle=float(X[4]), quality=float(lane.quality), goal=float(self.goal), lost=int(lane.lost),
                    laps=float(self.laps), gear=self.gear, known=lane.track is not None, map_dashes=n, state=self.word, gain_left=float(X[5]), gain_right=float(X[6]), power=float(self.lane.car.power),
                    **dict(dict(car="CAR AHEAD") if self.blocked else {}, **self.rival.notes()), roads=self.roads, parked=self.stays, stood="%d/%d" % self.stood, sure=float(self.place.sure) if self.place is not None else float(lane.quality), plan_s=float(self.track["time"]) if self.track is not None else 0.0, tilt=float(LENS[4]), roll=float(LENS[5]), pull=float(X[7]), yaw=float(LENS[7]))
