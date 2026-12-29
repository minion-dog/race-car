# Race Simulator: drive a map on the screen, look at past drives

Start: double-click `simulator/Race Simulator.bat`. Results in it are results of the **simulator**, not of the real car.

![Start page](simulator_start.jpg)
![Choose a map](simulator_maps.jpg)
![Driving, seen from behind](simulator_drive.jpg)
![The car from four sides](simulator_car.jpg)
![Nine places outside](simulator_places.jpg)

## What it does

- **Drive a map:** the real driving program (`simulator/program`, the same files as in `race_car/`, now Race Car 27; `TC-COD-11` checks it) sees only the picture of a simulated camera. It learns the road in one lap, then races for 60 seconds. A visitor can also drive with the arrow keys or the mouse.
- **Draw your own road** with the mouse.
- **Past drives:** plays the recordings of the real car. The small map shows where the car *believed* it was.
- **Virtual Car:** up to four simulated cars on one board, as ghosts or in a race. Race Cars drive them, or you, a phone, another PC. It has [a window of its own](../virtual_car/README.md); when it is closed, the opening page comes back.
- **The bar at the top:** how much of the way of a 60-second race is done.
- **Three views:** from behind, the car's own camera, from above.

## Why it is built this way

- The room is drawn by the graphics card with OpenGL 3.3 through `ctypes`: nothing to install, no internet needed on the WiFi of the car.
- When the graphics card cannot do that, a simpler drawing takes over by itself (`car3d.py`).
- The menus look like the paint of a race car: bright blue, slanted bands, yellow and red. The instruments while driving are untouched by it (compared pixel by pixel).
- Every map stands in one of 14 worlds. Five are rooms (lab, sports hall, garage, sunset, night), nine are places outside: city, city at night, space, volcano, beach, snow mountain, race track, jungle, palm city. Key 4 or the button before the start changes it. The road and the race stay the same.
- The places are our own drawings, made by rules in `place_*.py` and worked out beforehand with `bake.py` (files in `places/`, each under 3 MB). When such a file is missing or damaged, the lab is shown.
- Between the paper and the far houses stand three rows of things: small ones at the edge, then trees, stalls and parks, then whole houses. Every place has about 50 of its own (`close_*.py`); `close3d.py` sets them around the paper of any size, never on it, and always in the same way for the same road.
- The camera view paints what the program really knows (`detection.py`): its planned path, the edges it believes in, and frames around the dashes it has found. The colour of the path is the speed planned there, from red over orange and yellow to green; one arrow = fast, two = medium, three = slow, so the speed can be read without the colours. On both edges of the road stand see-through walls of red and white blocks. They shine at the road and fade away upwards, and the wall the car comes close to gets brighter and a bit higher.
- The camera view shows both front wheels as blue glass, as if one sat in the car. Each wheel stands at the angle that the simulated car has just then; in a bend the inner one turns more. The pictures were worked out before (`bake_wheels.py`), so they cost about 0.2 ms.
- Colour never carries a meaning alone: there is always a word or a sign too.
- The outlines of the real boards and the recordings are not in this repository. Here the list shows 28 made-up practice roads.

## Tests (28 Dec 2026, Windows 11)

From the folder `simulator`:

| Test | What it checks | Result |
|---|---|---|
| `python -I tests/hidden2.py out.txt 80 tests/t_maps.py` | every practice road; start page, list, choice, drive, closing | 35 of 35 good |
| `python -I tests/t_worlds.py` | every world is drawn, looks different, changes fast; missing and damaged place files | all good |
| `python -I tests/t_detection.py` | the paint of the camera view: 500 odd inputs, exact place on the road, arrows, the red and white walls, speed | all good |
| `python -I tests/test_hud.py .` | the instruments with 8883 strange inputs | nothing failed |
| `python -I tests/t_break3d.py` | the 3D world with broken roads and places | 202 cases, 0 bad |
| `python -I tests/t_broken.py` | damaged recordings (needs a short folder path) | nothing failed |
| `python -I tests/t_fallback.py file` (also `rubbish`, `card`, `later`, `good`) | what happens without a working 3D world | every picture good |

`t_walk.py`, `t_ends.py` and `t_marks.py` click through real boards and recordings, so they only run on a computer that has them.