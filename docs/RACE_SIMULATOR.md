# Race Simulator: drive a map on the screen, look at past drives

Start: double-click `simulator/Race Simulator.bat`. Results in it are results of the **simulator**, not of the real car.

![Start page](simulator_start.jpg)
![Choose a map](simulator_maps.jpg)
![Driving, seen from behind](simulator_drive.jpg)
![The car from four sides](simulator_car.jpg)

## What it does

- **Drive a map:** the real driving program (`simulator/program`, Race Car 15, unchanged) sees only the picture of a simulated camera. It learns the road in one lap, then races for 60 seconds. A visitor can also drive with the arrow keys or the mouse.
- **Draw your own road** with the mouse.
- **Past drives:** plays the recordings of the real car. The small map shows where the car *believed* it was.
- **The bar at the top:** how much of the way of a 60-second race is done.
- **Three views:** from behind, the car's own camera, from above.

## Why it is built this way

- The room is drawn by the graphics card with OpenGL 3.3 through `ctypes`: nothing to install, no internet needed on the WiFi of the car.
- When the graphics card cannot do that, a simpler drawing takes over by itself (`car3d.py`).
- The menus look like the paint of a race car: bright blue, slanted bands, yellow and red. The instruments while driving are untouched by it (compared pixel by pixel).
- Every map stands in one of five worlds: lab, sports hall, garage, sunset, night (`worlds.py`: floor, walls, light). Key 4 or the button before the start changes it. The road and the race stay the same.
- Colour never carries a meaning alone: there is always a word or a sign too.
- The outlines of the real boards and the recordings are not in this repository. Here the list shows 28 made-up practice roads.

## Tests (27 Dec 2026, Windows 11)

From the folder `simulator`:

| Test | What it checks | Result |
|---|---|---|
| `python -I tests/hidden2.py out.txt 80 tests/t_maps.py` | every practice road; start page, list, choice, drive, closing | 35 of 35 good |
| `python -I tests/test_hud.py .` | the instruments with 8883 strange inputs | nothing failed |
| `python -I tests/t_break3d.py` | the 3D world with broken roads and places | 182 cases, 0 bad |
| `python -I tests/t_broken.py` | damaged recordings (needs a short folder path) | nothing failed |
| `python -I tests/t_fallback.py file` (also `rubbish`, `card`, `later`, `good`) | what happens without a working 3D world | every picture good |

`t_walk.py`, `t_ends.py` and `t_marks.py` click through real boards and recordings, so they only run on a computer that has them.