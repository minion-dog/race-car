# Settings of the extras

One window with switches. The race uses only what is ON. An extra that is OFF is not loaded at all, so it cannot confuse the car.

| Switch | What it adds to the race |
|---|---|
| TWO CARS | looks for another car, stays behind it or passes it |
| CONES AND PEOPLE | drives past a cone or another small thing, and stops for a person (Race Car 26 and newer); switches TWO CARS on, too |
| OBEY SIGNS | STOP, NO ENTRY, SPEED 20 to 100 (percent of the top speed), the traffic light, and the triangles PEOPLE CROSS HERE and BUMP. It looks for cars and people as well: if somebody stands beside the first triangle, the car waits |
| OUTLINES AND NAMES | shows cars, objects, signs and their names; switches the racing look on, too |
| NIGHT EYES | makes a dark picture readable; in normal light nothing changes. The window then shows the bright picture and says NIGHT EYES ON, or how bright the floor still is |
| RACING LOOK | the window looks like a racing game, with the overlay of the simulator (`overlay/`): the path in the colours of its speed, red and white walls, glass wheels. In the first lap also a frame round every dash; once it knows the board only the road, and of the names only signs, lights and cars. On a busy laptop the walls go first. Under the round map it says CLOCKWISE or ANTICLOCKWISE once it knows a whole lap |

Any of the six can run together. Driving with keys, driving with hands and the QR cards are programs of their own: choose them under WHO DRIVES, the switches do not count there.

- Start: `Race Car Extras.bat` in a packed folder. When the race window is closed, the settings come back with the last choice.
- Make a packed folder: `python menu/pack.py <folder of Race Car 22 or newer> <new folder>`. The race car's folder is only read.
- One program with everything: `python menu/pack.py <race car> <new folder> <simulator folder>` (the folder `simulator` of the branch `design`). Start it with `START Race Car.bat`: opening page, RACE THE REAL CAR with these switches, DRIVE A MAP, PAST DRIVES, MUSIC. Real boards and drives are not packed.
- `freeze.py` says it in the race window when the camera picture stands still for 0.4 s or more. It does not steer the car.
- `race_with_extras.py` puts the driver together from the chosen parts. No line of the race program is changed.
- Tests: `python -B menu/test_extras.py`, `test_direction.py` and `test_freeze.py` in a packed folder (copy the test there).
- Tried with a recorded drive and drawn signs, against a fake car. **Not tested on the car.**
- For most laps in 60 s use the usual race file, not this one.
