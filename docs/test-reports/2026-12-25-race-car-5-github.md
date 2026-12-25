# Test report: Race Car 5, on GitHub

- Run: [51764314186](https://github.com/minion-dog/race-car/actions/runs/51764314186), 25 December 2026, 09:38 to 09:42 UTC
- Commit: `bdd5bc9`
- Computer: GitHub's Windows Server 2025, Python 3.12.10, numpy 2.5.5, opencv-python 5.1.0.95
- Command: `python -m unittest discover -s tests -v`
- Result: **63 tests in 225 seconds, 61 passed, 2 failed**

Everything here is simulation or calculation. No line is a result of the real car.

## The two failures

| Test | What happened |
|---|---|
| `TC-MEM-6` | The car was lifted and put half a lap further on. It did not find its place (122 cm wrong) and left the road after 20.0 s. |
| `TC-MEM-8` | Another board, without the key N. The car left the road after 19.6 s. |

Both are problems of the program, not of the tests. They failed in the same way on our own computer.

## All tests

| Test | What it checks | Result |
|---|---|---|
| `TC-LNK-1` | stop_car() sends the stop command of the protocol, more than once because a packet can get lost. | passed |
| `TC-LNK-2` | every packet has 16 bytes, the right beginning and end, and a checksum over steering, throttle and byte 11. | passed |
| `TC-LNK-3` | what the driver decides is what the car hears: the same steering, the same throttle, in the same order. | passed |
| `TC-LNK-4` | from the first command to the last the car hears something all the time, also while the program only stands ready. | passed |
| `TC-LNK-5` | the window program dies in the middle of a drive: the driving process stops the car and ends (R7). | passed |
| `TC-EYE-1` | nearly all dashes near the car are found, at the right place. | passed |
| `TC-EYE-2` | what the eyes take for a dash near the car really is one. | passed |
| `TC-EYE-3` | on a road without any dashes, only with the two solid lines, the eyes find no dash near the car and nowhere a mark longer than a dash. | passed |
| `TC-EYE-4` | bright dashes on a dark road: the driver notices it while the car stands, and then finds the dashes as well. | passed |
| `TC-EYE-5` | on a normal board the driver does not take the road for a dark one. | passed |
| `TC-EYE-6` | a black, a white and a grey picture have no dashes, and nothing crashes, also when they come during a drive. | passed |
| `TC-MEM-1` | after less than two laps the car has noticed that it came round, on every board. | passed |
| `TC-MEM-2` | the remembered lap is as long as the true one, not half of it and not two laps. | passed |
| `TC-MEM-3` | the remembered road lies on the true road. | passed |
| `TC-MEM-4` | after the key N nothing of the old road is left: no dash, no lap, no map. | passed |
| `TC-MEM-5` | a driver that has driven on another board before gives, after the key N, exactly the same commands as a new one. | passed |
| `TC-MEM-6` | a car that a hand puts half a lap further on, in the middle of a drive, finds out by itself where it is. | **failed** |
| `TC-MEM-7` | stopped, put down somewhere else and started again without the key N, the car races again without a new warm-up lap and knows its place. | passed |
| `TC-MEM-8` | another board lies there, but nobody pressed the key N: the car stays on the road for 60 seconds all the same. | **failed** |
| `TC-MEM-9` | the car knows how far the solid lines are from the middle of the road, left and right, at every place of the lap. | passed |
| `TC-WAY-1` | the middle of the car stays inside the two solid lines, all the way round (R4). | passed |
| `TC-WAY-2` | the way never asks for a tighter bend than the car can drive. | passed |
| `TC-WAY-3` | the way does not follow the dashes, a lap on it is shorter than a lap along them (R6). | passed |
| `TC-WAY-4` | a car that stands too far to one side and looks out of the road is led back, and not over the line. | passed |
| `TC-WAY-5` | fast on the straight, slow in the tight bend, and it brakes before the bend and not harder than it may. | passed |
| `TC-LIN-1` | on the path the whole width of the car stays between the solid lines, all along the lap. | passed |
| `TC-LIN-2` | no bend of the path is tighter than the car can turn, to the left and to the right. | passed |
| `TC-LIN-3` | the path is longer than the shortest one that this car can drive, and a lap on it takes less time all the same. | passed |
| `TC-LIN-4` | a lap on the path takes less time than a lap along the dashes, and it takes as long as line.py says. | passed |
| `TC-LIN-5` | the planned speeds are possible: getting slower gently, getting faster not more than the car can, no bend too fast for the tyres. | passed |
| `TC-LIN-6` | a car that is 2 cm beside the path and looks 10 degrees away from it is steered back onto it, wherever that happens, and never too tightly. | passed |
| `TC-DRV-1` | before G and after stop() the command is always: wheels straight, throttle off. | passed |
| `TC-DRV-2` | 0.3 seconds after the last picture the throttle goes off and stays off. | passed |
| `TC-DRV-3` | G without a road in the picture: the car creeps a little way, because then the dashes may show, and stops. | passed |
| `TC-DRV-4` | the road disappears during a drive: the car says so and stops after some seconds. | passed |
| `TC-DRV-5` | a car that stands too far left and looks left steers to the right, and the other way round. | passed |
| `TC-DRV-6` | every command of a drive is a whole number inside the limits, and the throttle goes backwards only while the car says BACK. | passed |
| `TC-DRV-7` | the program folder has only code, and in the code there is no long table of numbers and no packed data. | passed |
| `TC-DRV-8` | the driver opens no file while it drives. | passed |
| `TC-DRV-9` | the files that decide how to drive do not even contain a call that could read a file or a picture. | passed |
| `TC-DRV-10` | from the first throttle on, in the warm-up lap and in the race, the car never lets go of it on the road, only when no picture comes or when it backs up. | passed |
| `TC-DRV-11` | after the warm-up lap the driver knows how late this car answers to the steering today. | passed |
| `TC-NEW-1` | an easy oval, with the clock. | passed |
| `TC-NEW-2` | an easy rectangle, against the clock. | passed |
| `TC-NEW-3` | a long road with one dip. | passed |
| `TC-NEW-4` | an L, against the clock. | passed |
| `TC-NEW-5` | a road that changes from left to right and back. | passed |
| `TC-NEW-6` | a free shape, against the clock. | passed |
| `TC-NEW-7` | a dip with a tight left bend. | passed |
| `TC-NEW-8` | an L with a tight bend, against the clock. | passed |
| `TC-NEW-9` | bright lines on a dark road, the board around it is bright. | passed |
| `TC-NEW-10` | bright lines on a dark board, against the clock. | passed |
| `TC-NEW-11` | blue pen on a grey board, with a shadow and a sign beside the road. | passed |
| `TC-NEW-12` | blue pen on a grey board, with a shadow and a tight bend. | passed |
| `TC-NEW-13` | the car stays on the road for a whole run: the warm-up lap and the race of 60 seconds. | passed |
| `TC-NEW-14` | when the car knows the road, its laps take less time than the first one, in the middle of the whole race (R3, R6). | passed |
| `TC-NEW-15` | the car is put down where the road is straight for only about 6 cm, then the first bend begins. | passed |
| `TC-E2E-1` | stands until G, drives, SPACE stops it at once, G drives again, Q closes everything. The recording says what the car heard. | passed |
| `TC-E2E-2` | a warm-up lap that does not come to an end is over by itself, without a key (R5, R7). At most 120 seconds; in this test 4, to save time. | passed |
| `TC-E2E-3` | the pictures stop in the middle of a drive: the throttle goes off, although nobody presses a key (R7). | passed |
| `TC-E2E-4` | somebody closes the window with its X in the middle of a drive: the car stops and the program ends (R7). | passed |
| `TC-E2E-5` | a second program is started while the first one drives: the first one stops and closes itself (R8). | passed |
| `TC-E2E-6` | after the warm-up lap the race begins by itself and ends by itself: 60 seconds, in this test 4. At the next G the car still knows the road, after the key N it learns again (R3, R5). | passed |
