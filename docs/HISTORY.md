# HISTORY: what we built and tested before Race Car 5

Most of the work of 16-24 December 2026 was done in another chat with Claude, not in Claude Code. So Claude Code could not see it, and git did not tell it. This page adds it. The tests themselves are in [`TESTING_HISTORY.md`](TESTING_HISTORY.md).

Written on 25 December 2026 from the notes of that chat and from the program packages that were sent. The recordings are not in git.

**Labels:** REAL = our car drove. RECORDING = measured on films and logs of our car. SIMULATION = computed, never a result of the car.

## 1. What git says wrong, and what is right

The old commits and tags were not changed. These are the corrections:

| In git | Right |
|---|---|
| All old versions carry the date 25 Dec, 11:20 | They were put into git together. The message of each commit says when that copy was saved on the laptop |
| `race-app-18` "saved on 24 Dec 18:20" | That is only when the copy was unpacked again. Version 18 was made on 22 Dec at 00:12 and drove on 22 Dec at 00:22 |
| `line-car-1` "saved on 24 Dec 21:49" | Line Car already drove on 24 Dec at 20:22 and 20:36. The copy in git is a later one, with other numbers in the steering table |
| `car-test` comes after `line-car-1` | Car Test is older. Its first package is from 24 Dec, 19:42 |
| README: every saved version is there | Five were missing: 7.1, 9, 10, 12 and 19. See the end of part 2 |
| `AI_USAGE.md` begins on 24 Dec | The AI was used from 16 Dec on: simulator, all versions of Race App, analysis of the recordings, research |

We compared the packages that were sent for versions 7, 8, 10.1, 10.2, 11, 13-18 and 21 with their tags: the Python code is the same, except for a first name that was replaced.

## 2. The versions, in the right order

"Made" is the time of the package. A version without a REAL result was not driven, or we have no record of a drive.

| Version | Made | What was new | What happened |
|---|---|---|---|
| Simulator and first race code | 16-17 Dec | A car that tries many futures on a computed road | SIMULATION only. It had been given the true map and the true place, so its 8-11 laps a minute meant nothing for the car |
| Car Lab, Car Check, Car Poke | 17 Dec | Tools: camera, commands, single tests | REAL: steering right and driving forwards and backwards worked after charging |
| Race App 1-4 | 20 Dec, 14:54-15:26 | First app that follows the road | REAL: crawled, then far too much throttle. Recording failed. SPACE did not stop the car |
| Race App 5 | 20 Dec, 15:58 | Recording works | REAL: turned fully left and stopped |
| Race App 6, 6.1 | 20 Dec, evening | Driver in its own file, 105 tries of steering in every picture | REAL: the car had almost no power, most likely an empty battery |
| Race App 6.2 | 20 Dec, 20:01 | Shows the power, SPACE always stops | REAL: throttle ran away, the car drove on over the bare floor for up to 20 s |
| Race App 7 | 20 Dec, 23:10 | Written again from zero: only the row of dashes, one fixed throttle | REAL: followed the dashes down a whole straight for the first time (2.2 s), then left at the corner |
| Race App 7.1 | 20 Dec, 23:24 | Slower, reads its speed from the dashes | Not driven, the battery was empty |
| Race App 8 | 20 Dec, 23:51 | By hand the car drives only while a key is held | REAL, 21 Dec 00:01: did not roll in 44 s, the throttle was too low to start |
| Race App 9 | 21 Dec, 02:18 | One decoder thread for the video, new screen | No record of a drive |
| Race App 10, 10.1, 10.2 | 21 Dec, 15:46-19:33 | Remembers how the road bends, second video reader | REAL (10.1, 10.2): answers quickly now, but barely rolled. The camera row was set wrong |
| Race App 11, 12 | 21 Dec, 20:17-21:22 | Simple screen, sets its own throttle | Steps on the way to 13 |
| **Race App 13** | 21 Dec, 21:41 | Throttle from the measured speed | **REAL, 21:47, white 1: about one lap in two attempts.** Best drive of all Race App versions. Left twice at the same right bend |
| Race App 14-17 | 21 Dec, 21:58-23:41 | Measured delay, camera row 205, measured steering | REAL: weak car, stood still or crept |
| Race App 18 | 22 Dec, 00:12 | No extra throttle in bends | REAL, 00:22: stood about 9 s, crept, 0 laps. The front wheels did not follow the keys. After that this car was broken |
| Race App 19 | 22 Dec, 01:04 | Finds paler dashes | Never driven. Not better in simulation |
| Race App 20 | 22 Dec | Planner with several hundred tries | Never finished, not in git |
| Race App 21 | 24 Dec, 19:33 | For the new car: camera row 197, looks in red as well | REAL: "LOST" all the time, its size rules threw out big dashes |
| Car Test | 24 Dec, 19:42 | Commands only, no video | See `TESTING_HISTORY.md`, part 1 |
| Line Car 1 | 24 Dec, evening | New from zero: finds dark marks in a row | REAL, 20:22 pink: drove, did not turn, followed a printed road sign. REAL, 20:36 white: followed the dashes at about 2 cm/s, no lap |
| Line Car 2, 3 and Race Car 1-5 | 25 Dec | See the README and `AI_USAGE.md` | See the table in the README |
| After Race Car 5 | 25 Dec | Changes on the laptop, not in git yet | About 9.6 laps on the easiest board, as reported by us. The recording was not checked for this page |

The five missing versions are ready as commits with the tags `race-app-7.1`, `race-app-9`, `race-app-10`, `race-app-12` and `race-app-19`. Each stands beside the main line, on top of the version before it, so nothing old moves. Installer files were left out and a first name was replaced, as in the other versions. The other chat could not push tags, so they are in the file `race-app-missing-versions.bundle`, which is not in git. With that file in the project folder:

```
git fetch race-app-missing-versions.bundle "refs/tags/*:refs/tags/*"
git push origin race-app-7.1 race-app-9 race-app-10 race-app-12 race-app-19
```

## 3. What we decided, and why

| Date | Decision | Why |
|---|---|---|
| 17 Dec | No changes to the car | It may have to go back |
| 17 Dec | Only the camera of the car, no camera from above | Rule of the lecturer |
| 20 Dec | Stop the planner of version 6, begin again with the dashes | It failed on the real car every time the car had power |
| 21 Dec | No keys during a race, the car sets its own throttle | Against the rules |
| 22 Dec | Go step by step: wheels, straight, circle, one corner, one slow lap | We changed the driver before we knew that the car obeys |
| 22 Dec | Drive clockwise if we may choose | Our old car turned more tightly to the right, and simulation agreed |
| 24 Dec | Drop Race App, begin again with Line Car | Three rewrites on the same base still missed clear dashes |
| 25 Dec | No stored map | Race Car 1 used one, made from photos from above |

## 4. Mistakes of the AI in that time

1. It gave the simulator the true map and place and reported the laps as if the car could do them.
2. It trusted a simulated car that obeys every command. The real one did not.
3. It changed the driver many times before it checked that the wheels follow a plain command.
4. It changed several things in one version, so nobody could see which change helped.
5. It used strict sizes for dashes that were drawn by hand.
6. It named causes too early: battery, camera row, bad car.
7. Nothing stopped two windows from sending commands to the car at once (seen on film on 24 Dec).
8. The fast paths that it calculated for white 1 on 21 and 25 Dec are wrong on the right side of the board: the photo cuts the outer line off there, and the path runs up to 1.2 cm over it. They were never driven. Race Car 2 to 5 do not use them.
