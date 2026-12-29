# HISTORY: what we built and tested before Race Car 5, and Race Car 14 to 20

Parts 1 to 4 are about the time before Race Car 5. Part 5 is about the last two days: Race Car 14 to 20.

Most of the work of 16-24 December 2026 was done in another chat with Claude, not in Claude Code. So Claude Code could not see it, and git did not tell it. This page adds it. The tests themselves are in [`TESTING_HISTORY.md`](TESTING_HISTORY.md).

Written on 25 December 2026 from the notes of that chat and from the program packages that were sent. Part 5 was written on 28 December 2026. The recordings are not in git.

**Labels:** REAL = our car drove. RECORDING = measured on films and logs of our car. SIMULATION = computed, never a result of the car.

## 1. What git says wrong, and what is right

The old commits and tags were not changed. These are the corrections:

| In git | Right |
|---|---|
| All old versions carry the date 25 Dec, 11:20 | They were put into git together. The message of each commit says when that copy was saved on the laptop |
| `race-app-18` "saved on 24 Dec 18:20" | That is only when the copy was unpacked again. Version 18 was made on 22 Dec at 00:12 and drove on 22 Dec at 00:22 |
| `line-car-1` "saved on 24 Dec 21:49" | Line Car already drove on 24 Dec at 20:22 and 20:36. The copy in git is a later one, with other numbers in the steering table |
| `car-test` comes after `line-car-1` | Car Test is older. Its first package is from 24 Dec, 19:42 |
| README: every saved version is there | Five were missing until 26 Dec: 7.1, 9, 10, 12 and 19. See the end of part 2 |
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
| Race Car 6-14 | 25-27 Dec | Tags `race-car-6` to `race-car-14` | See the table in the README. Race Car 14: part 5 |
| Race Car 15-17 | 27 Dec | No tags yet: commits `fd9c4d6`, `5e47085` and `d20e5d1` | See part 5 |

The five missing versions were added on 26 December 2026, with the tags `race-app-7.1`, `race-app-9`, `race-app-10`, `race-app-12` and `race-app-19`. Each stands beside the main line, on top of the version before it, so nothing old moved. That is why they are found under the tags on GitHub and not in the list of commits of `main`. Installer files were left out and a first name was replaced, as in the other versions.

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

## 5. Race Car 14 to 21

Race Car 14 to 17 were made on 27 December 2026, the day of the semifinal, Race Car 18 to 21 on 28 December, the day of the final. "Made" is the time of the copy that was saved. "Laps" is what the program counted by itself in the 60 seconds after the warm-up lap. Which wheel crossed a line can only be seen in the film, and we did not look at every film.

| Version | Made | Why | What was new | REAL |
|---|---|---|---|---|
| Race Car 13 | 13:45 | Here for comparison: until now the documents said that it had not driven | D29 to D33 in [`DESIGN.md`](DESIGN.md) | Long white board 12.1 laps. White board 1: 5.1 and 6.6. Camel board 8.0 |
| **Race Car 14** | 15:49 | In a U-turn that is too tight for it the car crept at 20 cm/s, although it has to back up there anyway | It takes such a turn at 26 cm/s (D34) | Camel board 8.7 to 8.85 laps, the best on this board. Easy pink ring 12.10, off the road once |
| **Race Car 15** | 17:47 | Repairs after the semifinal. The program reads from the floor how far it drove, and at full speed the light of the lamps on the paper made the floor seem to stand still | The light of the lamps is not floor. Where the floor says almost nothing, the expected way stays (D35) | White board drawn by hand 12.20 laps, never off the road. New white board 12.25, once 1.4 cm over a line. Pink board 7.03 in its third try: two starts before it failed |
| Race Car 16 | 17:52 | The real car left the road twice in the middle of a tight turn of its first lap, once with Race Car 13 and once with 14: it saw hardly a dash there, and the wheels went to the other side | The wheels stay on their side there (D36) | Not driven. It was a step between two repairs |
| Race Car 17 | 18:37, last change 23:39 | Race Car 15 is fast, but it can still go over a line. In the final a car that somebody has to put back loses more than a slower lap | It looks at the lines before it is there: it steers away from them, or it stops, backs up a few cm and takes the bend again. In the race and in the first lap (D37 to D45) | Not driven |
| Race Car 18 | 28 Dec, 09:30 | The first lap on a board that it has never seen was the weakest part: it was slow, it stopped for nothing, and most of the times that it left the road were there | A quicker first lap, stops that cost less time, more room around a turn that is too tight, and five steps with which it knows a turn before the lines leave the picture. That is an idea of the student. And a second start file with another window (D46 to D54) | Not driven |
| **Race Car 19** | 28 Dec, 10:17 | A car that something held at the thick line stood there for ever | It does not stop a car that stands, and backwards, too, the wheels come back a little (D55) | Long easy board 11.8 laps, easy pink board 13.6, camel board 8.3: never over a line. **White board 1: beside the road after 27 seconds, 2.8 laps** |
| **Race Car 20** | 28 Dec, 11:37 | In front of a tight turn of the first lap it knew too little of the road, and was too fast. And the lecturer wished for two cars on one road | The road that it knows stays when it corrects its lens, and it is not faster than it can see (D56, D57). With a third start file: it sees another car, stays behind it, or passes it (D58 to D62) | White board 1: **beside the road after 44 seconds, 4.6 laps**. With the start file for two cars, on an easy board: in the first lap it stood 15 to 20 cm behind a black box until a hand took it away, then 12.0 laps, no stop. Then with a second car on the road. Camel board: 6.9 laps and two passes, the left one clean, in the right one the middle of the car came 2.2 cm over the line; later a hard stop in a bend made it slide. White printed board: 6.7 laps and two passes on the right, both with the middle of the car over the line (1.5 and 2.4 cm), and in the first lap it stood for 13 seconds, also because of things beside the board, and a hand had to move it |
| Race Car 21 | 28 Dec, 12:36 | Both drives on white board 1 ended when the car stopped before a line at 52 cm/s: the stop turned it round | When it is too fast it does not stop, it only lets go of the throttle and goes on slowly (D63). On a board with a turn that is too tight for it, it stays in gear 4 or below (D64) | **Not driven yet** |
| Race Car 22 | 28 Dec, 13:00 | On easy boards the real car kept to its plan within 1 to 4 % in gear 5, and in most laps it had 2 to 3 cm of room to the lines: there it can be faster | On a road where every turn fits it takes gear 6 after a lap with more than 1.4 cm of room, and goes back when there were only 0.8 cm or it came over a line. Gear 6 is faster, 53 to 90 cm/s (D65) | Three drives. **13:20,** with the start file for two cars, on the camel board: first lap 24.6 seconds, because it stood 8 seconds behind a car that stood, until a hand took it away. Then 5.4 laps, never over the line, and two passes on the left past the standing car, without a stop. It followed a slow car for 11 seconds without passing, and stood 2.6 seconds for a car that was gone. **13:29, alone, on white board 1:** first lap 24.0 seconds with 3 back-ups, once 1.0 cm over the line for 0.4 seconds. Then 6.1 to 6.3 laps in the 60 seconds, never over the line, with three back-ups in every lap. **13:35, two cars, on a wider white board:** first lap 13.1 seconds with 1 back-up, then 8.0 laps and seven passes. Six stayed on the road, there was one light touch, and in the last pass the middle of the car was 0.2 cm over the line for 0.14 seconds. If it ever was in gear 6 is not written down |
| Race Car 23 | 28 Dec, 14:12 | On white board 1 the car backed up three times in every lap, two of them for nothing: it stopped 2.5 cm before the line, and the planned path itself comes that near. And in real first laps every back-up cost 3.4 to 6.7 seconds | It stops 1.5 cm before the line there (D66). In the first lap: no hard push where it hardly sees its road, and a shorter crawl after a back-up (D67). Past another car it stays 2 cm inside the line (D68) | One drive, 14:27, white board 1, with the start file for two cars: before the first turn it stopped for something that was not there, and then it did not get round that turn. No race |
| Race Car 24 | 28 Dec, 15:27 | Two looks at nothing stopped the first lap. On a wide printed board Race Car 22 crawled where there was room on both sides. And the box with the start keys covered the road | Two looks only make it slower (D70). Beside its planned way it gets slower only when a line is near (D69). A car that stands beside ours and drives off no longer ends the program (D71). In the new look the start keys stand at the left | 15:42, printed white board with a second car: 6.9 laps |
| **Race Car 25** | 28 Dec, 16:00 | In five drives with a second car ours got slower 15 times for a place where another car had been, and 13 times nobody was there | It remembers a place only when the other car really stood there (D72) | **The version of the evening of the final.** Easy pink ring 13.28, **15.21, our best race**, and 12.90 laps. White board 1: 6.26. Printed white board 10.49. Long blue board 2.11 laps with 26 back-ups; the lecturer had taken this board out because nobody can drive it. With a second car: a white board of 332 cm 9.2, the camel board 8.95 and 8.28, the printed white board 5.4 to 9.6 |
| Race Car 26 | 28 Dec, 20:10 | In three races with a second car (19:26 to 19:28) ours stayed in gear 4 up to the end, although the other car was long gone. And it saw a cone and a small figure on the road too late (17:28) | After two whole laps without another car it drives at full speed again (D73). A fourth start file: it drives past a cone and makes a full stop for a person (D74) | Not driven |
| **Race Car 27** | 28 Dec, 21:00 | In gear 6 the car came into bends faster than its tyres hold, and on two boards gear 6 was slower than gear 5 | In gear 6 the bends are as fast as in gear 5, only the straights are faster (D75). A lap in gear 6 has to beat the best lap of gear 5, or the car goes back one gear (D76) | Not driven. SIMULATION with tyres like the real ones, 144 races each, alone on the road: Race Car 26 left the road in 16 of them, Race Car 27 in 1, with 3 % fewer laps |

**What happened on white board 1 (REAL, 28 Dec, 12:09 and 12:11).** Race Car 20 and then Race Car 19 both ended beside the road and were stuck there, for the same reason. In gear 5, in a corner to the right, the car came with 52 cm/s, saw that it would run over the outer line, and stopped before it. At this speed the stop itself turned the car round: by 107 degrees with Race Car 20, by 82 with Race Car 19. The first laps were learned (14.8 and 14.9 seconds), and in the tight U-turn both backed up twice in every lap, as planned: there the board turns with 11 cm, and the car needs 18. Until gear 5 nothing went wrong. Race Car 21 is the answer to these two drives. The simulated car does not turn round when it stops, so only a drive on this board can say if it is enough. Race Car 22 has the same answer in it, and at 13:29 it drove here for the whole 60 seconds, never over the line. But it backed up three times in every lap, always at the same three places around the U-turn, and two of the three were for nothing: it stops 2.5 cm before the line, and the planned path itself comes that near. Race Car 13 with the same car backed up once a lap there.
**What the tyres hold (REAL, measured on 28 Dec, 20:30).** 598 whole bends out of 19 recorded drives. As long as a bend pulls the car sideways with up to 200 cm/s², it turns as its wheels say. From 200 to 225 it turns 6 % less, up to 260 it is 15 % less. Gear 6 asked for 197 in its bends, and the real speed is often 10 cm/s or more above the plan. The simulated tyres held 300 to 500, so in SIMULATION gear 6 never left the road. That is why we did not see it before the evening of the final.

**A try for every corner (SIMULATION, thrown away).** Our idea: the car knows the best speed for a straight, so every lap is a try for the next corner, and it keeps what was faster. We built it in four ways. No race left the road, but there were always fewer laps: 9.7 to 10.0 instead of 10.3. Why: [`DESIGN.md`](DESIGN.md), part 9.10. What is left of the idea is the rule of Race Car 27: a whole lap in gear 6 is a try, and the best lap of gear 5 is what it has to beat.

**The virtual car (28 Dec, after the final, all of it SIMULATION).** Until then a version drove in the simulator without its window, its keys and its network. `virtual_car/` speaks like the real car, so the whole program drives in it, unchanged. On its first evening it showed two things that no test had shown. The program with the traffic signs used a name twice, and its driver stopped with an error in the middle of the road (repaired, `TC-COD-9`). And behind a bend the car read a red light nine times and still drove past, because it did not know yet how large the light was. Now it remembers where a sign stood (`TC-SGN-46` to `TC-SGN-48`).

**A phone drives in it (29 Dec, SIMULATION).** The window of a virtual car shows a QR code. The phone opens a page in its browser, without installing anything, and one thumb steers while the other one drives. The page takes its thumbs and instruments from `web/` and its small server from `phone/`. In the first whole drive a program in the place of the phone found what the small tests had not: the numbers of the referee were of a kind that cannot be sent, and the game would have ended as soon as a phone joined (repaired, `TC-VIR-39`). No real phone has tried it yet.

**The version for a browser (29 Dec, SIMULATION).** `web/` is a page without a library: the same calculated car in JavaScript, seven made-up boards, and Race Car 27, 25 and 19 as ghosts to drive against, for one minute. It opens with a double click and works without a network. It is ready for GitHub Pages, but it was not published yet.

**A road that splits in two (29 Dec, SIMULATION).** With NO ENTRY on one of the two paths the car takes the other one. The race program was not changed: the closed path is painted out of its picture. On the way we found an old bug in `signs/`: parts of the car's own drive were counted twice, so a sign behind a bend seemed too near. It also happened to the real car, whenever the race program left out a picture.

**Speed limits in percent (29 Dec).** SPEED 30 is 30 % of the top speed of the car, 50 is 50 %, 100 and END are no limit. Every number from 20 to 100 is read now, before there were only 30 and 60.

**In the final** we drove with Race Car 25. Before that day the version that had proven itself for longest was Race Car 15. On 27 December it drove on three boards. On white board 1 it has no result, and in SIMULATION it leaves the road there in the U-turn of its first lap. Race Car 19 was quicker in the first lap and never left the long easy, the easy pink and the camel board, but on white board 1 it did. So the board decides, and a try on that board before the race.

**SIMULATION, always the same boards and seeds for both.** Race Car 15 against 17, 80 races: off the road 58 times in 20 of 38 races and put back by hand 16 times, against 17 times in 12 of 38 races, at most 0.6 cm deep, and never put back. 8.82 against 8.65 laps. Race Car 17 against 18, 29 pairs of races: the first lap 17.0 against 14.7 seconds, off the road in it 8 against 5 times, put back by hand 6 against 2 times; the race 8.52 against 8.59 laps. Race Car 20 against 21, 32 races on four boards with sharp turns: no car left the road in the race, one first lap left it with both, and 21 was 0 to 0.6 laps slower.

What changed between two versions stands in the commits, one thing in each: `git log`. The numbers and what we threw away: [`DESIGN.md`](DESIGN.md), parts 8 and 9. The tests: [`TESTING.md`](TESTING.md).
