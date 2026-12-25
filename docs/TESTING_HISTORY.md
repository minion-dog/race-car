# TESTING HISTORY: the tests of 16-25 December that were not in git

The tests of Race Car 5 are in [`TESTING.md`](TESTING.md). This page has the older ones and one test of Race Car 5 on photos of our boards. They were done in another chat, see [`HISTORY.md`](HISTORY.md).

**Labels:** REAL = our car drove. RECORDING = measured on films and logs of our car. SIMULATION = computed, **never a result of the car**.

The recordings, the older simulators and the photos of the boards are not in git (rule R1: no board data in the project). So these tests cannot be run again from here.

## 1. Tests with the real car

| When | Version, board | Result |
|---|---|---|
| 17 Dec | Car tools | After charging: steering right, forwards and backwards worked. Left was not seen to move |
| 20 Dec, 18:10 | Race App 5, by hand | Full throttle: begins to roll after about 1 s, then fast |
| 20 Dec, 19:01-19:28 | Race App 6, 6.1 | 0-5 cm/s, even with a lot of throttle. Most likely an empty battery |
| 20 Dec, 21:15-21:43 | Race App 6.2 | Throttle ran away, up to 20 s over bare floor, steering jumped from side to side |
| 20 Dec, 23:15 | Race App 7, pink | 2.2 s along the dashes, 36 cm/s and then 23 cm/s, left at the first corner |
| 21 Dec, 00:01 | Race App 8, white | Throttle 0x91 to 0x97 for 44 s: did not roll |
| 21 Dec, 21:47 | Race App 13, white 1 | About one lap in two attempts. Left twice at the same right bend |
| 21 Dec, 23:24 | Race App 16, by the time | Full left for 1.8 s turned the car 0-3 degrees. At 21:47 it had turned 155 degrees in 1.6 s |
| 22 Dec, 00:22 | Race App 18, white 1 | Stood about 9 s, then 1-8 cm/s, 0 laps |
| 22 Dec, 00:28 | Old car upside down | Left and right held: the front wheels did not visibly move |
| 24 Dec, 18:28 | New car, upside down | Front wheels twitched and buzzed, also without a key, and did not follow the keys |
| 24 Dec, 19:37 | Race App 21, second pink board | "LOST" in all pictures, no throttle |
| 24 Dec, 20:22 | Line Car, pink with a road sign | 6.5 s until it rolled. Full left turned it only 12 degrees in 25 s. Two windows were sending commands. The eyes took the road sign for dashes |
| 24 Dec, 20:36 | Line Car, white | Dashes found well (843 pictures with the line, 347 from memory, 302 without). About 2 cm/s, turned about half as much as told, put back by hand about 4 times, no lap |

## 2. Measured on recordings

| What | Value | From |
|---|---|---|
| Delay, command to picture, with OpenCV as it comes | 0.72-0.84 s | 4 drives, 20 Dec |
| The same with one decoder thread | 0.20 s | 21 Dec, 21:47 |
| Speed at throttle 0x96 with a full battery, old car | about 23 cm/s | 20 Dec, 23:15 |
| Throttle that starts a standing car, old car | 0xA4 for 0.5 s, 6 of 6 times | 20 Dec, 23:15 |
| Tightest radius, old car | left about 16 cm, right about 9.7 cm | 21 Dec, 21:47 |
| Steering byte for straight on, old car | 0x82, between 0x7F and 0x84 | 21 Dec, 21:47 |
| Picture row of the horizon | 192-197 on 20 Dec, 203-211 on 21 Dec, 194-202 on the new car | side lines that meet |
| Radius of the new car at full right | about 40 cm, few pictures | 24 Dec, 20:36, before Race Car 1 |

The last line does not describe the car as it drove on 25 Dec. We do not know why it turned so little that evening: two senders, weak steering or something else.

## 3. Eyes, tested on real pictures

| Version | Pictures | Result |
|---|---|---|
| Race App 7 | bare floor, 388 | a row of dashes in 1 |
| Race App 7 | floor beside a chair, 251 | 0 |
| Race App 7 | desk or in the hand, 496 | 3 |
| Race App 7 | white board, 19:25 | row found in 85 % |
| Race App 18, new car | pink, 675 | ready to drive in 0 |
| Race App 21, new car | the same 675 | ready to drive in 655 |
| Line Car | pink A, pink B, second pink, 40 each | 40, 36 and 40 |

## 4. Simulation: what helped and what did not

An older simulator, drawn from photos of the boards. Half a car over the line is an exit, then the car is put back.

| Test | Result |
|---|---|
| Delay 0.36 s, 0.46 s, 0.56 s (Race App 10, pink, 3 minutes each) | 5, 18 and 37 exits. Every 0.1 s costs a lot |
| Real delay 0.46 s, driver believes 0.36 s | 37 exits against 18. A wrong delay is as bad as a longer one |
| More throttle, 0x96 to 0x97 | 5 exits become 25 |
| Slower before tight bends | No fewer exits, a third of the laps |
| Steering by the road that is known, not by single dashes | 0x9A: 17.1 laps and 3 exits, against 12.8 and 31 |
| Car finds its place on a map and learns its own pull to one side | New starts: 5.7 laps and 2.3 exits a minute, against 3.5 and 3.7 |
| Driving the calculated fastest path | 69 exits in 3 minutes. It uses the whole steering and leaves no reserve |
| Clockwise or anticlockwise (Race App 18) | White 1: 16 fails in 7 races against 44 in 7. Pink: 18 in 7 against 52 in 3 |
| Steering by the solid lines when no dash is seen | Good on real films, worse in simulation. Never switched on |

Lessons: short simulations lie (the same driver had 4 and 9 exits), so a gain must hold with new seeds. A stop that needs a hand counts as a fail as well.

## 5. SIMULATION: Race Car 5 on photos of our boards (25 Dec, 21:30)

**Question:** does Race Car 5 (`202691d`) fail in the simulator on our own boards as it fails in reality?

**How:** the simulator in `sim/` with its car, camera and delays unchanged, but the floor shows a photo of the board. The program saw only camera pictures. Start on the longest straight. A warm-up lap, then 60 seconds. Seeds 1-4 in each direction. In the race the car drives on after an exit, in the warm-up lap an exit ends the run.

| Board | Direction | Finished the warm-up | Laps in 60 s | Exits per race | Reverses per race |
|---|---|---|---|---|---|
| Pink | clockwise | 3 of 4 | 8.7, 8.2, 8.7 | 0, 2, 1 | 1, 1, 0 |
| Pink | anticlockwise | 2 of 4 | 5.3, 5.1 | 4, 5 | 11, 11 |
| White 1 | clockwise | **0 of 4** | - | - | - |
| White 1 | anticlockwise | 4 of 4 | 6.8, 6.7, 6.4, 7.2 | 1, 7, 2, 2 | 2, 5, 3, 2 |
| White 2 | clockwise | 4 of 4 | 7.3, 8.8, 8.6, 8.6 | 1, 0, 0, 0 | 0, 0, 0, 0 |
| White 2 | anticlockwise | 4 of 4 | 5.5, 6.4, 5.2, 7.1 | 6, 7, 6, 5 | 4, 5, 6, 1 |
| Long board with the blue road | both | **0 of 8** | - | - | - |

**Where it leaves** (cm, x to the right, y up, from the lower left corner of the photo, 70 x 100 cm):

- White 1, clockwise: always at the upper right bend, about (69, 90), while the program said `HOLD`.
- White 1, anticlockwise: 9 of 12 exits at about (14, 35), the lower left bend.
- White 2, anticlockwise: 15 of 24 exits at about (69, 14), the lower right bend.
- Pink, anticlockwise: 4 of 9 exits at about (57, 95), the top.

**What fits the real car:** on pink and white 1 the real car also ran wide in tight bends, and on pink it reversed about 18 times in its race. In simulation many reverses came only anticlockwise.

**What we do not know:**

- In which direction the real drives of 25 Dec went. That should be written down for every drive.
- Whether the photo is right at the upper right corner of white 1: the outer line is cut off there and was drawn again at the edge.
- The real size of white 1, white 2 and the blue board. White 1 and 2 are taken as 70 x 100 cm. The blue board is an estimate: about 78 x 187 cm, road about 7 cm wide. The other boards have 10-12 cm.
- The blue board is not the "long white board" of the README. We have no photo of that one.
- Four seeds are few. The simulator is easier than reality.
