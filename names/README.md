# Outlines and names

The race window draws an outline around what it sees and writes its name on a plate:

| What | Name in the window |
|---|---|
| another car that moves, or a yellow toy car | CAR and how far away it is |
| anything else on the road | OBJECT: the program does not know what it is and does not guess |
| a traffic sign | STOP, NO ENTRY, SPEED 20 to SPEED 100, END OF SPEED LIMIT |
| a traffic light | TRAFFIC LIGHT: RED, YELLOW or GREEN, with a ring around the lamp that is on |

Every colour is also written as a word, so nobody has to tell red from green.

- Nothing here steers the car. When it fails, the window goes on without names.
- It needs a race program with the racing-game look (`look.py`, Race Car 22 or newer) in the same folder, or in `race_car` beside this one, and the folder `signs`.
- Start: `Race Car with Names.bat`. Tests: `python -B test_names.py`.
- Tried on two recorded drives with a second car and on drawn signs. Not tested on the car, and not with printed signs in front of its camera.
- Known mistake: beside the board the floor is sometimes taken for an OBJECT. Things wider than 240 pixels are left out for that reason.