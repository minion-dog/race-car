RACE SIMULATOR

Start it with a double-click on "Race Simulator.bat". ESC always goes one step back.
It needs Windows, Python 3.12, numpy and OpenCV 5; any graphics card of the last ten years. No internet, and it never talks to the real car.

DRIVE A MAP
  Choose one of the real boards or practice boards, or draw your own road with the mouse.
  Then the real driving program (folder "program", unchanged) drives it: first one lap to learn
  the road, then 60 seconds of race. It sees only the picture of the simulated camera.
  Or drive yourself: arrow keys, or hold the mouse button and steer with the mouse. 1 to 6 = gear.
  While it drives: 1, 2, 4 = speed of the simulation, 0 = other view, SPACE = pause.
  The results are results of the simulator, not of the real car.

PAST DRIVES
  All drives of the real car that are in Downloads or beside this program, with their film.
  SPACE = pause, left and right = 2 seconds, up and down = speed, ENTER = next, BACKSPACE = the one before.
  The small map shows where the car believed it was. A triangle under the time bar: trouble there.

MUSIC AND MOTION
  Music on or off, song, volume; the motion behind the pages on or off. songs.py makes three tracks of our own.
  Your own mp3 or wav files go into the folder My Music. The famous race songs are not in the program, only links to them.

FILES
  music.py, songs.py, sound_page.py, options.py, motion.py   music and motion     extras_page.py   the real car, when the race program lies beside it
  studio.py              the window and the pages            start_page.py     the first page
  ui.py                  look, buttons, keys                 hud.py, hud_art.py   the instruments
  world3d.py, gl.py, light_programs.py, world.npz   the lab in 3D: light, shadows, mirrored floor, drawn by the graphics card (OpenGL 3.3)
  car3d.py, car_model3d.py   a simpler drawing; it comes by itself when the graphics card cannot do that
  boards.py, maps_page.py   the maps
  draw_page.py           draw your own road                  drive_page.py, engine.py, hands.py   the simulator
  library.py, replays_page.py, play_page.py   past drives    sim\   the simulated world and car
  program\               the driving program of the real car; a newer version can take its place
  maps\                  real, practice and mine (your own)
Made by the program itself: results.json, drives.json, maps\mine, trouble.txt (only if something went wrong).