"""The worlds a map can stand in: the same room with another floor, other walls and other light.

Colours are light (red, green, blue; 1 = white). The first world is the lab as it always was.
air: colour of the light in the room; sun: how strong its three colours are; out: what is seen through the windows;
wall, how: paint of the walls and how much of it covers; band, line: the broad and the thin stripe on the walls;
floor: 0 stone tiles, 1 wooden boards with the lines of a sports hall, 2 big squares in two colours; a, b: its colours"""

WORLDS = [
    dict(name="LAB", air=(1, 1, 1), sun=(1, 1, 1), out=(1, 1, 1), bright=1.0, wall=(1, 1, 1), how=0.0, band=(1, 1, 1), line=(1, 1, 1), floor=0, a=(0.33, 0.32, 0.30), b=(0.33, 0.32, 0.30)),
    dict(name="SPORTS HALL", air=(1.08, 1.0, 0.90), sun=(1.1, 1.05, 0.95), out=(1, 1, 1), bright=1.0, wall=(0.030, 0.150, 0.480), how=0.92, band=(0.95, 0.58, 0.03), line=(0.85, 0.85, 0.82), floor=1, a=(0.50, 0.27, 0.105), b=(0.04, 0.20, 0.60)),
    dict(name="GARAGE", air=(0.95, 1.0, 1.06), sun=(0.95, 1.0, 1.05), out=(1, 1, 1), bright=1.0, wall=(0.62, 0.64, 0.66), how=0.92, band=(0.62, 0.025, 0.020), line=(0.03, 0.03, 0.035), floor=2, a=(0.060, 0.064, 0.072), b=(0.50, 0.030, 0.022)),
    dict(name="SUNSET", air=(0.86, 0.66, 0.50), sun=(1.45, 0.86, 0.42), out=(1.25, 0.62, 0.26), bright=1.05, wall=(0.050, 0.260, 0.250), how=0.90, band=(0.90, 0.30, 0.03), line=(0.90, 0.70, 0.35), floor=1, a=(0.30, 0.130, 0.050), b=(0.75, 0.70, 0.60)),
    dict(name="NIGHT", air=(0.42, 0.54, 0.80), sun=(0.24, 0.40, 0.80), out=(0.012, 0.030, 0.085), bright=1.30, wall=(0.060, 0.120, 0.300), how=0.90, band=(0.92, 0.55, 0.03), line=(0.80, 0.80, 0.80), floor=2, a=(0.090, 0.110, 0.150), b=(0.030, 0.120, 0.420)),
]