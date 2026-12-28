"""The camera of the real car, under the names that detection.py knows from the simulator. The numbers and the calculation are those of the race program (lane.py)"""
from types import SimpleNamespace

import lane

sim = SimpleNamespace(LENS=tuple(lane.LENS[:7]), AHEAD=lane.AHEAD, floor=lambda u, v, q: lane.floor(u, v, (*q, 0.0)))