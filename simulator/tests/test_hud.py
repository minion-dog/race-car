"""The instruments must never fail, whatever they get.   test_hud.py <folder of the program>
Every strange value alone, then 4000 pictures with random mixtures. Counts: exceptions that came out, mistakes inside (Hud.mistake), wrong size, changed input."""
import copy
import math
import random
import site
import sys
import time

site.addsitedir(site.getusersitepackages())
sys.path.insert(0, sys.argv[1])
import cv2
import numpy as np

import hud

nan, inf = float("nan"), float("inf")
ring = np.stack([80 * np.cos(np.linspace(0, 6.2, 200)), 60 * np.sin(np.linspace(0, 6.2, 200))], 1)
good = dict(word="RACE", note="SPACE = stop", v=40.0, v_max=95, throttle=0.4, steer=-0.3, gear="4 of 6", laps=2.4, last=7.9, best=7.6, time=20.0, left=40.0, car=(80.0, 0.0, 1.57), mid=ring, edges=[ring * 1.06, ring * 0.94], plan=ring[:40], trail=ring[100:], closed=True,
            start=(0.0, 60.0, 3.14), warning=None, flag=True, lift=0)
broken = ring.copy()
broken[50:60] = nan
broken[70] = inf
odd = [None, nan, inf, -inf, 0, -1, 1, -22.0, 1e12, -1e300, 10 ** 400, True, "", "abc", "7.5", "X" * 400, "שלום", "a\nb\tc", b"bytes", [], (), {}, set(), [None], [nan], (nan, nan, nan), (1, 2), (1, 2, 3), (1e9, 1e9, 1e9), (inf, 0, 0), (1, 2, "x"), object(), 1j,
       np.float32(3.5), np.array(4.0), np.array([]), np.zeros((0, 2)), np.zeros((1, 2)), np.zeros((2, 2)), np.zeros((3, 1)), np.zeros((5, 3)), np.zeros((500, 2)), np.full((50, 2), nan), broken, ring.tolist(), ring.astype(np.float32), ring * 1e9, ring.astype(int), np.array([[1, 2], [3, None]], object), ring[::-1],
       [ring], [ring, None], [None, None], [ring, broken, ring * 2], np.stack([ring, ring * 0.9]), [np.zeros((0, 2)), np.zeros((1, 2))], [[1, 2], [3]], np.array(["a", "b"]), cv2, lambda: 0, {"a": 1}, range(5), "12"]
pictures = [np.full((360, 640, 3), 90, np.uint8), np.full((720, 1280, 3), 200, np.uint8), None, np.zeros((0, 0, 3), np.uint8), np.zeros((1, 1, 3), np.uint8), np.zeros((480, 640), np.uint8), np.zeros((100, 77, 4), np.uint8), "no picture", np.zeros((2000, 3000, 3), np.uint8), np.zeros((360, 640, 3)), np.zeros((50, 50, 1), np.uint8), np.zeros((5, 5, 7), np.uint8)]

clock = [0.0]
h = hud.Hud(now=lambda: clock[0])
bad, n, t0 = {}, 0, time.perf_counter()


def one(pic, i, what):
    global n
    n += 1
    clock[0] += random.choice((0.0, 0.016, 0.033, 0.2, 5.0, -3.0))
    keep = pic.copy() if isinstance(pic, np.ndarray) and n % 20 == 0 else None
    try:
        out = h.draw(pic, i)
    except Exception as e:
        bad.setdefault("CAME OUT " + type(e).__name__ + " " + str(e)[:100], []).append(what)
        return
    if not isinstance(out, np.ndarray) or out.shape != (720, 1280, 3) or out.dtype != np.uint8:
        bad.setdefault("WRONG PICTURE", []).append(what)
    if keep is not None and not np.array_equal(keep, pic):
        bad.setdefault("INPUT CHANGED", []).append(what)
    if h.mistake:
        bad.setdefault("INSIDE " + h.mistake[:160], []).append(what)
        h.mistake = None


for key in good:
    for k, x in enumerate(odd):
        one(pictures[0], dict(good, **{key: x}), (key, k))
        one(pictures[0], {key: x}, (key, k, "alone"))
        if key != "warning":
            one(pictures[1], dict(good, warning="NO LINE", **{key: x}), (key, k, "with warning"))
    i = dict(good)
    del i[key]
    one(pictures[0], i, (key, "missing"))
for k, pic in enumerate(pictures):
    for i in (good, {}, None):
        one(pic, i, ("picture", k))
random.seed(1)
for k in range(4000):
    i = {key: random.choice(odd) if random.random() < 0.35 else x for key, x in good.items() if random.random() < 0.85}
    one(random.choice(pictures[:2]), i, ("mixture", k))
# a car that stands exactly on the start, start right in front, behind, at every angle
for a in np.linspace(-math.pi, math.pi, 73):
    for d in (0, 1e-9, 3, 20, 44, 46, 90, 149, 151, 1000):
        one(pictures[0], dict(good, car=(5, 5, a), start=(5 + d, 5, 0), mid=None, edges=None, closed=False), ("start", a, d))
print("%d pictures in %.1f s: %s" % (n, time.perf_counter() - t0, "NOTHING FAILED" if not bad else ""))
for k, w in bad.items():
    print(len(w), "x", k, w[:4])
