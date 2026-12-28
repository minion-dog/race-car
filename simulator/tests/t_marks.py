"""How many marks of trouble every past drive gets, and whether every drive can still be read: t_marks.py"""
import site
import sys
import time
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

import library

rows, bad, t = [], 0, time.time()
for f in library.find():
    try:
        d = library.Drive(f)
    except Exception as e:
        bad += 1
        print("BAD", f, e)
        continue
    if d.n > 1:
        gaps = int((np.diff(d.t) > 0.4).sum())
        rows.append((len(d.marks), len(d.troubles), sum(q[2] == "LOST" for q in d.marks) - sum(q[2] == "LOST" for q in d.troubles), len(d.jumps), gaps, d.t[-1], d.kind, Path(f).parent.parent.name + " " + Path(f).name))
print("%d drives with a table, %d cannot be read, %.1f s" % (len(rows), bad, time.time() - t))
print("marks / troubles / lost besides / jumps / no picture for 0.4 s / seconds")
for q in sorted(rows, reverse=True)[:14] + [q for q in rows if "Race_Car_12" in q[-1]]:
    print("%4d %4d %4d %4d %4d %6.0f  %-8s %s" % q)
print("middle: %.0f marks" % np.median([q[0] for q in rows]))
