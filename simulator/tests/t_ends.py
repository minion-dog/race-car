"""The ends: CHANGE and OTHER MAP on the result page, the X of the window in the middle of a drive and of a film, five starts, and the start by the .bat file. t_ends.py"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from win import *

OUT, checks = HERE / "tests" / "out" / "ends", []


def check(name, good):
    checks.append((name, bool(good)))
    print("%-60s %s" % (name, "good" if good else "BAD"), flush=True)


def result_is_there(img):
    """The yellow button AGAIN of the result page"""
    b, g, r = img[605, 345].astype(int)
    return r > 200 and g > 170 and b < 110


def race_as_visitor(v):
    """From the page with the choice to the result: 60 s at 4x, the car stands or goes a little"""
    v.click(378, 298, 0.3)
    v.click(268, 502, 3.6)
    v.press("4", 0.1)
    v.hold(up=True)
    time.sleep(0.5)
    v.hold(up=False)
    t = time.time()
    while time.time() - t < 70 * SLOW:
        time.sleep(0.7)
        if result_is_there(v.photo("result")):
            return time.time() - t
    return None


v = Visitor("start", out=OUT)
time.sleep(0.8)
v.press("1", 0.8)
v.click(890, 220, 1.5)
for _ in range(20):                                             # a busy laptop may still show the page "the road is being built": wait for the yellow button
    choice = v.photo("choice")
    if np.abs(choice[470:480, 100:400].reshape(-1, 3).mean(0) - (40, 215, 255)).max() < 25:
        break
    time.sleep(0.5)
t = race_as_visitor(v)
check("a race of a visitor ends with the result (%.0f s)" % (t or -1), t)
v.click(640, 592, 1.2)
now = v.photo("after_change")
check("CHANGE goes to the choice", np.abs(now[100:600, 30:500].astype(int) - choice[100:600, 30:500]).mean() < 25)
t = race_as_visitor(v)
check("a second race ends too (%.0f s)" % (t or -1), t)
v.click(850, 592, 1.2)
v.photo("after_other_map")
check("OTHER MAP: no process is left", len(v.programs()) == 0)
v.press(ENTER, 1.2)                                                  # the map of before is still chosen
v.click(158, 298, 0.3)
v.click(268, 502, 6.0)
v.photo("before_x")
n = len(v.programs())
t = time.time()
said, left = v.quit()
check("the X in the middle of a drive: ends (%d processes before, %d after, %.1f s, code %s)" % (n, len(left), time.time() - t, v.p.returncode), n == 2 and not left and v.p.returncode == 0 and not said)

v = Visitor("start", out=OUT)
v.press("2", 1.5)
v.click(180, 260, 1.5)
v.photo("film_before_x")
said, left = v.quit()
check("the X in the middle of a film (code %s) %s" % (v.p.returncode, said[-300:]), not left and v.p.returncode == 0 and not said)

came = []
for _ in range(5):
    v = Visitor("start", out=OUT)
    came.append(v.came)
    time.sleep(0.4)
    said, left = v.quit()
    if left or said or v.p.returncode:
        print("start", said, left, v.p.returncode)
check("five starts: window after %s s" % " ".join("%.2f" % c for c in came), max(came) < 3)

t = time.time()
p = subprocess.Popen(["cmd", "/c", str(HERE / "Race Simulator.bat")], cwd="C:\\", stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
w = W.wait_window("Race Simulator", 30)
came = time.time() - t
check("Race Simulator.bat: window after %.2f s" % came, w and came < 3)
time.sleep(1.0)
W.photo(w, OUT / "bat.png")
W.press_x(w)
try:
    said = p.communicate(timeout=10)[0].decode(errors="replace")
except subprocess.TimeoutExpired:
    p.kill()
    said = "DID NOT END"
check("the .bat ends with code %s and says nothing: %r" % (p.returncode, said[-200:]), p.returncode == 0 and not said.strip())
print("%d of %d good; BAD: %s" % (sum(g for _, g in checks), len(checks), [n for n, g in checks if not g]))
