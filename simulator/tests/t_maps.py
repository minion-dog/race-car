"""Only the practice maps are in the repository. Every page that shows maps must work without the real boards, and every practice map can be read. t_maps.py"""
import site
import sys
from pathlib import Path

site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from win import *

sys.path.insert(0, str(HERE))
import boards

checks = []


def check(name, good):
    checks.append((name, bool(good)))
    print("%-60s %s" % (name, "good" if good else "BAD"), flush=True)


maps = boards.all_maps()
check("28 practice maps in the list (%d)" % sum(m.group == "practice" for m in maps), sum(m.group == "practice" for m in maps) == 28)
for m in maps:
    b = m.board()
    check("%s: a closed road with dashes" % m.name, len(b.mid) > 50 and len(b.dash) > 5 and np.isfinite(b.mid).all() and np.hypot(*(b.mid[0] - b.mid[-1])) < 3)
v = Visitor("start", out=HERE / "tests" / "out" / "maps")
time.sleep(1.0)
seen = [v.photo("start")]
for key, name in (("1", "maps"), (ENTER, "choice"), (ENTER, "count")):
    v.press(key, 2.0)
    seen.append(v.photo(name))
    check("page %s comes" % name, v.alive() and np.abs(seen[-1].astype(int) - seen[-2]).mean() > 5)
time.sleep(5)
check("it drives", v.alive() and np.abs(v.photo("drive").astype(int) - seen[-1]).mean() > 3)
said, left = v.quit()
check("the X ends everything: %r" % said[-200:], not left and not said and v.p.returncode == 0)
check("nothing in trouble.txt", not (HERE / "trouble.txt").exists())
print("%d of %d good; BAD: %s" % (sum(g for _, g in checks), len(checks), [n for n, g in checks if not g]))
sys.exit(not all(g for _, g in checks))