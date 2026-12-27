"""Broken, half-written and strange drives: nothing may fail, the pages must still say something sensible.   t_broken.py [folder with the program]"""
import site; site.addsitedir(site.getusersitepackages())
import json, random, shutil, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent)); sys.dont_write_bytecode = True
import cv2
import numpy as np
import library, play_page, replays_page, ui
OUT = HERE / "broken"; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir()
SRC = Path(next(f for f in library.find() if "20261227_032849" in f)); GOOD = Path(next(f for f in library.find() if "20261227_014817" in f))
csv, film = (GOOD / "drive.csv").read_bytes(), (GOOD / "original.mp4").read_bytes()
head, lines = csv.split(b"\n", 1)[0], csv.split(b"\n")
bad = []


class App:
    at = (700, 300)
    def go(self, name, **what): self.gone = name


def case(name, program="Race_Car_12", folder="Drive_20261227_0101%02d", **files):
    """A drive with these files; every page has to manage"""
    case.n = getattr(case, "n", -1) + 1
    d = OUT / ("p%02d" % case.n) / program / "Drives" / (folder % case.n if "%" in folder else folder)
    d.mkdir(parents=True)
    for f, data in files.items(): (d / f.replace("_", ".")).write_bytes(data)
    try:
        t = time.perf_counter(); a = library.Drive(str(d)).about(); json.dumps(a, allow_nan=False)
        p = play_page.Page(App(), drive=str(d), order=[str(d)]); shots = [p.draw()]
        ms = 1e3 * (time.perf_counter() - t)
        for s in (0.5, 0.0, 1.0): p.jump(p.end * s); shots.append(p.draw())
        for k in (ui.SPACE, ui.LEFT, ui.RIGHT, ui.UP, ui.DOWN, ui.ENTER, ui.BACKSPACE, -5, 300): p.key(k); p.draw()
        for x in (32, 88, 134, 184, 234, 280, 500, 1120, 1248, 518, 762):
            for e in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP): p.mouse(e, x, 696 if x not in (518, 762) else 479, 1)
            App.at = (x, 696); p.draw()
        App.at = (700, 300); p.close()
        cv2.imwrite(str(OUT / ("%02d_%s.png" % (case.n, name.replace(" ", "_")))), shots[1 if a["pictures"] else 3])
        library.places = lambda: [d.parent.parent.parent]; library.KEEP = OUT / "keep.json"; library.KEEP.unlink(missing_ok=True); library._shelf = None; replays_page.kept.update(best=False, scroll=0.0)
        q = replays_page.Page(App()); q.draw()
        while q.shelf.busy: time.sleep(0.01)
        for _ in range(3): img = q.draw(); time.sleep(0.02)
        q.key(ui.SPACE); q.draw(); q.key(ui.DOWN); q.draw(); q.key(ui.ENTER); q.close()
        print("%-34s %4d pictures  film %3s  %-8s laps %-5s  %4.0f ms" % (name, a["pictures"], "yes" if a["film"] else "no", a["kind"], round(a.get("laps", 0), 2), ms), flush=True)
    except Exception:
        bad.append(name); print("BAD  %s\n%s" % (name, traceback.format_exc()), flush=True)


half = csv[:len(csv) // 2 - 7]
rows = [q.split(b",") for q in lines if q.strip()]
k = {c.decode().strip(): n for n, c in enumerate(rows[0])}
def table(change): return b"\n".join([b",".join(rows[0])] + [b",".join(change(n, list(r))) for n, r in enumerate(rows[1:])])
def put(**what):
    def f(n, r):
        for c, v in what.items(): r[k[c]] = v(n, r[k[c]]) if callable(v) else v
        return r
    return table(f)
case("whole", drive_csv=csv, original_mp4=film)
case("table cut in a line", drive_csv=half, original_mp4=film)
case("film shorter than table", drive_csv=csv, original_mp4=(SRC / "original.mp4").read_bytes())
case("table shorter than film", drive_csv=b"\n".join(lines[:60]), original_mp4=film)
case("film cut (no end)", drive_csv=csv, original_mp4=film[:len(film) // 2])
case("film empty", drive_csv=csv, original_mp4=b"")
case("no film", drive_csv=csv)
case("only overlay", overlay_mp4=film)
case("overlay and broken table", drive_csv=bytes(random.Random(1).randrange(256) for _ in range(20000)), overlay_mp4=film)
case("no table", original_mp4=film)
case("table empty", drive_csv=b"", original_mp4=film)
case("table only head", drive_csv=head + b"\n", original_mp4=film)
case("one line", drive_csv=b"\n".join(lines[:2]) + b"\n", original_mp4=film)
case("two lines", drive_csv=b"\n".join(lines[:3]) + b"\n", original_mp4=film)
case("empty folder")
case("zeros in the table", drive_csv=csv[:9000] + b"\0" * 3000, original_mp4=film)
case("Hebrew and spaces", program="\u05de\u05db\u05d5\u05e0\u05d9\u05ea \u05de\u05e8\u05d5\u05e5 5", drive_csv=csv, original_mp4=film)
case("strange folder name", folder="Drive_test", drive_csv=csv, original_mp4=film)
case("strange date", folder="Drive_20269999_999999", drive_csv=csv, original_mp4=film)
case("no x y", drive_csv=put(x=b"", y=b"", heading=b""), original_mp4=film)
case("x y are words", drive_csv=put(x=b"inf", y=b"-inf", heading=b"nan"), original_mp4=film)
case("huge numbers", drive_csv=put(x=b"1e300", v=b"1e200", along=b"-1e99", laps=b"0.5", steer_byte=b"99999"), original_mp4=film)
case("time stands still", drive_csv=put(time=b"5.0"), original_mp4=film)
case("time goes back", drive_csv=put(time=lambda n, v: b"%.3f" % (200 - n * 0.04)), original_mp4=film)
case("time is empty", drive_csv=put(time=b""), original_mp4=film)
case("many laps", drive_csv=put(laps=lambda n, v: b"%d" % (n * 40)), original_mp4=film)
case("laps nan", drive_csv=put(laps=b"nan"), original_mp4=film)
case("line far away in time", drive_csv=put(time=lambda n, v: b"%.3f" % (n * 0.04 + (90000 if n > 200 else 0))), original_mp4=film)
print("---- the list")
def page(name, places, keep=None):
    try:
        library.places = lambda: places; library.KEEP = OUT / "keep.json"; library.KEEP.unlink(missing_ok=True); library._shelf = None; replays_page.kept.update(best=False, scroll=0.0)
        if keep is not None: library.KEEP.write_bytes(keep)
        if keep == b"DIR": library.KEEP.unlink(); library.KEEP = OUT / "not there" / "keep.json"
        q = replays_page.Page(App()); q.draw()
        while q.shelf.busy: time.sleep(0.01)
        for key in (ui.DOWN, ui.UP, ui.LEFT, ui.RIGHT, ui.SPACE, ui.DOWN, ui.SPACE): q.key(key); q.draw()
        q.mouse(cv2.EVENT_MOUSEWHEEL, 0, 0, -120 << 16); q.mouse(cv2.EVENT_LBUTTONDOWN, 1268, 400, 1); q.mouse(cv2.EVENT_MOUSEMOVE, 1268, 700, 1); q.mouse(cv2.EVENT_LBUTTONUP, 1268, 700, 0); q.mouse(cv2.EVENT_MOUSEMOVE, 300, 300, 0)
        for _ in range(60): img = q.draw(); time.sleep(0.01)
        cv2.imwrite(str(OUT / ("list_%s.png" % name.replace(" ", "_"))), img); n = len(q.places); q.close()
        p = play_page.Page(App()); img = p.draw(); cv2.imwrite(str(OUT / ("newest_%s.png" % name.replace(" ", "_"))), img)
        for key in (ui.SPACE, ui.LEFT, ui.RIGHT, ui.UP, ui.DOWN, ui.ENTER, ui.BACKSPACE): p.key(key); p.draw()
        p.close(); print("%-34s %d drives in the list" % (name, n), flush=True)
    except Exception:
        bad.append(name); print("BAD  %s\n%s" % (name, traceback.format_exc()), flush=True)
page("no drives at all", [OUT / "nothing here"])
page("all broken ones", [OUT / ("p%02d" % n) for n in range(case.n + 1)])
page("keep is rubbish", [OUT / "p00"], b"\xff\xfe{]rubbish")
page("keep is cut", [OUT / "p00"], b'{"format": %d, "about": {"a": ' % library.FORMAT)
page("keep is a list", [OUT / "p00"], b"[1, 2]")
page("keep without marks", [OUT / "p00"], b'{"format": %d, "about": {}}' % library.FORMAT)
page("nothing may be written", [OUT / "p00"], b"DIR")
print("RESULT:", "GOOD, nothing failed" if not bad else "BAD: %s" % bad)
