"""The race program with outlines and names in its window: other cars, things on the road, traffic signs, the colour of a traffic light (names.py).

Not one line of the race program is changed for this, and nothing here steers the car. The driver only tells the window where the things stand that it sees anyway; the signs are read
in the window's own process, beside the drawing, always in the newest picture. When names.py fails, the window goes on without names."""
import ctypes
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(q) for q in (HERE, HERE.parent / "signs", HERE.parent / "race_car") if q.exists()]      # all in one folder, or beside it as in the repository

try:
    import look  # noqa: E402
except ImportError:
    sys.exit("The names need a race program with the racing-game look (look.py): Race Car 22 or newer, in the same folder or in race_car beside this one.")
import race_car  # noqa: E402
from race_driver import RaceDriver  # noqa: E402


def packed(things):
    """Things as one word without spaces, for the window and for drive.csv: left,top,right,low,ahead,speed;..."""
    out = []
    for z in things or ():
        try:
            out.append(",".join("%.1f" % float(v) for v in (*z["box"], z.get("ahead") or 0.0, z.get("speed") or 0.0)))
        except (KeyError, TypeError, ValueError):
            pass
    return ";".join(out)


def unpacked(word):
    rows = [[float(v) for v in q.split(",")] for q in word.split(";") if q] if isinstance(word, str) else []
    return [dict(box=q[:4], ahead=q[4], speed=q[5]) for q in rows if len(q) == 6]


class Tells(RaceDriver):
    """The same driver. It says in its facts for the screen which things it sees"""

    @property
    def info(self):
        out = super().info
        things = packed(self.things)
        return dict(out or {}, things=things) if things else out


class Named(look.Look):
    """The racing-game window with names"""

    def __init__(self):
        self.names, self.new, self.bell = None, None, threading.Event()      # before the first drawing, which the plain look does right here
        super().__init__()
        try:
            from lane import LENS
            from names import Names
            self.names = Names(LENS)
            threading.Thread(target=self.reads, daemon=True).start()
        except Exception as e:
            self.no_names(e)

    def no_names(self, e):
        self.names = None
        print("No names in the window (%s: %s). The race goes on." % (type(e).__name__, e), flush=True)

    def warns(self, live):
        """The big WARNING is in the picture now: nothing may lie on it"""
        text, after = look.WARN.get(self.trouble[0], ("", 0.0))
        return bool(text) and live["kind"] == "drive" and after <= live["now"] - self.trouble[1] < after + look.PLATE_S

    def reads(self):
        ctypes.windll.kernel32.SetThreadPriority(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentThread()), -1)      # below the window and the driver
        while self.names is not None:
            self.bell.wait()
            self.bell.clear()
            if self.new is not None:
                try:
                    self.names.see(*self.new)
                except Exception as e:
                    self.no_names(e)
            time.sleep(0.03)

    def draw(self, img, head, color, second, third="", marks=(), road=None, live=None, **more):      # the same words in the same order as in look.py
        out = super().draw(img, head, color, second, third, marks, road, live, **more)
        if self.names is not None and live is not None and img is not None:
            try:
                self.new = img, unpacked((live.get("info") or {}).get("things")), time.perf_counter()      # img is not changed by anybody
                self.bell.set()
                if road and road[3]:                                 # it knows the board: only what it has to obey or to pass
                    self.names.shown = [q for q in self.names.shown if q["words"] != "OBJECT"]
                if not self.warns(live):
                    self.names.draw(out)
            except Exception as e:
                self.no_names(e)
        return out


# Windows starts every process of the program anew and reads this file again there, so this happens in all of them
race_car.RaceDriver, look.Look = Tells, Named
race_car.TITLE += " with names"

if __name__ == "__main__":
    mp.freeze_support()
    try:
        race_car.main()
    except Exception:                                                # as in race_car.py: a mistake in the window must not leave the car driving
        for p in mp.active_children():
            p.terminate()
        race_car.stop_car()
        raise