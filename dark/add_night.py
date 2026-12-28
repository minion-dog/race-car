"""Puts the night eyes into a COPY of the race program, as an option. Started with its usual start file, the program does exactly what it did before.

    python add_night.py <folder with race_car.py>

It adds six lines to race_car.py, puts night.py beside it and writes a second start file, "... night.bat". Only that one switches the night eyes on.
It changes nothing when one of the places is not found: then race_car.py is a version that this file does not know."""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AFTER = (                                                       # (this line of race_car.py, what comes after it)
    ("from core import serve  # noqa: E402\n",
     "from night import Night  # noqa: E402\n"),
    ("    brain, lock, todo, log = RaceDriver(auto=True, core=core), threading.Lock(), queue.SimpleQueue(), deque()\n",
     "    night = Night() if os.environ.get(\"RACE_NIGHT\") else None          # only the night start file sets this: a dark picture is made readable first\n"),
    ("                    old = \"\" if IS_FILE else wifi.words()\n",
     "                    hint = \"NIGHT EYES ARE ON.   \" + hint if info.get(\"night\") else hint\n"),
    ("                what, color = WORDS.get(word, (word, YELLOW))\n",
     "                what += \", NIGHT EYES\" if info.get(\"night\") else \"\"\n"),
)
LOOK = "        (brain.see if driving else brain.wait)(img, t, last)\n"
NEW_LOOK = ("        (brain.see if driving else brain.wait)(night.lift(img) if night else img, t, last)      # by day lift() gives back img itself\n"
            "        if night:\n"
            "            slip[\"night\"] = int(night.on)\n")
START = """@echo off
rem The race program with night eyes. In normal light it drives exactly like "%s". TESTED ONLY WITH DARKENED PICTURES, NOT WITH THE CAR IN THE DARK.
set "RACE_NIGHT=1"
call "%%~dp0%s" %%*
"""


def add(folder):
    """Returns the name of the new start file"""
    folder = Path(folder)
    file = folder / "race_car.py"
    raw = file.read_bytes().decode("utf-8")
    words = raw.replace("\r\n", "\n")
    if "from night import Night" in words:
        raise ValueError("the night eyes are already in " + str(file))
    for old in (*(q for q, _ in AFTER), LOOK):
        if words.count(old) != 1:
            raise ValueError("race_car.py is another version, this place is not in it exactly once: " + old.strip())
    usual = [q.name for q in folder.glob("*.bat") if re.fullmatch(r"Race Car \d+\.bat", q.name)]         # not the ones of other options
    if len(usual) != 1:
        raise ValueError("there must be exactly one usual start file, like Race Car 17.bat, in " + str(folder))
    for old, new in AFTER:
        words = words.replace(old, old + new)
    words = words.replace(LOOK, NEW_LOOK)
    file.write_bytes((words.replace("\n", "\r\n") if "\r\n" in raw else words).encode("utf-8"))
    shutil.copyfile(HERE / "night.py", folder / "night.py")
    start = folder / usual[0].replace(".bat", " night.bat")
    start.write_bytes((START % (usual[0], usual[0])).replace("\n", "\r\n").encode("ascii"))
    return start.name


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        print("Done. Start it with: " + add(sys.argv[1]))
    except (OSError, ValueError) as e:
        sys.exit("NOTHING WAS CHANGED: %s" % e)
