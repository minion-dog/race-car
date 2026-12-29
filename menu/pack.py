"""Puts the extras together with a race program into one folder: python pack.py <folder of the race car, 22 or newer> <new folder> [folder of the simulator]
With the simulator it is one program: its opening page leads to the extras, the maps, the past drives, the Virtual Car and the music. Real boards, drives and own music are left out.
Nothing in the race car's folder is changed. An existing folder is not touched."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAVE = "__pycache__", "tests", "My Music", "songs", "Drives", "drives.json", "results.json", "options.json", "trouble.txt", "last_start.txt", ".gitignore"
PARTS = "signs", "names", "dark", "manual_car", "hand_steering", "qr_bridges", "overlay", "menu"
VIRTUAL = dict(sim=("*.py", "maps/long.npz", "maps/pink.npz", "maps/white1.npz"), phone=("phone.py",), web=("style.css", "hands.js", "hud.js"))      # what the Virtual Car needs from its neighbours
ROOMS = "dark/tests/dark_room.py", "qr_bridges/tests/world.py"      # and the dark and the cards of its cameras: in the repo they lie with the tests, which stay at home


def pack(car, new, sim=None):
    car, new = Path(car), Path(new)
    missing = [q for q in ("race_car.py", "race_driver.py", "look.py", "other.py") if not (car / q).exists()]
    if missing:
        raise ValueError("not a race car that the extras know, these files are missing: " + ", ".join(missing))
    if new.exists():
        raise ValueError("%s exists already" % new)
    (new / "race_car").mkdir(parents=True)
    for q in car.iterdir():
        if q.is_file() and q.suffix in (".py", ".npz"):
            shutil.copyfile(q, new / "race_car" / q.name)
    for part in PARTS:
        shutil.copytree(HERE.parent / part, new / part, ignore=shutil.ignore_patterns("__pycache__", "tests", "Drives", "settings.json", ".gitignore", "test_*"))
    bat = new / "menu" / "Race Car Extras.bat"
    if sim is None:
        shutil.move(bat, new / bat.name)
        return
    shutil.copytree(sim, new / "simulator", ignore=lambda d, names: [q for q in names if q in LEAVE or q.endswith((".new", ".mp4", ".bat")) or Path(d).name == "maps" and q in ("real", "mine")])
    shutil.copytree(HERE.parent / "virtual_car", new / "virtual_car", ignore=shutil.ignore_patterns("__pycache__", "tests", "logs", "drives", "results.csv", "last_run.txt", ".gitignore"))
    for folder, files in VIRTUAL.items():
        for q in (q for kind in files for q in (HERE.parent / folder).glob(kind)):
            to = new / q.relative_to(HERE.parent)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(q, to)
    for q in ROOMS:
        shutil.copyfile(HERE.parent / q, new / "virtual_car" / Path(q).name)
    words = bat.read_bytes().decode("utf-8").replace("menu\\settings.py", "simulator\\quiet.py").replace("title Race Car Extras", "title Race Car")
    words = words[:words.rindex("echo.")] + "if errorlevel 1 pause\r\n"         # quiet.py: from here on the black window is gone
    (new / "START Race Car.bat").write_bytes(words.encode("utf-8"))
    bat.unlink()


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    try:
        pack(*sys.argv[1:])
    except (OSError, ValueError) as e:
        sys.exit("NOTHING WAS PACKED: %s" % e)
    print("Done: " + sys.argv[2])