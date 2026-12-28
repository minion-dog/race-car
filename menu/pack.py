"""Puts the extras together with a race program into one folder: python pack.py <folder of the race car, 22 or newer> <new folder>
Nothing in the race car's folder is changed. An existing folder is not touched."""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = "signs", "names", "dark", "manual_car", "hand_steering", "qr_bridges", "menu"


def pack(car, new):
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
        shutil.copytree(HERE.parent / part, new / part, ignore=shutil.ignore_patterns("__pycache__", "Drives", "settings.json", ".gitignore", "test_*"))
    shutil.move(new / "menu" / "Race Car Extras.bat", new / "Race Car Extras.bat")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        pack(*sys.argv[1:])
    except (OSError, ValueError) as e:
        sys.exit("NOTHING WAS PACKED: %s" % e)
    print("Done: " + sys.argv[2])