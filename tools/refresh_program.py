"""Copies the newest program files into race_car/ from the folder where the program is being developed.

Run:  python tools/refresh_program.py <folder with race_car.py>              only copies
      python tools/refresh_program.py <folder with race_car.py> test         copies and then runs all tests, with a new report in docs/test-reports

Takes race_car.py, every file of ours that it imports (directly or through another file) and its starters: "<TITLE>.bat", and those that switch on something more, for example "<TITLE> new look.bat". And foresee.npz, the network that foresee.py loads.
TITLE is the name of the program with its version. It is written in race_car.py and nowhere else.
Nothing else is taken, so no map and no recorded drive can slip into the project (requirement R1).
A program file or a starter that is not used any more is removed from race_car/.
"""

import ast
import shutil
import subprocess
import sys
from pathlib import Path

# =====================================================================
# CONSTANTS
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "race_car"
FIRST_FILE = "race_car"             # the file that the starter runs; everything else is found through its imports

# =====================================================================
# PUBLIC
# =====================================================================


def own_modules(source: Path) -> dict[str, str]:
    """Finds all files of the program.

    source: the folder where the program is developed.
    Returns {module name: text of the file}, beginning with race_car.
    Raises SyntaxError when a file is not valid Python, for example because somebody is just editing it.
    """
    found: dict[str, str] = {}
    waiting = [FIRST_FILE]
    while waiting:
        name = waiting.pop()
        if name in found or not (source / f"{name}.py").exists():
            continue
        found[name] = (source / f"{name}.py").read_text(encoding="utf-8")
        waiting += imported_names(found[name])
    return found


def title_of(text: str) -> str:
    """Returns the name of the program with its version: the value of TITLE in the text of race_car.py. Raises ValueError when there is none."""
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign):
            names, values = [q.elts if isinstance(q, ast.Tuple) else [q] for q in (node.targets[0], node.value)]
            for name, value in zip(names, values):
                if isinstance(name, ast.Name) and name.id == "TITLE":
                    return ast.literal_eval(value)
    raise ValueError(f"there is no TITLE in {FIRST_FILE}.py")


def refresh(source: Path, target: Path) -> list[str]:
    """Copies the program and removes what is left of an older version.

    Returns one line for every file: what happened to it.
    Raises FileNotFoundError when race_car.py or its starter is missing.
    """
    modules = own_modules(source)
    if FIRST_FILE not in modules:
        raise FileNotFoundError(f"there is no {FIRST_FILE}.py in {source}")
    title = title_of(modules[FIRST_FILE])
    if not (source / f"{title}.bat").exists():
        raise FileNotFoundError(f"there is no {title}.bat in {source}: the starter must have the name that TITLE has in {FIRST_FILE}.py")
    names = [f"{name}.py" for name in modules] + [f"{title}.bat"] + [q.name for q in source.glob(f"{title} *.bat")] + [q.name for q in source.glob("*.npz")]
    target.mkdir(exist_ok=True)
    lines = []
    for name in names:
        old = (target / name).read_bytes() if (target / name).exists() else None
        shutil.copyfile(source / name, target / name)
        new = (target / name).read_bytes()
        lines.append(f"{name}: {'new' if old is None else 'same' if old == new else 'changed'}")
    for file in [*target.glob("*.py"), *target.glob("*.bat")]:
        if file.name not in names:
            file.unlink()
            lines.append(f"{file.name}: removed, the program does not use it")
    return lines


# =====================================================================
# HELPERS
# =====================================================================


def imported_names(text: str) -> list[str]:
    """Returns the names of all modules that a Python text imports."""
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [q.name.split(".")[0] for q in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module.split(".")[0])
    return names


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["test"]):
        sys.exit(__doc__)
    print("\n".join(refresh(Path(sys.argv[1]), PROGRAM)), flush=True)
    if sys.argv[2:]:
        sys.exit(subprocess.run([sys.executable, "-B", str(ROOT / "tools" / "test_report.py")], cwd=ROOT, check=False).returncode)
