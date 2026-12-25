"""Do the tests find mistakes? Puts typical bugs into a copy of the program, one at a time, and runs the tests that should find them.

Run:  python tools/planted_bugs.py            all bugs, about 5 minutes
      python tools/planted_bugs.py 2 5        only bug 2 and bug 5

The program in race_car/ is never changed: every bug goes into a copy in a temporary folder. A bug counts as caught only when the test
that is written next to it fails. The same tests run first without any bug: a test that is red there finds nothing.
At the end comes a table for docs/TESTING.md. The exit code is 1 when a bug was not caught or could not be planted.
"""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

# =====================================================================
# CONSTANTS
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("race_car", "sim", "tests")                                # what the tests need
LONGEST_S = 400                     # no test file needs longer than this


class Bug(NamedTuple):
    """One typical mistake."""

    name: str
    file: str                       # the program file that gets it
    changes: list[tuple[str, str]]  # (right text, wrong text)
    tests: str                      # the test file that runs
    finder: str                     # the test in it that must fail


BUGS = [
    Bug("The checksum forgets one byte", "race_car.py",
        [("p[9], p[10] = steer, gas\n        p[14] = p[9] ^ p[10] ^ p[11]", "p[9], p[10] = steer, gas\n        p[14] = p[9] ^ p[10]")],
        "test_link.py", "TC-LNK-2"),
    Bug("Left and right are swapped", "race_driver.py",
        [("np.interp(-cmd, -BEND, WHEEL)", "np.interp(cmd, -BEND, WHEEL)")],
        "test_driver.py", "TC-DRV-5"),
    Bug("The throttle stays on when no pictures come", "race_driver.py",
        [("if t - note[0] > OLD_S:", "if t - note[0] > 99.0:")],
        "test_driver.py", "TC-DRV-2"),
    Bug("A board is stored in the program", "race_driver.py",
        [("class Throttle:", f"BOARD = {[(k, k * k % 97) for k in range(100)]}\n\n\nclass Throttle:")],
        "test_driver.py", "TC-DRV-7"),
    Bug("The key N does not forget the road", "race_driver.py",
        [("        if road:\n", "        if road and not hasattr(self, \"lane\"):\n")],
        "test_memory.py", "TC-MEM-4"),
    Bug("The lap is closed after half a round", "lane.py",
        [("- 2 * math.pi) < 0.9", "- math.pi) < 0.9"),
         ("near = once & (np.abs(np.angle(c)) < 0.35) & (np.abs(C - z[-m:].mean()) < 0.08 * (s[-1] - s[ends - 1]))", "near = once")],
        "test_memory.py", "TC-MEM-2"),
    Bug("Lengths ten times too big: a solid line is taken for a dash", "eyes.py",
        [("length > 6.5", "length > 65"), ("length > 9.0 and", "length > 90 and"), ("0.5 <= length <= 9.0 or a / s ** 2 > 14", "0.5 <= length <= 90 or a / s ** 2 > 140")],
        "test_eyes.py", "TC-EYE-3"),
    Bug("The planned way ignores the solid lines", "way.py",
        [('return c["edge"] * x * x + c["out"] * y * y + c["middle"] * (n - self.aim[i]) ** 2', 'return c["middle"] * (n - self.aim[i]) ** 2')],
        "test_way.py", "TC-WAY-1"),
    Bug("It begins to brake too late", "way.py",
        [("** 2 + 2 * brake * STEP", "** 2 + 8 * brake * STEP")],
        "test_way.py", "TC-WAY-5"),
    Bug("SPACE does nothing during a drive", "race_car.py",
        [('(key == ord(" ") or clock(now) < 0 or', "(clock(now) < 0 or")],
        "test_whole_program.py", "TC-E2E-1"),
    Bug("The X of the window does not end the drive", "race_car.py",
        [("or shut or leave.is_set()", "or leave.is_set()")],
        "test_whole_program.py", "TC-E2E-4"),
    Bug("The shortest path is taken for the fastest one", "line.py",
        [("((0.02, True), (0.02, False), (0.15, False), (1.0, False))", "((0.02, True), (0.02, True), (0.15, True), (1.0, True))")],
        "test_line.py", "TC-LIN-3"),
    Bug("The throttle is let go when the car is too fast", "race_driver.py",
        [("return min(max(gas, 0x80), 0xB4)", "return min(max(gas if v < goal + 2.0 else 0x80, 0x80), 0xB4)")],
        "test_driver.py", "TC-DRV-10"),
]

# =====================================================================
# PUBLIC
# =====================================================================


def try_bug(bug: Bug, red_before: set[str]) -> tuple[bool, str, str]:
    """Plants one bug and runs its tests.

    red_before: the tests that fail in this file without any bug.
    Returns (caught?, the test that found it or why not, all other tests that became red).
    """
    try:
        red = red_tests(bug.tests, bug) - red_before
    except ValueError as error:
        return False, f"NOT PLANTED: {error}", ""
    others = ", ".join(sorted(red - {bug.finder}))
    return bug.finder in red, bug.finder if bug.finder in red else "**NOT CAUGHT**", others


def red_tests(file: str, bug: Bug | None) -> set[str]:
    """Runs one test file in a copy of the project, with a bug or without one. Returns the tests that failed, like "TC-LNK-2"."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name in PARTS:
            shutil.copytree(ROOT / name, Path(folder) / name, ignore=shutil.ignore_patterns("__pycache__", "Drives"))
        if bug:
            plant(bug, Path(folder) / "race_car" / bug.file)
        run = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", file], cwd=folder, stdin=subprocess.DEVNULL,
                             capture_output=True, encoding="utf-8", errors="replace", timeout=LONGEST_S, check=False)
    if not re.search(r"^Ran [1-9]", run.stderr, re.M):
        raise RuntimeError(f"{file} did not run:\n{run.stderr[-1000:]}")
    return {short(name) for name in re.findall(r"^(?:FAIL|ERROR): (\w+)", run.stderr, re.M)}


# =====================================================================
# HELPERS
# =====================================================================


def plant(bug: Bug, file: Path) -> None:
    """Changes the text of one program file. Raises ValueError when the right text is not in it exactly once: then the program is newer than this list."""
    text = file.read_text(encoding="utf-8")
    for right, wrong in bug.changes:
        if text.count(right) != 1:
            raise ValueError(f"{bug.file} was changed, adapt this bug in tools/planted_bugs.py")
        text = text.replace(right, wrong)
    file.write_text(text, encoding="utf-8", newline="\n")


def short(name: str) -> str:
    """test_tc_lnk_2_every_packet_is_right -> TC-LNK-2"""
    parts = name.split("_")
    return "-".join(parts[1:4]).upper() if parts[:2] == ["test", "tc"] else name


def main() -> int:
    """Tries the bugs whose numbers are given, or all of them. Returns the exit code."""
    chosen = [int(q) for q in sys.argv[1:]] or range(1, len(BUGS) + 1)
    red_before = {}
    for file in sorted({BUGS[k - 1].tests for k in chosen}):
        red_before[file] = red_tests(file, None)
        print(f"without a bug: {file}: red: {', '.join(sorted(red_before[file])) or 'nothing'}", flush=True)
    table, all_caught = ["| # | Bug | Planted in | Found by | Also red |", "|---|---|---|---|---|"], True
    for k in chosen:
        bug = BUGS[k - 1]
        caught, finder, others = try_bug(bug, red_before[bug.tests])
        all_caught &= caught
        print(f"bug {k}: {bug.name}: {finder}", flush=True)
        table.append(f"| {k} | {bug.name} | `{bug.file}` | {finder} | {others or '-'} |")
    print("\n" + "\n".join(table))
    return 0 if all_caught else 1


if __name__ == "__main__":
    sys.exit(main())
