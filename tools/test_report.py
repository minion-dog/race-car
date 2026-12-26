"""Runs all tests and writes a short report into docs/test-reports/<date>_<time>.md. Old reports are kept.

Run:  python tools/test_report.py        or double click "Run Tests.bat"

The report says for every test if it passed and how long it took. No result is left out. The exit code is 1 when a test failed.
The tests that open the window of the program are "not run", unless EX4_WINDOW is set (tests/test_whole_program.py).
"""

import os
import platform
import re
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy

from refresh_program import FIRST_FILE, PROGRAM, title_of

# =====================================================================
# CONSTANTS
# =====================================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "test-reports"
NOTE = ("SIMULATION: the boards are drawn, the car is computed and all commands go to a fake car on this laptop. "
        "Nothing in this report is a result of the real car.")
FOLDERS = r'[A-Za-z]:[\\/](?:[^\\/:*?"<>|\n]*[^\\/:*?"<>|\n ][\\/])*'                 # the folders in front of the name of a file, from the drive on. No folder name ends with a space

# =====================================================================
# PUBLIC
# =====================================================================


class Notes(unittest.TextTestResult):
    """Shows the tests like unittest does and also remembers the result and the time of every test."""

    def __init__(self, *arguments, **more) -> None:
        """Begins with an empty table."""
        super().__init__(*arguments, **more)
        self.lines: list[tuple[str, str, str, float]] = []          # (name, description, result, seconds)
        self.begin = 0.0

    def startTest(self, test: unittest.TestCase) -> None:
        """Remembers when a test began."""
        super().startTest(test)
        self.begin, self.bad, self.left_out = time.perf_counter(), len(self.failures) + len(self.errors), len(self.skipped)

    def stopTest(self, test: unittest.TestCase) -> None:
        """Writes one line of the table."""
        failed = len(self.failures) + len(self.errors) > self.bad
        name = test.id().split(".")[-1]
        result = "FAILED" if failed else "not run" if len(self.skipped) > self.left_out else "passed"
        self.lines.append((name, test.shortDescription() or "", result, time.perf_counter() - self.begin))
        super().stopTest(test)


def report(notes: Notes, planned: int, seconds: float) -> str:
    """Returns the text of the report. planned: so many tests there are. When the preparation of a class fails, its tests do not run at all."""
    count = {result: sum(q[2] == result for q in notes.lines) for result in ("passed", "FAILED", "not run")}
    title = title_of((PROGRAM / f"{FIRST_FILE}.py").read_text(encoding="utf-8"))
    text = [f"# Test report {time.strftime('%d.%m.%Y %H:%M')}", "",
            f"**{planned} tests: {count['passed']} passed, {count['FAILED']} failed, {planned - count['passed'] - count['FAILED']} did not run. {seconds:.0f} seconds.**", "", NOTE, "",
            f"Program: {title}. Python {platform.python_version()}, numpy {numpy.__version__}, OpenCV {cv2.__version__}, {platform.system()} {platform.release()}.", "",
            "| Test | What it checks | Result | Seconds |", "|---|---|---|---|"]
    text += [f"| `{name}` | {what.replace('|', '/')} | {'**FAILED**' if result == 'FAILED' else result} | {t:.1f} |" for name, what, result, t in sorted(notes.lines, key=order)]
    for test, trace in notes.failures + notes.errors:
        text += ["", f"## {str(test).split(' ')[0]}", "", "```", reason(trace), "```"]
    return "\n".join(text) + "\n"


# =====================================================================
# HELPERS
# =====================================================================


def order(line: tuple[str, str, str, float]) -> tuple[str, int]:
    """Sorts test_tc_new_2 before test_tc_new_10."""
    parts = line[0].split("_")
    return (parts[2], int(parts[3])) if len(parts) > 3 and parts[3].isdigit() else (line[0], 0)


def one_by_one(tests: unittest.TestSuite) -> list[unittest.TestCase]:
    """Returns all tests that are in a suite."""
    return [test for part in tests for test in (one_by_one(part) if isinstance(part, unittest.TestSuite) else [part])]


def waits_for_drives(test: unittest.TestCase) -> bool:
    """Returns True when the test only waits for simulated drives, which other processes compute (tests/simulations.py)."""
    return hasattr(sys.modules.get(type(test).__module__), "background")


def reason(trace: str) -> str:
    """Returns the last lines of an error: what was expected and what came.

    Folder names of a laptop do not belong into a report: they tell who owns it. A file of this project keeps its place in the project, any other file only its name.
    (The reports of 26 Dec showed where Python was installed.)
    """
    return re.sub(FOLDERS, "", "\n".join(trace.strip().splitlines()[-3:]).replace(f"{ROOT}{os.sep}", ""))


def main() -> int:
    """Runs everything. Returns the exit code."""
    begin = time.perf_counter()
    tests = one_by_one(unittest.defaultTestLoader.discover(str(ROOT / "tests")))
    tests.sort(key=waits_for_drives)                                # the others run while the drives are computed: that saves half of the time
    notes = unittest.TextTestRunner(verbosity=2, resultclass=Notes).run(unittest.TestSuite(tests))
    text = report(notes, len(tests), time.perf_counter() - begin)
    REPORTS.mkdir(parents=True, exist_ok=True)
    file = REPORTS / time.strftime("%Y-%m-%d_%H%M%S.md")
    file.write_text(text, encoding="utf-8", newline="\n")
    print(f"\n{text.splitlines()[2].strip('*')}\nReport: {file.relative_to(ROOT)}")
    return 0 if notes.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
