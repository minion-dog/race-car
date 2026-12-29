"""The text of the program and of the reports (TC-COD): mistakes that Python does not report. Nothing is started here, the files are only read.

Run only this file:  python -m unittest discover -s tests -p test_code.py -v
"""

import ast
import re
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from helpers import PROGRAM, ROOT

sys.path.append(str(ROOT / "tools"))
import refresh_program  # noqa: E402
import test_report  # noqa: E402

# =====================================================================
# CONSTANTS
# =====================================================================

FOLDER = "C:" + r"\Users\somebody\Python 3.12\Lib\concurrent\futures" + "\\"          # what stands in an error. In two parts, or this file itself would be a find in TC-COD-4
PERSONAL = r"[A-Za-z]:[\\/]+Users[\\/]|WindowsApps[\\/]|[\w.]+@[\w-]+\.(?:com|net|org|il|ac)\b"       # a folder that shows who owns the laptop, or an e-mail address
TEXT = {".py", ".md", ".bat", ".yml", ".txt"}
DRIVE, OTHER = (SimpleNamespace(start=lambda: None, result=lambda: None) for _ in range(2))            # what test_report.py takes for simulated drives. It starts the ones that a test names
DRIVES = {"one": DRIVE}

# =====================================================================
# PUBLIC
# =====================================================================


class DefinedOnceTest(unittest.TestCase):
    """When a name is defined twice in one file, the second one wins and Python says nothing. That happened: BACK_S had two values."""

    def test_tc_cod_1_constants(self) -> None:
        """TC-COD-1: no constant gets a value twice in the same file."""
        for file in PROGRAM.glob("*.py"):
            with self.subTest(file.name):
                self.assertEqual({}, more_than_once(constants(ast.parse(file.read_text(encoding="utf-8")))))

    def test_tc_cod_2_functions(self) -> None:
        """TC-COD-2: no function and no class is defined twice in the same file, and no method twice in the same class."""
        for file in PROGRAM.glob("*.py"):
            tree = ast.parse(file.read_text(encoding="utf-8"))
            for place in [tree] + [q for q in tree.body if isinstance(q, ast.ClassDef)]:
                with self.subTest(file.name, place=getattr(place, "name", "the file itself")):
                    self.assertEqual({}, more_than_once(functions(place)))


class ExtrasTest(unittest.TestCase):
    """An extra (signs, names, night eyes) drives with the driver of the race and adds something to it, in a class of its own."""

    def test_tc_cod_9_names_of_their_own(self) -> None:
        """TC-COD-9: what an extra adds to the driver has a name that the driver does not use yet, and a function that it replaces still calls the old one.
        That happened: the sign driver kept a sign in self.crossing, the race driver has a function crossing(), and in some races the car stopped for good."""
        driver = next(q for q in ast.parse((PROGRAM / "race_driver.py").read_text(encoding="utf-8")).body if isinstance(q, ast.ClassDef) and q.name == "RaceDriver")
        can, has, extras = {name for name, _ in functions(driver)}, kept(driver), []
        for file in (q for q in ROOT.glob("*/*.py") if q.parent != PROGRAM):
            extras += [(file.name, q) for q in ast.walk(ast.parse(file.read_text(encoding="utf-8-sig"))) if isinstance(q, ast.ClassDef) and "RaceDriver" in [getattr(z, "id", "") for z in q.bases]]
        self.assertIn("SignDriver", [q.name for _, q in extras])
        for file, extra in extras:
            with self.subTest(f"{extra.name} in {file}"):
                own = {name for name, _ in functions(extra)}
                takes = {z.value for q in extra.body if isinstance(q, ast.Assign) and getattr(q.targets[0], "id", "") == "TAKES" for z in ast.walk(q.value) if isinstance(z, ast.Constant)}
                self.assertEqual(set(), takes - has, "it takes over what the driver does not have")
                self.assertEqual(set(), (kept(extra) - own - takes) & (can | has), "the driver uses this name for something else")
                self.assertEqual(set(), {q.name for q in extra.body if isinstance(q, ast.FunctionDef) and q.name in can and not calls_the_old_one(q)}, "the driver needs this function")


class VersionTest(unittest.TestCase):
    """Which version is this? The tests, the reports and the tools read it from the program, no number is typed there."""

    def test_tc_cod_5_one_version_everywhere(self) -> None:
        """TC-COD-5: TITLE, the first line of race_car.py, the names of the starters and the titles of their windows all name the same version. The starter for the race has this name and nothing else, and it switches nothing on.
        Every other one says behind the name what it switches on. And the folder has exactly the files that the program uses."""
        text = (PROGRAM / "race_car.py").read_text(encoding="utf-8")
        title, starters = refresh_program.title_of(text), list(PROGRAM.glob("*.bat"))
        self.assertIn(f"{title}.bat", [q.name for q in starters])
        for starter in starters:
            with self.subTest(starter.name):
                lines = starter.read_text(encoding="utf-8").splitlines()
                self.assertIn(f"title {title}", lines)
                self.assertRegex(starter.stem, rf"^{title}( .+)?$")
                self.assertEqual(starter.stem != title, any(line.startswith('set "RACE_') for line in lines), "a switch")
        self.assertTrue(text.startswith(f'"""{title}:'), text[:40])
        self.assertEqual(sorted(refresh_program.own_modules(PROGRAM)), sorted(q.stem for q in PROGRAM.glob("*.py")))

    def test_tc_cod_7_copy_of_the_program(self) -> None:
        """TC-COD-7: tools/refresh_program.py copies the whole program, with every starter, and takes away what is left there of an older version."""
        with tempfile.TemporaryDirectory() as folder:
            old = Path(folder) / "Race Car 1.bat"
            old.write_text("an old starter", encoding="utf-8")
            refresh_program.refresh(PROGRAM, Path(folder))
            self.assertEqual({q.name for q in PROGRAM.iterdir() if q.is_file()}, {q.name for q in Path(folder).iterdir()})

    def test_tc_cod_11_the_simulator_drives_with_the_same_program(self) -> None:
        """TC-COD-11: what drives in the 3D simulator is the program of race_car/, file by file, and nothing that it imports is missing. On 29 Dec it was still Race Car 15, twelve versions behind."""
        here = {q.name: q.read_bytes().replace(b"\r\n", b"\n") for q in (ROOT / "simulator" / "program").iterdir() if q.is_file()}
        self.assertEqual([], [name for name, text in sorted(here.items()) if (PROGRAM / name).read_bytes().replace(b"\r\n", b"\n") != text], "another version")
        # race_car.py is there only for its name: the window of the real car never opens in the simulator
        needed = {name for file in here if file.endswith(".py") and file != "race_car.py" for name in refresh_program.imported_names(here[file].decode("utf-8"))}
        self.assertEqual([], sorted(name for name in needed if (PROGRAM / f"{name}.py").exists() and f"{name}.py" not in here), "missing")
        self.assertIn("foresee.npz", here)


class FrontPageTest(unittest.TestCase):
    """What somebody sees first on GitHub."""

    def test_tc_cod_12_licence_pictures_and_links(self) -> None:
        """TC-COD-12: the MIT licence is there and the README links to it, and every picture, file and place on the page that the README names is really there."""
        self.assertTrue((ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License"))
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        links = set(re.findall(r"\]\(([^)\s]+)\)", text))
        self.assertIn("LICENSE", links)
        self.assertEqual([], sorted(q for q in links if not q.startswith(("http", "#")) and not (ROOT / q.split("#")[0]).exists()), "no such file")
        self.assertEqual([], sorted(q for q in links if q.startswith("#") and f'<a id="{q[1:]}"></a>' not in text), "no such place on the page")


class ReportTest(unittest.TestCase):
    """Nothing in the repository shows on whose laptop it was made. That happened: two reports of 26 Dec had the folder of Python in them."""

    def test_tc_cod_3_report_without_folders(self) -> None:
        """TC-COD-3: the report of a failed test says which file and line, but not in which folder of the laptop it lies."""
        lines = ["Traceback (most recent call last):", f'  File "{FOLDER}_base.py", line 401, in __get_result', "    raise self._exception", f"OSError: {FOLDER}film.mp4 is not there, 3 / 4 / 5"]
        self.assertEqual('  File "_base.py", line 401, in __get_result\n    raise self._exception\nOSError: film.mp4 is not there, 3 / 4 / 5', test_report.reason("\n".join(lines)))
        own = f'  File "{ROOT / "tests" / "test_code.py"}", line 7, in test'
        self.assertNotIn(str(ROOT), test_report.reason(own))
        self.assertIn("test_code.py", test_report.reason(own))

    def test_tc_cod_4_no_personal_folder_anywhere(self) -> None:
        """TC-COD-4: no text file of the repository has a personal folder or an e-mail address in it, the old reports included."""
        for file in (q for q in ROOT.rglob("*") if q.suffix in TEXT and ".git" not in q.parts and "Drives" not in q.parts):
            with self.subTest(str(file.relative_to(ROOT))):
                self.assertEqual([], re.findall(PERSONAL, file.read_text(encoding="utf-8", errors="replace")))

    def test_tc_cod_6_report_of_some_tests(self) -> None:
        """TC-COD-6: a report can be made of some tests only. TC-TRN-1 does not mean TC-TRN-10 too, only the drives of these tests are computed, and the report says that it was not a whole run."""
        names = ["test_tc_trn_1_measures_its_circle", "test_tc_trn_10_not_slower_than_needed", "test_tc_lin_1_between_the_lines"]
        for wanted, found in (([], names), (["TC-TRN"], names[:2]), (["TC-TRN-1"], names[:1]), (["tc-lin-1", "TC-TRN-10"], names[1:])):
            with self.subTest(wanted):
                self.assertEqual(found, [q for q in names if test_report.is_wanted(q, wanted)])
        nothing = SimpleNamespace(lines=[], failures=[], errors=[])
        self.assertIn("NOT A WHOLE RUN: only TC-TRN, 2 of 3 tests", test_report.report(nothing, 2, 1.0, ["TC-TRN"], 3))
        self.assertNotIn("WHOLE RUN", test_report.report(nothing, 3, 1.0))
        self.assertEqual([DRIVE], test_report.drives_of(LooksAtADrive("looks_at_one")))

    def test_tc_cod_8_report_of_another_program(self) -> None:
        """TC-COD-8: a report can be made of the tests of another program of this project (signs, qr_bridges, dark, hand_steering, manual_car, phone). They lie in its own folder, and the report says whose tests they are."""
        for arguments, part, folder, wanted in (([], "", "tests", []), (["TC-TRN"], "", "tests", ["TC-TRN"]), (["tests", "TC-TRN"], "", "tests", ["TC-TRN"]), (["signs/"], "signs", "signs/tests", []),
                                                (["signs", "TC-SGN-1"], "signs", "signs/tests", ["TC-SGN-1"]), (["manual_car"], "manual_car", "manual_car", [])):
            with self.subTest(arguments):
                self.assertEqual((part, ROOT / folder, wanted), test_report.where_and_which(arguments))
        for part in ("signs", "qr_bridges", "dark", "hand_steering", "manual_car", "phone", "virtual_car", "web"):
            self.assertTrue(list(test_report.where_and_which([part])[1].glob("test_*.py")), f"no tests of {part}")
        nothing = SimpleNamespace(lines=[], failures=[], errors=[])
        self.assertIn("ONLY THE TESTS OF `signs/`", test_report.report(nothing, 36, 1.0, part="signs"))
        self.assertNotIn("ONLY THE TESTS", test_report.report(nothing, 180, 1.0))


# =====================================================================
# HELPERS
# =====================================================================

    def test_tc_cod_10_planted_mistakes_fit(self) -> None:
        """TC-COD-10: the text of every planted mistake (tools/planted_bugs.py) stands in its file, exactly once. If the program is newer than the list, the mistake cannot be planted any more, and nobody notices until the long run."""
        sys.path.insert(0, str(ROOT / "tools"))
        import planted_bugs
        for name, bugs in [("the race program", planted_bugs.BUGS), *planted_bugs.EXTRAS.items()]:
            for k, (what, file, pairs, *_) in enumerate(bugs, 1):
                text = (ROOT / "race_car" / file).resolve().read_text(encoding="utf-8-sig")
                for right, wrong in pairs:
                    with self.subTest(part=name, number=k, bug=what, text=right[:70]):
                        self.assertEqual(text.count(right), 1)
                    text = text.replace(right, wrong)


class LooksAtADrive(unittest.TestCase):
    """A made-up test for TC-COD-6. unittest does not run it: its name does not begin with test."""

    def looks_at_one(self) -> None:
        """Names one of the two drives of this file."""
        self.assertTrue(DRIVES)


def constants(tree: ast.Module) -> list[tuple[str, int]]:
    """Returns (name, line) for every name that gets a value at the top level of a file: A = 1 as well as A, B = 1, 2."""
    found = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        found += [(q.id, q.lineno) for target in targets for q in ast.walk(target) if isinstance(q, ast.Name) and isinstance(q.ctx, ast.Store)]
    return found


def functions(place: ast.Module | ast.ClassDef) -> list[tuple[str, int]]:
    """Returns (name, line) for every function and class that is defined directly in a file or directly in a class. A setter of a property belongs to its getter."""
    return [(q.name, q.lineno) for q in place.body if isinstance(q, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not any(isinstance(d, ast.Attribute) and d.attr in ("setter", "getter", "deleter") for d in q.decorator_list)]


def kept(place: ast.ClassDef) -> set[str]:
    """Returns the names under which the objects of a class keep something: self.name = ..."""
    return {q.attr for q in ast.walk(place) if isinstance(q, ast.Attribute) and isinstance(q.ctx, ast.Store) and isinstance(q.value, ast.Name) and q.value.id == "self"}


def calls_the_old_one(function: ast.FunctionDef) -> bool:
    """Does it say super().its_own_name somewhere?"""
    return any(isinstance(q, ast.Attribute) and q.attr == function.name and isinstance(q.value, ast.Call) and getattr(q.value.func, "id", "") == "super" for q in ast.walk(function))


def more_than_once(names: list[tuple[str, int]]) -> dict[str, list[int]]:
    """Returns the names that are in the list more than once, with their lines."""
    lines = defaultdict(list)
    for name, line in names:
        lines[name].append(line)
    return {name: q for name, q in lines.items() if len(q) > 1}


if __name__ == "__main__":
    unittest.main()
