"""Tests of the one program with everything in it (TC-SET-10 to 12): what pack.py puts together with the simulator, the opening page, and the past drives. No window opens"""
import importlib.util
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import pack  # noqa: E402

VERSION = re.search(r'"Race Car (\d+)"', (ROOT / "race_car" / "race_car.py").read_text(encoding="utf-8"))[1]
DRAWS = """
import virtual_car as v
can = v.drivers()
v.Menu(can).draw()
for shape in ("bean", "pink", "white1", "long"):
    v.Sheet(v.from_words(["shape=" + shape, "%s"], can)[0], 800, 500).ground()
import phone_car
print("|".join(d.name for d in can))"""
SEES = """
import car_view, game
for more in (dict(night=True, race=True, cars=2), dict(night=True, what="signs"), dict(what="objects"), dict(what="qr", night=True)):
    eye = car_view.Eye(game.Plan(shape="bean", number=7, **more), 0)
    print(len(eye.see(0.0, (40.0, 40.0, 0.0, 0.0, 0.0, 0.0))) > 2000)"""
PLATES = """
import sys, types
from pathlib import Path
sys.path.insert(0, ".")
import start_page, virtual_page
def plates():
    p = start_page.Page(types.SimpleNamespace(at=(-1, -1)))
    c = p.cards
    return " ".join(q[0] for q in p.links) + (" fits" if all(a.y + a.h < b.y for a, b in zip(c, c[1:])) and c[-1].y + c[-1].h < p.bye.y else " TOO LONG")
print(plates())
here, virtual_page.FOLDER = virtual_page.FOLDER, Path("nowhere")
print(plates())"""
COMES_BACK = """
import sys, time, types
from pathlib import Path
sys.path.insert(0, ".")
import virtual_page
virtual_page.FOLDER = Path(sys.argv[1])
for words in ("raise SystemExit(0)", "raise SystemExit(chr(33))"):
    (virtual_page.FOLDER / "virtual_car.py").write_text(words)
    went = []
    app = types.SimpleNamespace(title="x", slow=False, page=types.SimpleNamespace(draw=lambda: "opening page"), go=lambda name, **w: went.append((name, w["sorry"])))
    page, end = virtual_page.Page(app), time.time() + 20
    while not went and time.time() < end:
        picture = page.draw()
        time.sleep(0.02)
    print(*went[0], picture)"""


class OneProgramTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_in(self, folder, code, *words):
        q = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code, *words], cwd=folder, capture_output=True, text=True, encoding="utf-8", timeout=90)
        self.assertEqual(q.returncode, 0, q.stderr[-1500:])
        return q.stdout.split("\n")

    def test_tc_set_10_everything_in_one_folder(self):
        """TC-SET-10: the packed folder has the Virtual Car with everything it needs: it finds its drivers there, paints its first page and the boards that were measured, and the program for the phone loads. The opening page has a plate for it,
        and all four plates fit above the buttons; without the folder virtual_car there are three. No drive, no result and no test has come along."""
        new = self.folder / "Race_Car_99_Full"
        pack.pack(ROOT / "race_car", new, ROOT / "simulator")
        can = self.run_in(new / "virtual_car", DRAWS % VERSION)[0].split("|")
        self.assertEqual(can, ["Race Car " + VERSION, "A slow car, to overtake", "You, with the arrow keys", "You, with your hands", "A phone, by QR code", "Race Car that obeys signs", "QR Bridges", "Another PC"])
        self.assertEqual(self.run_in(new / "simulator", PLATES)[:2], ["extras maps replays virtual fits", "extras maps replays fits"])
        wrong = [q.relative_to(new).as_posix() for q in new.rglob("*") if q.name.lower() in ("drives", "logs", "results.csv", "tests", "__pycache__", "last_run.txt", "settings.json") or q.name.startswith("test_")]
        self.assertEqual(wrong, [])

    def test_tc_set_16_cameras_of_the_packed_folder(self):
        """TC-SET-16: in the packed folder the camera of a virtual car sends its picture at night, with signs, with a cone and a person, and with QR cards.
        (29 Dec: the file that makes the dark was left out, the cameras ended, and the window waited for them for ever.)"""
        new = self.folder / "Race_Car_99_Full"
        pack.pack(ROOT / "race_car", new, ROOT / "simulator")
        self.assertEqual(self.run_in(new / "virtual_car", SEES)[:4], ["True"] * 4)

    def test_tc_set_11_the_virtual_car_and_back(self):
        """TC-SET-11: when the Virtual Car is closed, the opening page comes back; when it ended with a mistake, that page says so."""
        self.assertEqual(self.run_in(ROOT / "simulator", COMES_BACK, str(self.folder))[:2], ["start False opening page", "start True opening page"])

    def test_tc_set_12_past_drives(self):
        """TC-SET-12: the past drives are found in a folder of a race car, inside a folder with the whole program and beside this one, each once and with the name of the folder that has the version. A simulated drive is never among them."""
        q = importlib.util.spec_from_file_location("library_of_drives", ROOT / "simulator" / "library.py")
        library = importlib.util.module_from_spec(q)
        q.loader.exec_module(library)
        downloads, mine = self.folder, self.folder / "Race_Car_99_Full"
        for name in ("Race_Car_25/Drives/Drive_20261228_163735", "Race_Car_25_Full/race_car/Drives/Drive_20261228_192502", "Race_Car_99_Full/race_car/Drives/Drive_20261229_130000",
                     "Race_Car_99_Full/virtual_car/drives/Drive_20261229_140000", "Virtual_Car/drives/Drive_20261229_150000", "Virtual_Car/race_car/Drives/Drive_20261229_160000"):
            (downloads / name).mkdir(parents=True)
        with mock.patch.object(library, "places", lambda: [mine, downloads]):
            self.assertEqual([library.names(d) for d in library.find()], [("Race Car 99 Full", "2026-12-29", "13:00"), ("Race Car 25 Full", "2026-12-28", "19:25"), ("Race Car 25", "2026-12-28", "16:37")])

    def test_tc_set_17_no_black_window(self):
        """TC-SET-17: the start file starts the simulator without a console and ends; what the simulator says is kept, and a mistake is shown in a message box with its last lines."""
        new = self.folder / "Race_Car_99_Full"
        pack.pack(ROOT / "race_car", new, ROOT / "simulator")
        words = (new / "START Race Car.bat").read_text(encoding="utf-8")
        self.assertIn("simulator\\quiet.py", words)
        self.assertNotIn("simulator\\studio.py", words)
        self.assertEqual(words.split()[-4:], ["if", "errorlevel", "1", "pause"])
        q = importlib.util.spec_from_file_location("quiet", new / "simulator" / "quiet.py")
        quiet = importlib.util.module_from_spec(q)
        q.loader.exec_module(quiet)
        program, box = self.folder / "program.py", mock.Mock()
        program.write_text("import ctypes, sys; print('console', ctypes.windll.kernel32.GetConsoleWindow() != 0, sys.argv[1:])")
        self.assertEqual(quiet.run(["race"], program, box), 0)
        self.assertIn("['race']", quiet.LOG.read_text(encoding="utf-8"))
        box.assert_not_called()
        program.write_text("raise ValueError('no such map')")
        self.assertEqual(quiet.run([], program, box), 1)
        self.assertIn("no such map", box.call_args.args[0])
        (new / "simulator" / "studio.py").write_text("import ctypes; print('console window:', ctypes.windll.kernel32.GetConsoleWindow() and ctypes.windll.user32.IsWindowVisible(ctypes.windll.kernel32.GetConsoleWindow()))")
        subprocess.run([sys.executable, str(new / "simulator" / "quiet.py")], timeout=30, check=True)
        end = time.time() + 20
        while "console window:" not in quiet.LOG.read_text(encoding="utf-8") and time.time() < end:
            time.sleep(0.1)
        self.assertEqual(quiet.LOG.read_text(encoding="utf-8").strip(), "console window: 0")


if __name__ == "__main__":
    unittest.main()
