"""The whole program from outside (TC-E2E): race_car.py really runs, with its window, its keys and both of its processes.

A film from the simulator takes the place of the camera and a fake car on 127.0.0.1 the place of the car. The window opens on a
desktop that nobody sees. Every test looks at what the fake car heard: that is all that the real car would know.

These tests need the computing time of the whole laptop and open a window. So they only run when somebody asks for them, and never while the car drives:

    PowerShell:  $env:EX4_WINDOW = 1; python -m unittest discover -s tests -p test_whole_program.py -v
"""

import csv
import os
import tempfile
import time
import unittest
from pathlib import Path

import helpers
from helpers import START_S, STOP, FakeCar, Program, car_program_open, free_port, is_right, race_car
import sim

# =====================================================================
# CONSTANTS
# =====================================================================

FILM_S = 10.0                       # long enough for most drives here
SHORT_FILM_S = 5.0                  # this film ends in the middle of the drive: the camera is dead
DEAD_S = 1.0                        # and so long at least the drive goes on without pictures
LONG_FILM_S = 45.0                  # in this one the car goes round several times: the program learns the whole road
SHORT_S = 4.0                       # a warm-up or a race that is over soon, to save time
READY_S = 1.0                       # so long the program looks at the road before the key G comes
SOON_S = 1.0                        # after G the throttle must come within this time
AT_ONCE_S = 0.15                    # after SPACE no throttle may come later than this
OLD_S = 0.3                         # no throttle when the newest picture is older than this
CLOSE_S = 8.0                       # so long the program may need to save the films and close

# =====================================================================
# PUBLIC
# =====================================================================


@unittest.skipUnless(os.environ.get("EX4_WINDOW"), "opens the window of the program: only with EX4_WINDOW=1")
class WholeProgramTest(unittest.TestCase):
    """One drive for every way in which a drive can end."""

    @classmethod
    def setUpClass(cls) -> None:
        """Makes the films once."""
        cls.temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.folder = Path(cls.temporary.name)
        board = sim.Board(5401, "oval")
        sim.make_film(cls.folder / "film.mp4", board, FILM_S)
        sim.make_film(cls.folder / "short.mp4", board, SHORT_FILM_S)
        sim.make_film(cls.folder / "long.mp4", board, LONG_FILM_S)

    @classmethod
    def tearDownClass(cls) -> None:
        """Deletes the films and the copies of the program."""
        cls.temporary.cleanup()

    def setUp(self) -> None:
        """Opens a fake car for this test. While a real car program is open these tests must not run: they would take computing time from it."""
        self.assertFalse(car_program_open(), "a car program is open on this laptop: close it and run the tests again")
        self.car = FakeCar()
        self.addCleanup(self.car.close)

    def start(self, film: str = "film.mp4", door: int | None = None, **seconds) -> Program:
        """Starts the program and waits until it is ready. seconds: warm_up and race, see helpers.Program."""
        folder = Path(tempfile.mkdtemp(dir=self.folder))
        program = Program(folder, self.folder / film, self.car, door or free_port(), **seconds)
        self.addCleanup(program.close)
        self.assertTrue(self.car.wait_for(START_S, lambda q: True), f"the car heard nothing: {program.said()}")
        time.sleep(READY_S)
        return program

    def go(self, program: Program) -> float:
        """Presses G and waits for the throttle. Returns the moment of the key."""
        moment = program.press("G")
        self.assertTrue(self.car.wait_for(SOON_S, lambda q: q.gas > STOP), f"no throttle after G: {program.said()}")
        return moment

    def wait_saved(self, program: Program, drives: int) -> list[dict[str, str]]:
        """Waits until so many drives are over and saved. Returns the commands of the last one."""
        end = time.perf_counter() + LONG_FILM_S
        while len(program.drives()) < drives:
            self.assertLess(time.perf_counter(), end, f"the drive does not end: {program.said()}")
            time.sleep(0.05)
        time.sleep(0.2)                                             # then the window is ready for the next key
        return rows(program.drives()[-1] / "commands.csv")

    def check_stopped(self, moment: float) -> None:
        """The car must hear no throttle any more, and it must hear STOP several times."""
        after = self.car.between(moment)
        late = [round(q.time - moment, 3) for q in after if q.gas != STOP and q.time > moment + AT_ONCE_S]
        self.assertEqual([], late, "throttle so many seconds after the end")
        self.assertGreaterEqual(sum((q.steer, q.gas) == (STOP, STOP) for q in after), 3)

    def test_tc_e2e_1_whole_drive(self) -> None:
        """TC-E2E-1: stands until G, drives, SPACE stops it at once, G drives again, Q closes everything. The recording says what the car heard."""
        program = self.start()
        self.assertEqual({(STOP, STOP)}, {(q.steer, q.gas) for q in self.car.heard}, "a command before G")
        begin = self.go(program)
        time.sleep(1.5)
        space = program.press("space")
        time.sleep(0.8)
        self.check_stopped(space)
        self.go(program)
        time.sleep(0.5)
        end = program.press("Q")
        self.assertTrue(program.ended(CLOSE_S), "the program is still open")
        self.assertEqual(0, program.process.returncode, program.said())
        self.check_stopped(end)
        self.assertEqual([], [q.packet.hex() for q in self.car.heard if not is_right(q.packet)])

        drives = program.drives()
        self.assertEqual(2, len(drives))
        for drive in drives:
            self.assertLessEqual({"original.mp4", "overlay.mp4", "drive.csv", "commands.csv"}, {q.name for q in drive.iterdir()})
        saved = [(int(q["steer_byte"]), int(q["gas_byte"])) for q in rows(drives[0] / "commands.csv")]
        heard = [(q.steer, q.gas) for q in self.car.between(begin, space + AT_ONCE_S)]
        self.assertTrue(saved and any(heard[k:k + len(saved)] == saved for k in range(len(heard))), "commands.csv is not what the car heard")

    def test_tc_e2e_2_warm_up_ends(self) -> None:
        """TC-E2E-2: a warm-up lap that does not come to an end is over by itself, without a key (R5, R7). At most 120 seconds; in this test 4, to save time."""
        self.assertLessEqual(race_car.WARM_S, 120.0)
        program = self.start(warm_up=SHORT_S)
        begin = self.go(program)
        time.sleep(SHORT_S + 1.0)
        self.check_stopped(begin + SHORT_S + 0.05)                  # the window looks at the clock about every 20 ms
        self.assertGreater(max(q.time for q in self.car.heard if q.gas > STOP), begin + SHORT_S / 2)

    def test_tc_e2e_3_camera_dies(self) -> None:
        """TC-E2E-3: the pictures stop in the middle of a drive: the throttle goes off, although nobody presses a key (R7)."""
        program = self.start("short.mp4")
        begin = self.go(program)
        time.sleep(SHORT_FILM_S + DEAD_S)
        space = program.press("space")
        self.assertTrue(program.ended(CLOSE_S), "the program is still open")
        commands = [(float(q["time"]), float(q["picture_time"]), int(q["gas_byte"])) for q in rows(program.drives()[0] / "commands.csv")]
        last = begin + max(picture for _, picture, _ in commands)
        self.assertGreater(space - last, DEAD_S, "the film was still running, so this test has seen nothing")
        self.assertEqual({STOP}, {q.gas for q in self.car.between(last + OLD_S + AT_ONCE_S, space)}, "throttle without pictures")
        self.assertEqual({STOP}, {gas for t, picture, gas in commands if picture > 0 and t - picture > OLD_S})
        self.assertGreater(max(gas for _, _, gas in commands), STOP)

    def test_tc_e2e_4_x_of_the_window(self) -> None:
        """TC-E2E-4: somebody closes the window with its X in the middle of a drive: the car stops and the program ends (R7)."""
        program = self.start()
        self.go(program)
        time.sleep(0.7)
        x = program.click_x()
        self.assertTrue(program.ended(CLOSE_S), "the program is still open")
        self.check_stopped(x)

    def test_tc_e2e_5_only_one_program(self) -> None:
        """TC-E2E-5: a second program is started while the first one drives: the first one stops and closes itself (R8)."""
        door = free_port()
        first = self.start(door=door)
        self.go(first)
        senders = {q.sender for q in self.car.heard}
        second = self.start(door=door)
        self.assertTrue(first.ended(CLOSE_S), "both programs are open")
        self.assertEqual({STOP}, {q.gas for q in self.car.heard[-1:]}, "the first program closed without stopping the car")
        self.assertTrue(self.car.wait_for(START_S, lambda q: q.sender not in senders), f"the second program says nothing: {second.said()}")
        time.sleep(0.5)
        self.assertEqual(1, len({q.sender for q in self.car.between(time.perf_counter() - 0.4)}), "two programs talk to the car")

    def test_tc_e2e_6_race_and_key_n(self) -> None:
        """TC-E2E-6: after the warm-up lap the race begins by itself and ends by itself: 60 seconds, in this test 4. At the next G the car still knows the road, after the key N it learns again (R3, R5)."""
        self.assertEqual(60.0, race_car.RACE_S)
        program = self.start("long.mp4", race=SHORT_S)
        begin = self.go(program)
        first = self.wait_saved(program, 1)                         # no key was pressed
        words, times = [q["word"] for q in first], [float(q["time"]) for q in first]
        self.assertIn("RACE", words, program.said())
        race = words.index("RACE")
        self.assertIn("LEARN", words[:race])
        self.assertAlmostEqual(SHORT_S, times[-1] - times[race], delta=0.2)
        self.check_stopped(begin + times[-1] + 0.05)

        self.go(program)
        time.sleep(1.0)
        program.press("space")
        again = {q["word"] for q in self.wait_saved(program, 2)}
        self.assertNotIn("LEARN", again)
        self.assertLess(set(), again & {"FIND", "RACE"})
        program.press("N")
        self.go(program)
        time.sleep(1.0)
        program.press("space")
        after_n = {q["word"] for q in self.wait_saved(program, 3)}
        self.assertIn("LEARN", after_n)
        self.assertEqual(set(), after_n & {"FIND", "RACE"})


# =====================================================================
# HELPERS
# =====================================================================


def rows(file: Path) -> list[dict[str, str]]:
    """Reads a csv file of the recording."""
    with open(file, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    unittest.main()
