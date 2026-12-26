"""What the driver decides (TC-DRV): race_driver.py, and the rule that nothing about a board is stored. The drives are SIMULATION.

Run only this file:  python -m unittest discover -s tests -p test_driver.py -v
"""

import ast
import re
import unittest

import helpers
import race_driver
from helpers import MOST_BACK, MOST_GAS, PROGRAM, STOP
from runs import KNOCKED, LAB, NEW, PEN_RUNS_ON
from simulations import background, drive_from_the_side, drive_without_a_road, drive_without_pictures, throw_off

# =====================================================================
# CONSTANTS
# =====================================================================

NO_PICTURES = background(drive_without_pictures, 5001, "rectangle")
NEVER_A_ROAD = background(drive_without_a_road, 5002, "rectangle", 0.0)
ROAD_GONE = background(drive_without_a_road, 5003, "oval", 4.0)
FROM_LEFT = background(drive_from_the_side, 5004, "rectangle", 1)
FROM_RIGHT = background(drive_from_the_side, 5004, "rectangle", -1)
THROWN = {"to the left": background(throw_off, 5008, "oval", 1), "to the right": background(throw_off, 5009, "rectangle", -1)}
DRIVE = NEW["rectangle"]                                            # the warm-up lap and a race
DELAYS = {"slowest car": NEW["S"], "quickest car": NEW["free, against the clock"]}
EVERY_RUN = {**LAB, **NEW, **KNOCKED, "pen runs on": PEN_RUNS_ON}

OLD_S = 0.3                         # no new picture for this long: throttle off (R7)
GIVE_UP_S = 6.0                     # nothing seen for this long: the car must have stopped for good (R7)
CREEP_CM = 40.0                     # and it must not have gone further than this without ever seeing a road
LET_GO = 0x88                       # with this much throttle or less the motor does nothing, and the car brakes hard
BACK_AFTER_S = 6.0                  # so long after a hit from the side the car must be back on the road and race again
DELAY_ERROR_S = 0.02                # so well the driver must know the delay of the steering: at 50 cm/s the car drives 1 cm in this time
MOST_NUMBERS = 30                   # the longest table of numbers that a program file may have; a stored board needs hundreds
PACKED = r"[A-Za-z0-9+/=]{60,}"     # packed data looks like this: 60 or more letters and digits without a space
CODE = {".py", ".bat"}              # what the program folder consists of
MADE_BY_DRIVING = {"Drives", "__pycache__"}                         # what a drive leaves there: the recordings, never read again
READERS = {"open", "imread", "load", "loadtxt", "genfromtxt", "fromfile", "read_text", "read_bytes", "memmap", "VideoCapture"}     # ways to read a file

# =====================================================================
# PUBLIC
# =====================================================================


class SafetyTest(unittest.TestCase):
    """The car must stand when it should stand (R7)."""

    def test_tc_drv_1_stands_before_and_after(self) -> None:
        """TC-DRV-1: before G and after stop() the command is always: wheels straight, throttle off."""
        self.assertEqual((STOP, STOP), race_driver.RaceDriver().act(1000.0)[:2])
        self.assertEqual((STOP, STOP), DRIVE.result()["stopped"][:2])

    def test_tc_drv_2_no_picture_no_throttle(self) -> None:
        """TC-DRV-2: 0.3 seconds after the last picture the throttle goes off and stays off."""
        drive = NO_PICTURES.result()
        self.assertGreater(max(drive["before"]), STOP, "the car did not even drive before")
        late = [gas for age, gas in drive["after"] if age > OLD_S]
        self.assertGreater(len(late), 30)                           # without pictures a command goes out every 0.04 seconds
        self.assertEqual({STOP}, set(late))

    def test_tc_drv_3_never_saw_a_road(self) -> None:
        """TC-DRV-3: G without a road in the picture: the car creeps a little way, because then the dashes may show, and stops."""
        drive = NEVER_A_ROAD.result()
        self.assertGreater(max(gas for _, gas in drive["throttle"]), STOP)
        self.assertEqual({STOP}, {gas for t, gas in drive["throttle"] if t > GIVE_UP_S})
        self.assertLess(drive["far"], CREEP_CM)
        self.assertLess(drive["speed"], 0.5)

    def test_tc_drv_4_road_gone(self) -> None:
        """TC-DRV-4: the road disappears during a drive: the car says so and stops after some seconds."""
        drive = ROAD_GONE.result()
        self.assertGreater(drive["throttle"][0][1], STOP, "the car did not even drive before")
        self.assertIn("NO LINE", drive["words"])
        self.assertEqual({STOP}, {gas for t, gas in drive["throttle"] if t > GIVE_UP_S})
        self.assertLess(drive["speed"], 0.5)


class SteeringTest(unittest.TestCase):
    """The commands make sense."""

    def test_tc_drv_5_steers_back(self) -> None:
        """TC-DRV-5: a car that stands too far left and looks left steers to the right, and the other way round."""
        left, right = FROM_LEFT.result(), FROM_RIGHT.result()
        self.assertGreater(sum(left) / len(left), STOP + 5)
        self.assertLess(sum(right) / len(right), STOP - 5)

    def test_tc_drv_6_limits(self) -> None:
        """TC-DRV-6: every command of a drive is a whole number inside the limits, and the throttle goes backwards only while the car says BACK.

        Until Race Car 4 it never went backwards. The decision changed: the car may roll back when something threw it off the road or when it hangs on something.
        """
        for name, run in EVERY_RUN.items():
            commands = run.result()["commands"]
            with self.subTest(name):
                self.assertGreater(len(commands), 200)
                for steer, gas, word in commands:
                    self.assertIs(int, type(steer))
                    self.assertIs(int, type(gas))
                    least = MOST_BACK if word == "BACK" else STOP
                    self.assertTrue(0 <= steer <= 255 and least <= gas <= MOST_GAS, f"steering {steer}, throttle {gas} in {word}")

    def test_tc_drv_12_no_reverse_on_the_road(self) -> None:
        """TC-DRV-12: the car never rolls back in a normal lap. Only when its middle was over a solid line in the last second it may."""
        for name, run in EVERY_RUN.items():
            with self.subTest(name):
                self.assertEqual([], run.result()["needless"], "seconds: " + run.result()["story"])

    def test_tc_drv_13_pulled_back_after_a_hit(self) -> None:
        """TC-DRV-13: something throws the car off the road and turns it away from it: it rolls back, says BACK while it does, and races on soon."""
        for name, drive in THROWN.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertTrue(drive["raced"], drive["before"])
                self.assertGreater(drive["most"], 1.0, "it was not even off the road")
                self.assertIn("BACK", set(drive["words"]), drive["story"])
                self.assertIsNotNone(drive["on_again"], drive["story"])
                self.assertLess(drive["on_again"], BACK_AFTER_S, drive["story"])
                self.assertLess(drive["beyond"], 0.0, drive["story"])


class NothingStoredTest(unittest.TestCase):
    """The car drives by its own camera only: nothing about any board is in the program (R1)."""

    def test_tc_drv_7_only_code_in_the_folder(self) -> None:
        """TC-DRV-7: the program folder has only code, and in the code there is no long table of numbers and no packed data."""
        strange = [q.name for q in PROGRAM.iterdir() if q.suffix not in CODE and q.name not in MADE_BY_DRIVING]
        self.assertEqual([], strange)
        for file in PROGRAM.glob("*.py"):
            text = file.read_text(encoding="utf-8")
            with self.subTest(file.name):
                self.assertLessEqual(longest_table(text), MOST_NUMBERS)
                self.assertIsNone(re.search(PACKED, text))

    def test_tc_drv_8_opens_no_file_while_driving(self) -> None:
        """TC-DRV-8: the driver opens no file while it drives."""
        self.assertEqual([], DRIVE.result()["files"])

    def test_tc_drv_9_cannot_read_files(self) -> None:
        """TC-DRV-9: the files that decide how to drive do not even contain a call that could read a file or a picture."""
        for name in driving_files():
            with self.subTest(name):
                self.assertEqual(set(), READERS & called_names((PROGRAM / f"{name}.py").read_text(encoding="utf-8")))


class RacingTest(unittest.TestCase):
    """What a quick and exact lap needs (R6)."""

    def test_tc_drv_10_never_lets_go(self) -> None:
        """TC-DRV-10: from the first throttle on, in the warm-up lap and in the race, the car never lets go of it on the road, only when no picture comes or when it backs up.

        Slowing down is gentle: less throttle, never none. Rolling back is new since Race Car 5, and the car says BACK then.
        """
        drive = DRIVE.result()
        words = [word for _, _, word in drive["commands"]]
        self.assertIn("RACE", words, drive["story"])
        first = next(k for k, (_, gas, _) in enumerate(drive["commands"]) if gas > LET_GO)
        let_go = [(k, gas, word) for k, ((_, gas, word), age) in enumerate(zip(drive["commands"], drive["ages"]))
                  if k > first and gas <= LET_GO and age < OLD_S and word != "BACK"]
        self.assertEqual([], let_go, f"number of the command, throttle, word, of {len(words)} commands")

    def test_tc_drv_11_knows_its_delay(self) -> None:
        """TC-DRV-11: after the warm-up lap the driver knows how late this car answers to the steering today."""
        for name, drive in DELAYS.items():
            with self.subTest(name):
                drive = drive.result()
                self.assertAlmostEqual(drive["true_delay"], drive["delay"], delta=DELAY_ERROR_S, msg=drive["story"])


# =====================================================================
# HELPERS
# =====================================================================


def longest_table(text: str) -> int:
    """Returns how many numbers the longest list, tuple or set in a Python text has, lists inside it included."""
    return max((numbers(q) for q in ast.walk(ast.parse(text)) if isinstance(q, (ast.List, ast.Tuple, ast.Set, ast.Dict))), default=0)


def numbers(node: ast.AST) -> int:
    """Counts the numbers in a piece of a Python text. Those in a formula with a variable, as in 3 * f ** 2, do not count: they are no data."""
    if isinstance(node, ast.BinOp) and any(isinstance(q, ast.Name) for q in ast.walk(node)):
        return 0
    return int(isinstance(node, ast.Constant) and isinstance(node.value, (int, float))) + sum(numbers(q) for q in ast.iter_child_nodes(node))


def called_names(text: str) -> set[str]:
    """Returns the names of all functions that a Python text calls: open(...) as well as np.load(...)."""
    calls = [q.func for q in ast.walk(ast.parse(text)) if isinstance(q, ast.Call)]
    return {q.id if isinstance(q, ast.Name) else q.attr for q in calls if isinstance(q, (ast.Name, ast.Attribute))}


def driving_files() -> list[str]:
    """Returns race_driver and every file of ours that it uses, found through the imports."""
    found, waiting = [], ["race_driver"]
    while waiting:
        name = waiting.pop()
        if name in found or not (PROGRAM / f"{name}.py").exists():
            continue
        found.append(name)
        for node in ast.walk(ast.parse((PROGRAM / f"{name}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                waiting += [q.name for q in node.names]
            elif isinstance(node, ast.ImportFrom):
                waiting.append(node.module or "")
    return found


if __name__ == "__main__":
    unittest.main()
