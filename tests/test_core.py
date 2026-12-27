"""Things that happen at the same time (TC-COR): the second processor core and the second thread. Unit tests, no camera, no window, no car.

The road, the tilt of the camera and the fastest path take a second or more to work out. That happens in another process while the car drives on. Sometimes something else is asked before the
answer is there: a place on the road was believed, the next path was asked for, and then the place was wrong. Race Car 10 took the next answer that came, whatever it was the answer to.

In the driving process there are two threads as well: one looks at the pictures, the other one sends commands when a picture takes long. The simulator has only one, so it cannot show their mistakes.

Run only this file:  python -m unittest discover -s tests -p test_core.py -v
"""

import multiprocessing as mp
import sys
import threading
import unittest
from collections import deque
from collections.abc import Generator
from unittest import mock

import helpers  # noqa: F401  (sets the paths for the next three)
import core
import lane
import race_driver

# =====================================================================
# CONSTANTS
# =====================================================================

PICTURES = 3                        # an answer is given after so many pictures, also when it was ready sooner
PATIENCE = 200                      # no question of this file takes more pictures than this
TURNS_S = 1e-5                      # the two threads take turns this often (s): much oftener than in a drive, to see in a second what happens there once in some laps
BEGAN_S, EVERY_S, LAP_N = 1000.0, 0.04, 500     # a warm-up lap: when it began, and so many pictures 0.04 seconds apart (s)
SITS = 0.068, -0.004, 0.001, 1.0    # a made-up answer to "how does the camera sit?": tilt, roll, how unsure (radians), how much longer the way is. Higher than usual: the first time a lower one is not believed

# =====================================================================
# THE WORK (functions of this file, because their names are sent to the other process)
# =====================================================================


def twice(number: int) -> Generator[None, None, int]:
    """A small piece of work: it stops once in between, as the long ones do. Returns the number times two."""
    yield
    return 2 * number


def camera_sits(_lens: list, seen, _hope: tuple) -> Generator[None, None, tuple]:
    """Takes the place of race_driver.how_it_sits(), which needs the pictures of a real drive. Returns the made-up answer SITS and what the car has seen."""
    yield
    return *SITS, seen


# =====================================================================
# PUBLIC
# =====================================================================


class QuestionTest(unittest.TestCase):
    """Two questions cross. Each of them must get its own answer (R3, R7)."""

    def test_tc_cor_1_only_its_own_answer(self) -> None:
        """TC-COR-1: something else is asked while the driver waits for an answer. It does not take the wrong one, it asks once more and gets its own."""
        driver = race_driver.RaceDriver()
        waits = driver.calculate(PICTURES, twice, 21)
        next(waits)
        driver.core.ask(1, twice, 100)                              # another question comes in between
        self.assertEqual((42,), until_done(waits))

    def test_tc_cor_2_no_crash_in_the_warm_up(self) -> None:
        """TC-COR-2: the driver has asked how the camera sits, and before the answer comes it asks if the car has come round. It must not take the second answer for the first one.

        Race Car 10 did: ValueError in learn_tilt(), and a mistake in the program stops the car.
        """
        with mock.patch.object(race_driver, "how_it_sits", camera_sits):
            driver = race_driver.RaceDriver()
            driver.survey.add(1000.0, 0.0, 0.0, [])                 # one picture, without a dash
            driver.film, waits = deque(), driver.learn_tilt(False)  # as learn_road() begins it
            next(waits)
            driver.core.ask(1, race_driver.come_round, driver.survey.light())
            until_done(waits)
        self.assertAlmostEqual(SITS[0], lane.LENS[4])

    def test_tc_cor_6_question_about_the_lap(self) -> None:
        """TC-COR-6: the other way round: the driver has asked if the car has come round, and before the answer comes the next path is asked for. It must not take that answer, and asks again later."""
        driver = race_driver.RaceDriver()
        driver.core.ask(1, race_driver.come_round, driver.survey.light())
        driver.asked = driver.core.job
        driver.core.ask(1, twice, 21)
        driver.learn_road(1000.0, [], None, None)                   # the next picture
        self.assertFalse(driver.asked)

    def test_tc_cor_3_old_answer_in_the_pipe(self) -> None:
        """TC-COR-3: the other process still holds out the answer to an older question. The driver throws it away and waits for its own."""
        here, there = mp.Pipe()
        asks = core.Core(here)
        asks.ask(1, twice, 1)
        old = there.recv_bytes()                                    # the other process begins with the first question
        asks.ask(1, twice, 2)
        there.send((int.from_bytes(old[:4], "big"), core.done(old[4:])))
        self.assertIsNone(asks.answer(), "it took the answer to the question before")
        new = there.recv_bytes()
        there.send((int.from_bytes(new[:4], "big"), core.done(new[4:])))
        self.assertEqual((4,), until_there(asks))

    def test_tc_cor_4_other_process_gone(self) -> None:
        """TC-COR-4: the other process dies while it works: the driving process does the work itself, a bit with every picture, and the car can drive on."""
        here, there = mp.Pipe()
        asks = core.Core(here, list(lane.LENS))
        asks.ask(1, twice, 21)
        there.recv_bytes()
        there.close()
        self.assertEqual((42,), until_there(asks))


class TwoThreadsTest(unittest.TestCase):
    """One thread looks at the pictures, the other one sends commands meanwhile. Both use the list of the commands (R7)."""

    def test_tc_cor_5_commands_come_while_it_looks_back(self) -> None:
        """TC-COR-5: at the end of the warm-up lap the driver goes through all commands of the lap to find the circles in it, and the other thread adds new ones. Nothing may crash: a mistake in the program stops the car."""
        driver, done, often = race_driver.RaceDriver(), threading.Event(), sys.getswitchinterval()
        for k in range(LAP_N):
            driver.lane.command(BEGAN_S + k * EVERY_S, 0x00, 0x9C)

        def hands() -> None:
            """The other thread, as in race_car.py: it sends the last command again and again."""
            while not done.is_set():
                driver.lane.command(BEGAN_S + LAP_N * EVERY_S, 0x00, 0x9C)

        sys.setswitchinterval(TURNS_S)
        other = threading.Thread(target=hands)
        other.start()
        try:
            for k in range(LAP_N):
                driver.full_lock(BEGAN_S + k * EVERY_S, k * EVERY_S, 0.0, 0.0)
                driver.lane.car.back(BEGAN_S + k * EVERY_S)
        finally:
            done.set()
            other.join()
            sys.setswitchinterval(often)


# =====================================================================
# HELPERS
# =====================================================================


def until_done(waits) -> object:
    """Goes on with a waiting function, once for every picture, until it is done. Returns what it returns."""
    for _ in range(PATIENCE):
        try:
            next(waits)
        except StopIteration as end:
            return end.value
    raise TimeoutError("it still waits")


def until_there(asks: core.Core) -> tuple:
    """Asks for the answer once for every picture. Returns it."""
    for _ in range(PATIENCE):
        answer = asks.answer()
        if answer is not None:
            return answer
    raise TimeoutError("no answer")


if __name__ == "__main__":
    unittest.main()
