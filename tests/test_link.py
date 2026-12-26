"""The link to the car (TC-LNK): do the right bytes leave the laptop? race_car.py talks to a fake car on 127.0.0.1, never to a real one.

The driving process of the program runs alone here, without its window, and a scripted driver takes the place of the real one.
So the test knows which command must arrive and when.

Run only this file:  python -m unittest discover -s tests -p test_link.py -v
"""

import multiprocessing as mp
import tempfile
import time
import unittest
from multiprocessing import shared_memory
from pathlib import Path

import cv2
import numpy as np

import helpers
from helpers import START_S, STOP, FakeCar, is_right, race_car

# =====================================================================
# CONSTANTS
# =====================================================================

STOP_COMMAND = bytes.fromhex("ca47d500000000006680808000008099")   # written down from the protocol of the car
SCRIPT = [(steer, STOP + k % 0x35) for k, steer in enumerate(range(0, 256, 5))]      # the whole range of the steering, throttle from off to the most
DRIVE_S = 2.5                       # long enough for the whole script
SILENCE_S = 0.25                    # the car must never hear nothing for longer than this
STOPS_WITHIN_S = 0.15               # after the end of the window no throttle may come later than this

# =====================================================================
# THE SCRIPTED DRIVER
# =====================================================================


class ScriptedDriver:
    """Takes the place of race_driver.RaceDriver and gives the commands of SCRIPT, one after the other."""

    def __init__(self, gear: int = 3, auto: bool = False, core=None) -> None:
        """Begins at the first command of the script. The gear and the second processor core are not used."""
        self.next = iter(SCRIPT)
        self.marks, self.walls, self.laps, self.info = [], None, 0.0, {}

    def act(self, t: float) -> tuple[int, int, str]:
        """Returns the next command of the script, after the last one always STOP."""
        return *next(self.next, (STOP, STOP)), "SCRIPT"

    def nothing(self, *_) -> None:
        """Does what this driver does with pictures and orders: nothing."""

    wait = see = start = stop = forget = set_gear = automatic = seen_map = nothing


def drive_with_script(*arguments) -> None:
    """Runs the driving process of the program with the scripted driver. A function of this file, because Windows starts it in a new process."""
    race_car.RaceDriver = ScriptedDriver
    race_car.drive(*arguments)


# =====================================================================
# PUBLIC
# =====================================================================


class LinkTest(unittest.TestCase):
    """What the car hears."""

    @classmethod
    def setUpClass(cls) -> None:
        """Lets the driving process play the script once, and then closes the connection to its window in the middle of the drive."""
        cls.folder = tempfile.TemporaryDirectory()
        film = Path(cls.folder.name) / "grey.mp4"
        grey_film(film)
        cls.car = FakeCar()
        ring = shared_memory.SharedMemory(create=True, size=race_car.RING * 360 * 640 * 3)
        window, ears = mp.Pipe()
        cls.process = mp.Process(target=drive_with_script, args=(ears, mp.Queue(), ring.name, str(film), True, cls.car.address, None), daemon=True)
        cls.process.start()
        cls.ready = cls.car.wait_for(START_S, lambda q: True)
        time.sleep(0.5)
        cls.go = time.perf_counter()
        window.send(("go", False))
        time.sleep(DRIVE_S)
        cls.gone = time.perf_counter()
        window.close()
        cls.process.join(8)
        ring.close()
        ring.unlink()

    @classmethod
    def tearDownClass(cls) -> None:
        """Ends what is still open."""
        if cls.process.is_alive():
            cls.process.terminate()
            cls.process.join(5)
        cls.car.close()
        cls.folder.cleanup()

    def test_tc_lnk_1_stop_command(self) -> None:
        """TC-LNK-1: stop_car() sends the stop command of the protocol, more than once because a packet can get lost."""
        car, address = FakeCar(), race_car.CAR
        try:
            race_car.CAR = car.address
            race_car.stop_car()
            time.sleep(0.1)
        finally:
            race_car.CAR = address
            car.close()
        self.assertGreaterEqual(len(car.heard), 3)
        self.assertEqual({STOP_COMMAND}, {q.packet for q in car.heard})

    def test_tc_lnk_2_every_packet_is_right(self) -> None:
        """TC-LNK-2: every packet has 16 bytes, the right beginning and end, and a checksum over steering, throttle and byte 11."""
        self.assertTrue(self.ready, "the driving process sent nothing")
        wrong = [q.packet.hex() for q in self.car.heard if not is_right(q.packet)]
        self.assertEqual([], wrong)

    def test_tc_lnk_3_commands_arrive_unchanged(self) -> None:
        """TC-LNK-3: what the driver decides is what the car hears: the same steering, the same throttle, in the same order."""
        heard = [(q.steer, q.gas) for q in self.car.between(self.go, self.gone)]
        while heard and heard[0] == (STOP, STOP):                   # the program was still standing
            heard.pop(0)
        self.assertEqual(SCRIPT, heard[:len(SCRIPT)])

    def test_tc_lnk_4_never_silent(self) -> None:
        """TC-LNK-4: from the first command to the last the car hears something all the time, also while the program only stands ready."""
        times = [q.time for q in self.car.between(0, self.gone)]
        self.assertGreater(len(times), 20 * DRIVE_S)
        self.assertLess(max(b - a for a, b in zip(times, times[1:])), SILENCE_S)

    def test_tc_lnk_5_window_gone(self) -> None:
        """TC-LNK-5: the window program dies in the middle of a drive: the driving process stops the car and ends (R7)."""
        after = self.car.between(self.gone)
        self.assertEqual([], [q for q in after if q.gas != STOP and q.time > self.gone + STOPS_WITHIN_S])
        self.assertGreaterEqual(sum(q.packet == STOP_COMMAND for q in after), 3)
        self.assertFalse(self.process.is_alive())


# =====================================================================
# HELPERS
# =====================================================================


def grey_film(file: Path) -> None:
    """Writes a film of grey pictures: the program only gives throttle while pictures come."""
    film = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), 26, (640, 360))
    for _ in range(int(26 * (DRIVE_S + 3))):
        film.write(np.full((360, 640, 3), 128, np.uint8))
    film.release()


if __name__ == "__main__":
    unittest.main()
