"""The link to the car (TC-LNK): do the right bytes leave the laptop? race_car.py talks to a fake car on 127.0.0.1, never to a real one.

The driving process of the program runs alone here, without its window, and a scripted driver takes the place of the real one.
So the test knows which command must arrive and when. A clumsy driver shows what happens when the program itself makes a mistake.

Run only this file:  python -m unittest discover -s tests -p test_link.py -v
"""

import multiprocessing as mp
import tempfile
import threading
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
GENTLE = STOP + 0x18                # the throttle of the clumsy driver
WELL = 20                           # so many pictures it looks at before its first mistake
GIVES_UP_S = 0.5                    # so soon after the first of many mistakes the throttle must be off (s): as soon as without any pictures

# =====================================================================
# TWO DRIVERS FOR THE TEST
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


class ClumsyDriver(ScriptedDriver):
    """Drives straight on. While it looks at a picture something goes wrong, so many times one after the other. After that all is well again."""

    mistakes = 0

    def act(self, t: float) -> tuple[int, int, str]:
        """Returns always the same command."""
        return STOP, GENTLE, "CLUMSY"

    def see(self, *_) -> None:
        """Raises the planted mistake. Its text says when the first one was."""
        self.seen = getattr(self, "seen", 0) + 1
        if self.seen == WELL + 1:
            self.first = time.perf_counter()
        if WELL < self.seen <= WELL + self.mistakes:
            raise ValueError(f"planted at {self.first}")


def drive_with_script(*arguments) -> None:
    """Runs the driving process of the program with the scripted driver. A function of this file, because Windows starts it in a new process."""
    race_car.RaceDriver = ScriptedDriver
    race_car.drive(*arguments)


def drive_with_mistakes(mistakes: int, *arguments) -> None:
    """The same with the clumsy driver."""
    ClumsyDriver.mistakes, race_car.RaceDriver = mistakes, ClumsyDriver
    race_car.drive(*arguments)


class RunningDrive:
    """The driving process with one of these drivers, a grey film for a camera and a fake car. It begins to drive at once."""

    def __init__(self, play, *first) -> None:
        """play: one of the two functions above. first: what it wants to know before everything else."""
        self.folder, self.car, self.said, self.errors = tempfile.TemporaryDirectory(), FakeCar(), mp.Queue(), []
        self.reader = threading.Thread(target=self.listen, daemon=True)
        self.reader.start()
        film = Path(self.folder.name) / "grey.mp4"
        grey_film(film)
        self.ring = shared_memory.SharedMemory(create=True, size=race_car.RING * 360 * 640 * 3)
        self.window, ears = mp.Pipe()
        self.process = mp.Process(target=play, args=(*first, ears, self.said, self.ring.name, str(film), True, self.car.address, None), daemon=True)
        self.process.start()
        self.ready = self.car.wait_for(START_S, lambda q: True)
        time.sleep(0.5)
        self.go = time.perf_counter()
        self.window.send(("go", "race"))
        time.sleep(DRIVE_S)

    def listen(self) -> None:
        """Runs in the background: reads what the driving process tells its window, else that gets stuck on the way, and keeps the mistakes."""
        for kind, *more in iter(self.said.get, None):
            if kind == "error":
                self.errors.append(more[0])

    def window_dies(self) -> None:
        """Closes the connection to the window, as when the window program is gone, and waits for the end of the driving process."""
        self.gone = time.perf_counter()
        self.window.close()
        self.process.join(8)

    def close(self) -> None:
        """Ends what is still open."""
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.said.put(None)
        self.reader.join(5)
        self.ring.close()
        self.ring.unlink()
        self.car.close()
        self.folder.cleanup()


# =====================================================================
# PUBLIC
# =====================================================================


class LinkTest(unittest.TestCase):
    """What the car hears."""

    @classmethod
    def setUpClass(cls) -> None:
        """Lets the driving process play the script once, and then closes the connection to its window in the middle of the drive."""
        cls.drive = RunningDrive(drive_with_script)
        cls.drive.window_dies()
        cls.car, cls.go, cls.gone = cls.drive.car, cls.drive.go, cls.drive.gone

    @classmethod
    def tearDownClass(cls) -> None:
        """Ends what is still open."""
        cls.drive.close()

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
        self.assertTrue(self.drive.ready, "the driving process sent nothing")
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
        self.assertFalse(self.drive.process.is_alive())


class MistakeTest(unittest.TestCase):
    """Something goes wrong in the program itself while the car drives (R7)."""

    def test_tc_lnk_6_mistake_after_mistake(self) -> None:
        """TC-LNK-6: the driver makes a mistake in 20 pictures one after the other: within half a second the throttle is off, the window gets to know why, and the car does not drive on by itself."""
        drive = RunningDrive(drive_with_mistakes, 20)
        self.addCleanup(drive.close)
        drive.window_dies()
        self.assertEqual(1, len(drive.errors), drive.errors)
        self.assertRegex(drive.errors[0], "^ValueError: planted at ")
        late = drive.car.between(float(drive.errors[0].split()[-1]) + GIVES_UP_S)
        self.assertGreater(len(late), 10)
        self.assertEqual({STOP}, {q.gas for q in late})

    def test_tc_lnk_7_one_mistake(self) -> None:
        """TC-LNK-7: a mistake in a single picture is like a picture that was lost: the car drives on, and the race goes on."""
        drive = RunningDrive(drive_with_mistakes, 1)
        self.addCleanup(drive.close)
        drive.window_dies()
        heard = [q.gas for q in drive.car.between(drive.go, drive.gone)]
        while heard and heard[0] == STOP:                           # the program was still standing
            heard.pop(0)
        self.assertGreater(len(heard), 10 * DRIVE_S)
        self.assertEqual({GENTLE}, set(heard))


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
