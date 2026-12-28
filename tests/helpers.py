"""What several test files need: the paths of the project, a fake car, and a way to start the real program without a visible window.

Every test file begins with "import helpers". After that the files in race_car/ and sim/ can be imported.
Nothing here ever talks to a real car: the only address in the tests is 127.0.0.1, this laptop itself."""

import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "race_car"
sys.path[:0] = [str(PROGRAM), str(ROOT / "sim")]

arguments, sys.argv = sys.argv, ["race_car.py", "no camera", "127.0.0.1", "9"]      # race_car.py reads them when it is imported: never the real car
import race_car  # noqa: E402

sys.argv = arguments

# =====================================================================
# CONSTANTS
# =====================================================================

STOP = 0x80                         # the middle: wheels straight, throttle off
HEAD = bytes.fromhex("ca47d5000000000066")                      # bytes 0 to 8 of every command
STEER, GAS, MIDDLE, CHECK = 9, 10, 11, 14                       # bytes that matter: steering, throttle, always 0x80, checksum
MOST_GAS = 0xC8                     # NFR-12: more throttle than this the program never gives. It was 0xB4 until Race Car 12, the last throttle that was measured. With a weak battery the car could not
                                    # reach its planned speed with it. When it may take more, and that a strong car never does: TC-THR-3 and TC-THR-4
LEAST_BACK = 8                      # with this much throttle or less, forwards or backwards, the motor does nothing (bytes from the middle)
MOST_BACK = 0x5C                    # and backwards never more than this: it is as strong as 0xA4 forwards
DOOR = "47123"                      # the port with which race_car.py finds out if another car program is open
OLD_S = 0.45                        # NFR-9: no new picture for this long, then the throttle is off. It was 0.3 s until 27 Dec, before we had measured how long the car's WiFi pauses in
                                    # a good drive: up to 0.36 s. Throttle off is a hard brake for this car, so a pause must not do it
START_S = 20.0                      # so long the program may need until its first command arrives (a slow laptop)
LAST_LINES = 'if __name__ == "__main__":'                       # what follows here in race_car.py starts the program

# =====================================================================
# THE FAKE CAR
# =====================================================================


class Heard(NamedTuple):
    """One command that arrived at the fake car."""

    time: float                     # time.perf_counter(), the same clock in all programs on this laptop
    packet: bytes
    sender: int                     # port of the program that sent it

    @property
    def steer(self) -> int:
        """Returns the steering byte: 0x80 = straight, less = left, more = right."""
        return self.packet[STEER]

    @property
    def gas(self) -> int:
        """Returns the throttle byte: 0x80 = off, more = forwards, less = backwards."""
        return self.packet[GAS]


class FakeCar:
    """Listens on this laptop like the car does and remembers everything that it hears."""

    def __init__(self) -> None:
        """Opens a free port."""
        self.heard: list[Heard] = []
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.socket.bind(("127.0.0.1", 0))
        self.address = self.socket.getsockname()
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self) -> None:
        """Runs in the background until the port is closed."""
        while True:
            try:
                packet, sender = self.socket.recvfrom(64)
            except ConnectionResetError:                            # Windows tells us that a sender is gone
                continue
            except OSError:
                return
            self.heard.append(Heard(time.perf_counter(), packet, sender[1]))

    def between(self, begin: float, end: float = float("inf")) -> list[Heard]:
        """Returns the commands that arrived between two moments."""
        return [q for q in self.heard if begin <= q.time < end]

    def wait_for(self, seconds: float, what) -> bool:
        """Waits until a command arrives for which what(command) is true. Returns False when none came in time."""
        n, end = len(self.heard), time.perf_counter() + seconds
        while time.perf_counter() < end:
            if any(what(q) for q in self.heard[n:]):
                return True
            time.sleep(0.005)
        return False

    def close(self) -> None:
        """Closes the port."""
        self.socket.close()


def is_right(packet: bytes) -> bool:
    """Checks one command, written down from the protocol of the car and not taken from race_car.py."""
    checksum = 0
    for k in (STEER, GAS, MIDDLE):
        checksum ^= packet[k]
    return len(packet) == 16 and packet[:9] == HEAD and packet[MIDDLE:CHECK] == b"\x80\x00\x00" and packet[CHECK] == checksum and packet[15] == 0x99


# =====================================================================
# THE REAL PROGRAM, HIDDEN
# =====================================================================


class Program:
    """The whole program: window, driving process and all. It plays a film instead of the camera and talks to a fake car.

    It runs in a temporary copy, so its recordings do not land in the project. In the copy the number of the "door" is another one:
    otherwise a test would close a car program that is open on this laptop.
    """

    def __init__(self, folder: Path, film: Path, car: FakeCar, door: int, warm_up: float = race_car.WARM_S, race: float = race_car.RACE_S) -> None:
        """Starts the program. folder: a new, empty folder. warm_up, race: the longest warm-up lap and the length of a race (s), only shorter to save time in the tests."""
        for file in PROGRAM.glob("*.py"):
            shutil.copyfile(file, folder / file.name)
        text = (folder / "race_car.py").read_text(encoding="utf-8")
        text = replaced(text, DOOR, str(door))
        text = replaced(text, LAST_LINES, f"WARM_S, RACE_S = {warm_up}, {race}\n\n\n{LAST_LINES}")
        (folder / "race_car.py").write_text(text, encoding="utf-8")
        self.folder, self.car, self.hand = folder, car, ("127.0.0.1", free_port())
        self.output = open(folder / "output.txt", "w+", encoding="utf-8")
        command = [sys.executable, str(ROOT / "tests" / "hidden_run.py"), str(self.hand[1]), race_car.TITLE,
                   str(folder / "race_car.py"), str(film), *map(str, car.address)]
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self.output, stderr=self.output, creationflags=subprocess.CREATE_NO_WINDOW)

    def press(self, key: str) -> float:
        """Presses a key in the hidden window. Returns the moment."""
        return self.order("key " + key)

    def click_x(self) -> float:
        """Clicks the X of the hidden window. Returns the moment."""
        return self.order("x")

    def order(self, text: str) -> float:
        """Sends one order to hidden_run.py."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(text.encode(), self.hand)
        return time.perf_counter()

    def ended(self, seconds: float) -> bool:
        """Waits until the program is closed. Returns False when it is still open after so many seconds."""
        try:
            self.process.wait(seconds)
            return True
        except subprocess.TimeoutExpired:
            return False

    def said(self) -> str:
        """Returns what the program printed."""
        return (self.folder / "output.txt").read_text(encoding="utf-8", errors="replace")

    def drives(self) -> list[Path]:
        """Returns the folders with the recordings that are finished, the first drive first."""
        return sorted(q.with_suffix("") for q in (self.folder / "Drives").glob("*.zip"))

    def close(self) -> None:
        """Ends the program, if it is still open, with everything that it started."""
        if self.process.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True, check=False)
            self.process.wait(5)
        self.output.close()


# =====================================================================
# HELPERS
# =====================================================================


def replaced(text: str, old: str, new: str) -> str:
    """Replaces a piece of the program text. Raises ValueError when it is not there, so a test never runs the unchanged program by mistake."""
    if old not in text:
        raise ValueError(f"race_car.py was changed, the tests must be adapted: {old!r} is not in it")
    return text.replace(old, new)


def car_program_open() -> bool:
    """Returns True when a car program is open on this laptop: it holds the door."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.bind(("127.0.0.1", int(DOOR)))
            return False
        except OSError:
            return True


def free_port() -> int:
    """Returns a port that nobody uses."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
