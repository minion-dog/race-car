"""QR Bridges without the car: the same program, window and keys, but the room is drawn and the car is computed. For everybody who wants to see it before the cards are printed.
Every start is another room, and the four cards of the ring stand a bit differently. The commands go to this laptop only, never to a real car, and an open Race Car window stays open.
SIMULATION: what is seen here is no result of the real car. The word is in every picture, also in the recorded films."""
import math
import socket
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "demo" if (HERE / "demo" / "world.py").exists() else HERE / "tests")]
given, sys.argv = sys.argv, ["bridges.py", "a drawn room", "127.0.0.1", "9"]             # race_car.py reads them when it is imported: from here on it knows only this laptop
import bridges  # noqa: E402

sys.argv = given
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import world  # noqa: E402

PICTURE_S, STEP_S = 1 / 29, 0.01         # a new picture every so many seconds, if the laptop can draw that fast; the car is computed in such steps
SIZE = 440.0, 440.0                      # the room (cm)


class World(threading.Thread):
    """Takes the place of the camera: it moves the computed car as the last command says, in real time, and draws what the camera of the car would see"""

    def __init__(self, command, cards: list, start: tuple, seed: int):
        """command(): the last two bytes for steering and throttle. cards, start: as in world.Drive"""
        super().__init__(daemon=True)
        self.command, self.drive = command, world.Drive(cards, start, seed, pictures=True, room=world.Room(seed, SIZE))
        self.drive.eye = world.Eye(coarse=2)
        self.img, self.t, self.n, self.on, self.ended, self.fresh = None, 0.0, 0, True, False, threading.Event()      # what bridges.py asks a camera for
        self.blind, self.nearest = False, 99.0                                            # blind: no more pictures come; nearest: the least room there was between car and card (cm)

    def run(self) -> None:
        """Until the program ends"""
        done = time.perf_counter()
        while self.on:
            begun = time.perf_counter()
            for _ in range(min(int((begun - done) / STEP_S), 50)):
                self.drive.car = world.car_model.step(self.drive.car, *self.command(), STEP_S)
                done += STEP_S
            done, self.nearest = max(done, begun - STEP_S), min(self.nearest, self.drive.room_left())
            if not self.blind:
                img = self.drive.picture()
                cv2.putText(img, "SIMULATION", (505, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                self.img, self.t = img, time.perf_counter()
                self.n += 1
                self.fresh.set()
            time.sleep(max(begun + PICTURE_S - time.perf_counter(), 0.001))


class Ear(threading.Thread):
    """Takes the place of the car: hears the commands"""

    def __init__(self):
        """Listens on a free port of this laptop"""
        super().__init__(daemon=True)
        self.socket, self.last = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (0x80, 0x80)
        self.socket.bind(("127.0.0.1", 0))
        self.start()

    def run(self) -> None:
        """Until the program ends"""
        while True:
            try:
                p = self.socket.recv(64)
            except ConnectionResetError:
                continue
            except OSError:
                return
            self.last = p[9], p[10]


def main() -> None:
    """A room by chance with a ring of four cards, and in it the whole program"""
    seed, ear = int(time.time()) % 100000, Ear()
    rng = np.random.default_rng(seed)
    cards, start = world.ring(rng.uniform(80, 110), str(rng.choice(("LEFT", "RIGHT"))), rng)
    room = World(lambda: ear.last, cards, start, seed)
    room.start()
    bridges.TITLE = bridges.rc.TITLE = "QR Bridges SIMULATION"
    bridges.KEYS = "SIMULATION, not the real car.   " + bridges.KEYS
    bridges.rc.CAR, bridges.rc.Camera = ear.socket.getsockname(), lambda *_: room
    try:
        bridges.main()
    finally:
        room.on = False
        print("Simulation: room %d, at least %.0f cm between the car and the cards" % (seed, math.floor(max(room.nearest, 0))), flush=True)
        ear.socket.close()


if __name__ == "__main__":
    main()
