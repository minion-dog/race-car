"""Starts the real program, but its window opens on a second Windows desktop that nobody sees. Only for the tests.

    python hidden_run.py <port for orders> <title of the window> <race_car.py> <film> <address of the car> <port of the car>

Orders come as UDP messages on 127.0.0.1: "key G" presses a key, "key space" the space bar, "x" clicks the X of the window."""

import ctypes
import os
import runpy
import socket
import sys
import threading
import time
from pathlib import Path

# =====================================================================
# CONSTANTS
# =====================================================================

ALL_RIGHTS = 0x10000000             # GENERIC_ALL: this desktop is ours
WM_CHAR, WM_SYSCOMMAND, SC_CLOSE = 0x0102, 0x0112, 0xF060       # what Windows sends for a key and for a click on the X
NAMES = {"space": " ", "enter": "\r"}

# =====================================================================
# PUBLIC
# =====================================================================


def main() -> None:
    """Moves this program to a hidden desktop of its own and runs race_car.py there."""
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.CreateDesktopW.restype = ctypes.c_void_p
    user.FindWindowW.restype = ctypes.c_void_p
    user.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    desktop = ctypes.c_void_p(user.CreateDesktopW("race_car_test_%d" % os.getpid(), None, None, 0, ALL_RIGHTS, None))
    if not user.SetThreadDesktop(desktop):
        sys.exit("no hidden desktop: error %d" % ctypes.get_last_error())
    threading.Thread(target=obey, args=(user, desktop, int(sys.argv[1]), sys.argv[2]), daemon=True).start()
    sys.argv = sys.argv[3:]
    sys.path.insert(0, str(Path(sys.argv[0]).parent))
    runpy.run_path(sys.argv[0], run_name="__main__")


def obey(user: ctypes.WinDLL, desktop: ctypes.c_void_p, port: int, title: str) -> None:
    """Waits for orders and gives them to the window as Windows would do it.

    They do not come on the standard input: on Windows a thread that waits there holds up every other thread that loads a library.
    """
    user.SetThreadDesktop(desktop)                                  # a message only reaches windows on the desktop of the sender
    orders = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    orders.bind(("127.0.0.1", port))
    while True:
        order, _, name = orders.recv(64).decode().partition(" ")
        window = find_window(user, title)
        if order == "key":
            user.PostMessageW(window, WM_CHAR, ord(NAMES.get(name, name)), 0)
        elif order == "x":
            user.PostMessageW(window, WM_SYSCOMMAND, SC_CLOSE, 0)


# =====================================================================
# HELPERS
# =====================================================================


def find_window(user: ctypes.WinDLL, title: str) -> ctypes.c_void_p:
    """Waits until the window is there and returns it."""
    while True:
        window = user.FindWindowW(None, title)
        if window:
            return ctypes.c_void_p(window)
        time.sleep(0.02)


if __name__ == "__main__":
    main()
