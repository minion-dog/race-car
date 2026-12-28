"""Runs a python test on a desktop nobody sees, so that its windows do not bother the student. All output goes to the text file and to the screen.
python -I hidden.py <out.txt> <seconds at most> <script.py> [arguments]"""
import ctypes, os, subprocess, sys
from ctypes import wintypes as W
u, k = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")


class Start(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("a", W.LPWSTR), ("desktop", W.LPWSTR), ("title", W.LPWSTR)] + [("n%d" % i, W.DWORD) for i in range(8)] + [
        ("show", W.WORD), ("b", W.WORD), ("c", ctypes.c_void_p), ("i", ctypes.c_void_p), ("o", ctypes.c_void_p), ("e", ctypes.c_void_p)]


class Info(ctypes.Structure):
    _fields_ = [("process", ctypes.c_void_p), ("thread", ctypes.c_void_p), ("pid", W.DWORD), ("tid", W.DWORD)]


# THE LOCK: a program with the student's own door (47123) would close the student's open window. It is never started from here.
import pathlib
for a in sys.argv[3:]:
    p = pathlib.Path(a) / "race_car.py"
    if p.is_file() and "47123" in p.read_text(encoding="utf-8"): sys.exit("LOCKED: %s has the student's door, make a copy with beside.ps1 first" % a)
out, most, command = sys.argv[1], float(sys.argv[2]), subprocess.list2cmdline([sys.executable, "-I", "-u"] + sys.argv[3:])
u.CreateDesktopW.restype = ctypes.c_void_p
NAME = "car_test_walk_%d" % os.getpid()      # a desktop of its own for every test: two tests on one desktop click into each other's windows
desk = u.CreateDesktopW(NAME, None, None, 0, 0x10000000, None)
if not desk: sys.exit("no second desktop")
s, p = Start(), Info(); s.cb, s.desktop = ctypes.sizeof(Start), NAME
line = ctypes.create_unicode_buffer('cmd.exe /s /c "%s > "%s" 2>&1"' % (command, out))
if not k.CreateProcessW(None, line, None, None, False, 0x08000000, None, None, ctypes.byref(s), ctypes.byref(p)): sys.exit("not started")
k.WaitForSingleObject.argtypes = [ctypes.c_void_p, W.DWORD]
if k.WaitForSingleObject(p.process, int(most * 1000)): subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True); print("took too long, stopped")
print(open(out, encoding="utf-8", errors="replace").read())
