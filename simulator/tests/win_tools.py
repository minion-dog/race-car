"""Tools for the window tests: a fake car on 127.0.0.1, keys, X and pictures of the window of the program. Nothing goes to the real car."""
import ctypes, os, socket, subprocess, sys, threading, time
from ctypes import wintypes
import site; site.addsitedir(site.getusersitepackages()); sys.dont_write_bytecode = True
import cv2, numpy as np

TITLE, NAMES = os.environ.get("TEST_TITLE", "Race Car 12"), r"(race_app|race_car|line_car|car_lab|car_check|car_poke|car_test|beginner_car)\w*\.py"
FILM = ""                                                          # only the tests of the race window need a film
u, g, k = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32"), ctypes.WinDLL("kernel32")
H = ctypes.c_void_p
for f, args, res in ((u.PostMessageW, [H, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t], ctypes.c_int), (u.PostMessageA, [H, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t], ctypes.c_int), (u.PrintWindow, [H, H, ctypes.c_uint], ctypes.c_int), (u.GetDC, [H], H), (u.ReleaseDC, [H, H], ctypes.c_int),
                     (u.SetWindowPos, [H, H] + [ctypes.c_int] * 4 + [ctypes.c_uint], ctypes.c_int), (u.ShowWindow, [H, ctypes.c_int], ctypes.c_int), (u.IsIconic, [H], ctypes.c_int), (u.GetClientRect, [H, H], ctypes.c_int), (k.OpenProcess, [ctypes.c_uint, ctypes.c_int, ctypes.c_uint], H), (k.TerminateProcess, [H, ctypes.c_uint], ctypes.c_int),
                     (g.CreateCompatibleDC, [H], H), (g.CreateCompatibleBitmap, [H, ctypes.c_int, ctypes.c_int], H), (g.SelectObject, [H, H], H), (g.DeleteObject, [H], ctypes.c_int), (g.DeleteDC, [H], ctypes.c_int),
                     (g.GetDIBits, [H, H, ctypes.c_uint, ctypes.c_uint, H, H, ctypes.c_uint], ctypes.c_int)):
    f.argtypes, f.restype = args, res
OTHERS = set()                                                                    # car programs of the student that were open before the test: they are left alone (TEST_BESIDE=1, only with a copy that has another door)
got = []                                                                          # every packet: (time, sender, steer, throttle, right packet?, perf_counter)


def ear(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20); s.bind(("127.0.0.1", port))

    def listen():
        while True:
            try: p, who = s.recvfrom(64)
            except OSError: continue
            got.append((time.time(), who[1], p[9], p[10], len(p) == 16 and p[:9] == bytes.fromhex("ca47d5000000000066") and p[11:14] == bytes.fromhex("800000") and p[14] == p[9] ^ p[10] ^ p[11] and p[15] == 0x99, time.perf_counter()))
    threading.Thread(target=listen, daemon=True).start()


def programs(match=NAMES):
    """{process number: command line} of the python programs whose command line has one of these words"""
    cmd = "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'py*' -and $_.CommandLine -match '%s' } | ForEach-Object { '{0}#{1}' -f $_.ProcessId, $_.CommandLine }" % match
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout
    return {int(q.split("#")[0]): q.split("#", 1)[1] for q in out.splitlines() if "#" in q and int(q.split("#")[0]) not in OTHERS}


def alive(pid):
    h = k.OpenProcess(0x1000, 0, pid)
    if not h: return False
    code = wintypes.DWORD(); k.GetExitCodeProcess(H(h), ctypes.byref(code)); k.CloseHandle(H(h))
    return code.value == 259


def children(pid):
    """Process numbers of the python programs that this program has started"""
    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("a", wintypes.DWORD), ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t), ("b", wintypes.DWORD), ("threads", wintypes.DWORD), ("parent", wintypes.DWORD), ("c", wintypes.LONG), ("d", wintypes.DWORD), ("name", ctypes.c_wchar * 260)]
    k.CreateToolhelp32Snapshot.restype = H
    s, e, out = k.CreateToolhelp32Snapshot(2, 0), Entry(), []
    e.size = ctypes.sizeof(Entry); more = k.Process32FirstW(H(s), ctypes.byref(e))
    while more:
        if e.parent == pid and e.name.lower().startswith("py"): out.append(e.pid)
        more = k.Process32NextW(H(s), ctypes.byref(e))
    k.CloseHandle(H(s))
    return out


def free():
    """Tests must never close a car program of the student: is one open?"""
    busy = programs()
    if os.environ.get("TEST_BESIDE"): OTHERS.update(busy); print("left alone: %s" % busy); return
    if busy: sys.exit("a car program is open, test not started: %s" % busy)


def windows():
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(h, _):
        t, c, p = ctypes.create_unicode_buffer(200), ctypes.create_unicode_buffer(200), wintypes.DWORD()
        u.GetWindowTextW(h, t, 200); u.GetClassNameW(h, c, 200); u.GetWindowThreadProcessId(h, ctypes.byref(p))
        found.append((h, p.value, t.value, c.value))
        return True
    u.EnumWindows(each, 0)
    return found


def window(title=TITLE):
    """(window, process number) of the program's picture window"""
    return next(((q[0], q[1]) for q in windows() if q[2] == title and "HighGUI" in q[3]), None)


def wait_window(title=TITLE, seconds=25):
    t = time.time()
    while time.time() - t < seconds:
        w = window(title)
        if w:
            if u.IsIconic(w[0]): u.ShowWindow(w[0], 4)
            u.SetWindowPos(w[0], 1, 0, 0, 0, 0, 0x13)             # behind all other windows, do not take the keyboard
            return w
        time.sleep(0.05)
    print("NO WINDOW CAME"); return (None, 0)


def press(w, ch):
    """A letter, or the number of a key without a letter (arrows, F5 ...). Hebrew letters arrive as Windows gives them to this window (measured with the real Hebrew keyboard: G = F2, T = E0, Q = /)."""
    if isinstance(ch, int): u.PostMessageW(w[0], 0x0100, ch, 0); u.PostMessageW(w[0], 0x0101, ch, 0xC0000001 - (1 << 32))
    else: u.PostMessageA(w[0], 0x0102, ch.encode("cp1255")[0], 0)
    return time.time()


def press_x(w):
    """What Windows does when the X in the corner is clicked"""
    u.PostMessageW(w[0], 0x0112, 0xF060, 0)
    return time.time()


def photo(w, file, small=1.0, hidden=True):
    """The window as it looks now, not what the program thinks it draws"""
    w = window() or w; r = wintypes.RECT(); u.GetClientRect(w[0], ctypes.byref(r)); W, HH = r.right, r.bottom
    if not W: return "the window is minimized or gone"
    dc = u.GetDC(w[0]); m = g.CreateCompatibleDC(dc); b = g.CreateCompatibleBitmap(dc, W, HH); old = g.SelectObject(m, b)
    ok = u.PrintWindow(w[0], m, 1 if hidden else 3); g.SelectObject(m, old)
    head = np.zeros(10, np.int32); head[0], head[1], head[2], head[3] = 40, W, -HH, 1 | 32 << 16
    a = np.zeros((HH, W, 4), np.uint8); g.GetDIBits(m, b, 0, HH, a.ctypes.data, head.ctypes.data, 0)
    g.DeleteObject(b); g.DeleteDC(m); u.ReleaseDC(w[0], dc)
    a = a[:, :, :3]
    cv2.imwrite(str(file), a if small == 1.0 else cv2.resize(a, None, fx=small, fy=small, interpolation=cv2.INTER_AREA))
    return "%d x %d%s" % (W, HH, "" if ok and a.any() else "   EMPTY")


def after(t, name, until=None):
    """What the car hears after this moment. Good: no throttle later than 150 ms, and at least three STOP."""
    until = until or time.time()
    before, q = [p for p in got if t - 1.0 < p[0] < t], [p for p in got if t < p[0] < until]
    gas, stop = [p for p in q if p[3] > 0x80], [p for p in q if p[3] == 0x80]
    drove = any(p[3] > 0x80 for p in before)
    good = bool((not gas or gas[-1][0] - t < 0.15) and len(stop) >= 3)
    print("  %-26s %s last throttle %3.0f ms after, first STOP %3.0f ms after, %3d STOP, last packet %4.0f ms after  %s" % (
        name, "drove," if drove else "stood,", 1e3 * (gas[-1][0] - t) if gas else 0, 1e3 * (stop[0][0] - t) if stop else -1, len(stop), 1e3 * (q[-1][0] - t) if q else 0, "good" if good else "BAD"))
    return good


def rate(a, b, name):
    """Commands between two moments (time.time)"""
    t = np.array([q[0] for q in got if a < q[0] < b])
    if len(t) < 3: print("  %-34s no commands" % name); return
    d = 1e3 * np.diff(t)
    print("  %-34s %4.1f commands a second, gap median %.0f ms, 99 %% %.0f, longest %.0f ms, senders %d" % (name, len(t) / (b - a), np.median(d), np.quantile(d, .99), d.max(), len({q[1] for q in got if a < q[0] < b})))


def right_pictures(folder, film):
    """Is picture k of original.mp4 really the picture that line k of drive.csv names? The film is the camera, so its numbers are known."""
    import csv
    rows = [int(r["frame"]) for r in csv.DictReader(open(folder / "drive.csv", encoding="utf-8"))]
    small = lambda q: cv2.resize(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (80, 45), interpolation=cv2.INTER_AREA).astype(np.int16)
    a, b, F, wrong = cv2.VideoCapture(film), cv2.VideoCapture(str(folder / "original.mp4")), [], []
    while len(F) < max(rows) + 90 and a.isOpened():
        ok, q = a.read()
        if not ok: break
        F.append(small(q))
    F = np.array(F)
    for i, n in enumerate(rows):
        ok, q = b.read()
        if not ok: break
        best = int(np.abs(F - small(q)).mean((1, 2)).argmin()) + 1
        if abs(best - n) > 2: wrong.append((i, n, best))
    return len(rows), wrong


def sheet(files, out, wide=2, size=(960, 480)):
    P = [cv2.resize(cv2.imread(str(q)), size, interpolation=cv2.INTER_AREA) for q in files]; P += [np.zeros_like(P[0])] * (-len(P) % wide)
    cv2.imwrite(str(out), np.vstack([np.hstack(P[i:i + wide]) for i in range(0, len(P), wide)]))

# THE LOCK: a program with the student's own door (47123) would close the student's open window. No test starts it.
import pathlib as _p, sys as _s
for _a in _s.argv[1:]:
    _f = _p.Path(_a) / "race_car.py"
    if _f.is_file() and "47123" in _f.read_text(encoding="utf-8"): _s.exit("LOCKED: %s has the student's door, make a copy with beside.ps1 first" % _a)
