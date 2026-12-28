"""Makes the files of the web version that nobody writes by hand.

    python tools/make_web.py boards                             web/boards.js: seven boards that a computer made up
    python tools/make_web.py ghosts "Race Car 27=race_car" "Race Car 25=<its folder>" ...       web/ghosts.js: one simulated race of every version on every board
    python tools/make_web.py pictures                           the icons and the QR code of the address

SIMULATION. No board of the lab is ever written here (rule R1): KEEP_OUT, and test TC-WEB-6 looks at the finished file.
A ghost: the car stands at the start, drives its warm-up lap (W), stops, and then races for 60 s (G), as on the real board. Its clock starts when it begins to move,
like the clock of the player. All versions get the same car on the same board (the same seed). When one of them leaves the road, the next seed is tried for all of them:
so the ghosts are races that went well, not a comparison of the versions.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
sys.path[:0] = [str(ROOT / "sim")]

# =====================================================================
# CONSTANTS
# =====================================================================

BOARDS = (("oval", "Oval", "oval", 4101), ("bean", "Bean", "bean", 7), ("rectangle", "Rectangle", "rectangle", 3), ("triangle", "Triangle", "triangle", 3),
          ("deep", "Deep bean", "deep bean", 5), ("letter", "Letter L", "L", 5), ("free", "Free shape", "free", 11))        # key, name, shape and seed: the same as in virtual_car/
KEEP_OUT = ("long", "pink", "white1")                               # the boards of the lab
UNIT = 100                                                          # whole numbers of 0.1 mm: 100 = 1 cm. Angles: 1000 = 1 radian
RACE_S, RATE = 60, 10                                               # s, and notes a second
TYRES = (205.0, 245.0)                                              # what the tyres of the real car hold sideways (cm/s2), as in virtual_car/
SEEDS = range(1, 9)
START_CM = 4.0                                                      # so near to the start line the car must stand after its warm-up lap
ADDRESS = "https://minion-dog.github.io/race-car/"
HEAD = "/* Made by tools/make_web.py, please do not change it by hand. SIMULATION. %s */\n"
YELLOW, INK, PAPER = (242, 190, 34), (28, 28, 32), (250, 250, 248)

# =====================================================================
# BOARDS
# =====================================================================


def packed(numbers) -> list[int]:
    """Returns centimetres as whole numbers of 0.1 mm, one after the other."""
    return [int(round(float(q) * UNIT)) for row in numbers for q in row]


def make_boards() -> list[dict]:
    """Returns the seven boards, with a point every centimetre."""
    import boards
    out = []
    for key, name, shape, seed in BOARDS:
        if shape in KEEP_OUT:
            raise ValueError("a board of the lab must not get into the web version: " + shape)
        q = boards.make(seed, shape)
        out.append(dict(key=key, name=name, size=[int(round(float(s) * UNIT)) for s in q["size"]], mid=packed(q["mid"][::2]), left=packed(q["left"][::2]), right=packed(q["right"][::2]),
                        dash=[int(round(float(s) * by)) for row in q["dash"] for s, by in zip(row, (UNIT, UNIT, 1000, UNIT))]))
    return out


def script(name: str, note: str, what) -> str:
    """Returns a file that the page loads with <script> and that node can read too."""
    text = json.dumps(what, separators=(",", ":"))
    return HEAD % note + "(function (all) {\n  all.%s = %s;\n  if (typeof module !== \"undefined\" && module.exports) module.exports = all.%s;\n})(typeof window !== \"undefined\" ? window : globalThis);\n" % (name, text, name)


# =====================================================================
# GHOSTS
# =====================================================================


def one_ghost(folder: str, key: str, seed: int) -> dict:
    """Drives one version in this process: warm-up lap, then the race. Returns its notes, or why there are none."""
    import numpy as np
    sys.path[:0] = [folder]
    import sim
    shape, number = next((s, n) for k, _, s, n in BOARDS if k == key)
    sim.HABITS["grip"] = TYRES
    sim.full_speed()
    board = sim.Board(number, shape)
    import lane
    first, begin, race = list(lane.LENS), 0, None
    for _ in range(6):                                              # where must the warm-up lap begin, so that it ends at the start line?
        lane.LENS[:] = first
        race = sim.Race(board, sim.new_driver(), seed=seed, pull=0.0)
        race.put(begin % board.n)
        race.start(learn=True)
        race.run(90)
        if race.end != "stands still" or race.driven < 0.9 * board.lap:
            return dict(bad="warm-up: " + race.story())
        off = race.place if race.place < board.n / 2 else race.place - board.n
        if abs(off) * board.step <= START_CM:
            break
        begin -= off
    warm = race.t - sim.STILL_S
    race.end, race.still = None, 0.0
    race.start()
    notes, done = [], race.driven
    until = race.t + RACE_S + 4
    while race.t < until and race.end is None:
        notes.append((race.t, race.car["x"], race.car["y"], race.car["th"], race.driven - done, race.car["v"], race.out))
        race.run(0.02)
    q = np.array(notes, float)
    moves = np.nonzero(q[:, 5] > 0.5)[0]
    if not len(moves) or q[-1, 0] - q[moves[0], 0] < RACE_S:
        return dict(bad="race: " + race.story())
    at = q[moves[0], 0] + np.arange(RACE_S * RATE + 1) / RATE
    x, y, th = (np.interp(at, q[:, 0], q[:, i]) for i in (1, 2, 3))
    in_race = (q[:, 0] >= at[0]) & (q[:, 0] <= at[-1])
    way = np.maximum.accumulate(q[:, 4])
    laps = float(np.interp(at[-1], q[:, 0], way)) / board.lap
    whole = [float(np.interp(k * board.lap, way, q[:, 0])) for k in range(int(laps) + 1)]
    whole[0] = at[0]
    outs = int((np.diff(q[in_race, 6]) > 0).sum())
    return dict(laps=round(laps, 3), best=round(min(b - a for a, b in zip(whole, whole[1:])), 2), warm=round(warm, 1), outs=outs, seed=seed, rate=RATE,
                path=[int(round(v)) for row in np.stack([x * UNIT, y * UNIT, th * 1000], 1) for v in row],
                way=[int(round(float(np.interp(t, q[:, 0], q[:, 4])) * UNIT)) for t in at[::RATE]])


def make_ghosts(versions: dict[str, str]) -> dict[str, list]:
    """Drives every version on every board, each race in a process of its own. Returns the ghosts of every board."""
    out: dict[str, list] = {}
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def drive(job: tuple) -> dict:
        """One race in a process of its own."""
        name, folder, key, seed = job
        with tempfile.TemporaryDirectory() as there:
            file = Path(there) / "ghost.json"
            done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", folder, key, str(seed), str(file)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            return dict(name=name, **(json.loads(file.read_text(encoding="utf-8")) if file.exists() else dict(bad=done.stderr[-300:])))

    left = [key for key, *_ in BOARDS]
    with ThreadPoolExecutor(max(1, min(12, (os.cpu_count() or 4) - 6))) as pool:
        for seed in SEEDS:
            jobs = [(name, folder, key, seed) for key in left for name, folder in versions.items()]
            got = dict(zip([(j[2], j[0]) for j in jobs], pool.map(drive, jobs)))
            for key in list(left):
                ghosts = [got[key, name] for name in versions]
                for q in ghosts:
                    print(key, seed, q["name"], q.get("bad") or "%.2f laps, best %.2f s, warm-up %.1f s, off the road %d times" % (q["laps"], q["best"], q["warm"], q["outs"]), flush=True)
                if all("bad" not in q and q["outs"] == 0 for q in ghosts):
                    out[key] = ghosts
                    left.remove(key)
            if not left:
                return out
    raise SystemExit("no clean race of all versions on: " + ", ".join(left))


# =====================================================================
# PICTURES
# =====================================================================


def icon(px: int):
    """Returns the icon: the yellow car from above on a printed road. Everything that matters is within the round part that every phone shows."""
    import numpy as np
    from PIL import Image, ImageDraw
    big = 4 * px
    picture = Image.new("RGB", (big, big), PAPER)
    draw = ImageDraw.Draw(picture)

    def at(u: float, v: float) -> tuple[float, float]:
        """A place of the picture: 0 to 1 from the left and from the top, turned with the road."""
        a = math.radians(-28)
        return big * (0.5 + u * math.cos(a) - v * math.sin(a)), big * (0.5 + u * math.sin(a) + v * math.cos(a))

    def block(u0: float, u1: float, v0: float, v1: float, colour: tuple) -> None:
        """A rectangle that lies along the road."""
        draw.polygon([at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)], fill=colour)

    for side in (-0.36, 0.36):                                      # the two solid lines and the dashes
        block(side - 0.028, side + 0.028, -1, 1, INK)
    for k in np.arange(-1, 1, 0.26):
        block(-0.022, 0.022, k, k + 0.13, INK)
    for u in (-0.205, 0.145):                                       # wheels
        for v in (-0.2, 0.13):
            block(u, u + 0.06, v, v + 0.1, INK)
    block(-0.165, 0.165, -0.29, 0.29, YELLOW)
    block(-0.13, 0.13, -0.12, -0.04, (60, 66, 76))                  # windscreen
    block(-0.095, 0.095, -0.03, 0.2, INK)                           # camera box
    block(-0.14, -0.08, -0.29, -0.265, (255, 255, 255))             # lamps
    block(0.08, 0.14, -0.29, -0.265, (255, 255, 255))
    return picture.resize((px, px), Image.LANCZOS)


def qr_svg(text: str) -> str:
    """Returns a QR code as a drawing: black squares on white, with the empty edge that a phone needs."""
    import cv2
    import numpy as np
    code = cv2.QRCodeEncoder.create().encode(text)
    dark = np.asarray(code) < 128
    rows = np.nonzero(dark.any(1))[0]
    dark = dark[rows[0]:rows[-1] + 1, rows[0]:rows[-1] + 1]
    n = len(dark)
    path = "".join("M%d %dh1v1h-1z" % (x + 4, y + 4) for y in range(n) for x in range(n) if dark[y, x])
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" shape-rendering="crispEdges"><title>%s</title><path fill="#fff" d="M0 0h%dv%dH0z"/><path d="%s"/></svg>\n' % (n + 8, n + 8, text, n + 8, n + 8, path)


# =====================================================================
# MAIN
# =====================================================================


def main(what: str, *more: str) -> None:
    """See the top of this file."""
    WEB.mkdir(exist_ok=True)
    if what == "one":
        folder, key, seed, file = more
        Path(file).write_text(json.dumps(one_ghost(folder, key, int(seed))), encoding="utf-8")
    elif what == "boards":
        (WEB / "boards.js").write_text(script("BOARDS", "Seven boards that a computer made up (sim/boards.py). None of them is a board of the lab.", make_boards()), encoding="utf-8", newline="\n")
    elif what == "ghosts":
        versions = {name: str(Path(folder).resolve()) for name, folder in (q.split("=", 1) for q in more)}
        ghosts = make_ghosts(versions)
        (WEB / "ghosts.js").write_text(script("GHOSTS", "Simulated races of the race program, 60 s each: laps, best lap, warm-up lap (s), and where the car was ten times a second.",
                                              {key: ghosts[key] for key, *_ in BOARDS}), encoding="utf-8", newline="\n")
    elif what == "pictures":
        for px in (192, 512):
            icon(px).save(WEB / ("icon-%d.png" % px), optimize=True)
        (WEB / "qr.svg").write_text(qr_svg(ADDRESS), encoding="utf-8", newline="\n")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["?"]))
