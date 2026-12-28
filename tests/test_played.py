"""The window during a race, played without a window (TC-PLY): race_car.py, main(). No window opens, no other program starts, nothing is sent anywhere, no real time passes.

main() gets everything from the test: the keys, the clock, and the messages that otherwise come from the driving part, one for every picture. The test sees what main() wants to draw.

Three things are guarded here that Race Car 11 did wrong or did not do: when the car had lost its place in a race and learned the road anew, time and laps began again at zero;
nobody could see the result of a race before it was gone; and nobody was warned that the connection to the car was so old that its pictures might stop in the race.

And two things that must always work: SPACE and the X of the window. The tests that press them in a real window (TC-E2E) only run when somebody asks for them. Here only the first half is looked at: the window
passes the order to stop on at once. That the driving part obeys is the work of other tests (TC-LNK).

Run only this file:  python -m unittest discover -s tests -p test_played.py -v
"""

import itertools
import math
import queue
import re
import unittest
from collections.abc import Iterator
from types import SimpleNamespace
from unittest import mock

import numpy as np

from helpers import STOP, race_car

# =====================================================================
# CONSTANTS
# =====================================================================

PICTURE_S = 0.04                    # the played clock goes on by this much from one picture to the next
LAP_S = 4.0                         # so long is a lap of the played car (s)
RACE_S = race_car.RACE_S            # a race (s)
LOST_S, ANEW_S = 14.0, 20.0         # so long after the key G it loses its place in the race, and has learned the same road anew
PASSES_S = 20.0, 22.0               # so long after the key G it drives past another car on the left side
FIRST_S = 10.0                      # the first lap on a new road takes the played car so long (s)
ENDS_S = 20.0                       # so long after the key G somebody ends the race with SPACE, Q or the X
# Another board lies there and nobody pressed N or W. What the driver tells the window then, from a simulated drive (other_board in simulations.py, bean 5108, then S 5109): it looks for its place on the old road
SEEKS_S, LEARNED_S = 3.7, 19.5      # for so long, then it learns the new road until here (s after G)
SAID, SAYS = 1.6, 1.28              # and so many laps it tells just before that and just after it
OLD = "WIFI 3:10 OLD, the pictures may stop during the race."       # what wifi.py says in these tests

# =====================================================================
# PUBLIC
# =====================================================================


class ClockTest(unittest.TestCase):
    """The road is learned anew during a race (R5: a warm-up lap, then 60 seconds)."""

    def test_tc_ply_1_lost_in_the_middle(self) -> None:
        """TC-PLY-1: after five laps the car has lost its place and learned the road anew. It is still the same race: the seconds go on and the laps go on, and the result counts all of them."""
        seen = play(race(ANEW_S))
        left = [(t, float(q[1]), float(q[2])) for t, text in seen.heads if (q := re.match(r"RACE +([\d.]+) s left +([\d.]+) laps", text))]
        self.assertGreater(len(left), 1000)
        for t, seconds, laps in left:
            self.assertAlmostEqual(RACE_S - t, seconds, delta=0.15, msg=f"{t:.1f} s after G")
            self.assertAlmostEqual(t / LAP_S, laps, delta=0.15, msg=f"{t:.1f} s after G")
        self.assertRegex(seen.heads[-1][1], rf"^RESULT: {RACE_S / LAP_S:.1f} LAPS in 60 s")

    def test_tc_ply_2_another_board(self) -> None:
        """TC-PLY-2: G on a known road, but another board lies there. The car notices that, learns the new road, and then it races. The way until then is the warm-up lap: the 60 seconds and the laps begin at zero
        when it races on the new road, not at the key."""
        seen = play(other_board())
        first = next(text for t, text in seen.heads if t > LEARNED_S + 2 * PICTURE_S)
        self.assertRegex(first, r"^RACE +(59\.\d|60\.0) s left +0\.[01] laps")


class ResultTest(unittest.TestCase):
    """What stands on the screen after a race."""

    def test_tc_ply_3_result_stays(self) -> None:
        """TC-PLY-3: after the race the laps stand there as the big headline, with the seconds and the best lap, for as long as nobody starts again. The next start takes them away, and a warm-up lap has no such result."""
        seen = play(race(), wait(30.0), warm_up(6.0), wait(2.0))
        after = [(t, text) for t, text in seen.heads if t > RACE_S + 0.5]
        end = next(t for t, text in after if text.startswith("WARM-UP"))
        self.assertGreater(end, RACE_S + 29.0)
        self.assertEqual({"RESULT: 15.0 LAPS in 60 s   best lap 4.0 s"}, {text for t, text in after if t < end})
        self.assertEqual([], [text for t, text in after if t > end and "RESULT" in text], "the old result is still there")

    def test_tc_ply_7_also_counted_from_the_key(self) -> None:
        """TC-PLY-7: G on a road that the car does not know: the warm-up lap and the race in one go. The headline counts the race only. For whoever counts from the key on, the third line also says the laps since then, with the warm-up lap. After the first 60 seconds this second number stands still, and it comes with the result, too."""
        seen = play(wait(1.0, known=False), first_race(), wait(1.0))
        said = [(t - 1.0, float(q[1]), float(q[2])) for t, text in seen.thirds if (q := re.match(r"From the key on, with the warm-up lap: ([\d.]+) laps in (\d+) s$", text))]
        self.assertGreater(len(said), 1000)
        for t, laps, seconds in said:
            until = min(t, RACE_S)
            self.assertAlmostEqual(until, seconds, delta=0.6, msg=f"{t:.1f} s after G")
            self.assertAlmostEqual(1 + (until - FIRST_S) / LAP_S, laps, delta=0.15, msg=f"{t:.1f} s after G")
        self.assertEqual("RESULT: 15.0 LAPS in 60 s   best lap 4.0 s  (first 60 s from the key: 13.5 laps)", seen.heads[-1][1])


class TwoCarsTest(unittest.TestCase):
    """The start file "... two cars.bat": somebody else drives on the road, too."""

    def test_tc_ply_8_says_what_it_does(self) -> None:
        """TC-PLY-8: while the car stays behind another one or passes it, the headline says so in words, and only then. The window also says that this is the program for two cars, so nobody races with it by mistake."""
        for two in (True, False):
            with self.subTest(two_cars=two), mock.patch.object(race_car, "TWO", two):
                seen = play(wait(1.0), passes_a_car(), wait(1.0))
                for t, text in seen.heads:
                    if 1.0 + 2 * PICTURE_S < t < 1.0 + RACE_S and min(abs(t - 1.0 - q) for q in PASSES_S) > 2 * PICTURE_S:
                        self.assertEqual(PASSES_S[0] < t - 1.0 < PASSES_S[1], "PASS LEFT" in text, f"{t - 1.0:.2f} s after G: {text}")
                self.assertEqual({two}, {"TWO CARS" in text for t, text in seen.seconds if 1.0 + 2 * PICTURE_S < t < 1.0 + RACE_S})


class EndTest(unittest.TestCase):
    """Somebody ends the race in the middle. The window must pass that on at once, for only the driving part can stop the car (R7)."""

    ORDERS = [("go", "race"), ("stop",), ("quit",)]

    def test_tc_ply_5_space(self) -> None:
        """TC-PLY-5: SPACE in the middle of a race: in the same moment the driving part gets the order to stop, and no order to drive comes after it. The drive is saved, and its result stands on the screen."""
        seen = play(race_until(" "), wait(5.0))
        self.assertEqual(self.ORDERS, [order for _, order in seen.orders])          # "quit" comes from the Q at the very end
        self.assertAlmostEqual(ENDS_S, seen.orders[1][0] - seen.orders[0][0], delta=PICTURE_S / 2)
        self.assertEqual(1, len(seen.saved))
        self.assertRegex(seen.heads[-1][1], rf"^RESULT: {ENDS_S / LAP_S:.1f} LAPS in {ENDS_S:.0f} s")

    def test_tc_ply_6_window_closed(self) -> None:
        """TC-PLY-6: the X of the window, or the key Q, in the middle of a race: in the same moment the order to stop, and then the order to end. The drive is saved, and the window draws nothing more."""
        for name, seen in (("X", play(race(), x_s=ENDS_S)), ("Q", play(race_until("q")))):
            with self.subTest(name):
                self.assertEqual(self.ORDERS, [order for _, order in seen.orders])
                begun = seen.orders[0][0]
                for moment, _ in seen.orders[1:]:
                    self.assertAlmostEqual(ENDS_S, moment - begun, delta=PICTURE_S / 2)
                self.assertEqual(1, len(seen.saved))
                self.assertLess(seen.heads[-1][0] - begun, ENDS_S - PICTURE_S / 2)


class OldWifiTest(unittest.TestCase):
    """When does the window ask how old the connection is? (wifi.py, R7)"""

    def test_tc_ply_4_never_during_a_drive(self) -> None:
        """TC-PLY-4: before the start the third line warns. From the key until the car stands again nobody asks: that would start another program (wevtutil) while the car drives."""
        seen = play(wait(1.0), race())
        self.assertTrue(any(OLD in text for t, text in seen.thirds if t < 1.0), "no warning before the start")
        self.assertEqual([], [t for t in seen.asked if 1.0 + 2 * PICTURE_S < t < 1.0 + RACE_S], "it asked during the race")
        self.assertEqual([], [text for t, text in seen.thirds if 1.0 + 2 * PICTURE_S < t < 1.0 + RACE_S and OLD in text])


# =====================================================================
# HELPERS
# =====================================================================


def race(anew_s: float | None = None) -> Iterator[tuple]:
    """The key G on a known road, then a whole race. Yields for every picture: key, word, laps, info, if it drives. anew_s: from LOST_S on it has lost its place, and so long after G it has learned the road anew."""
    for k in range(int((RACE_S + 0.1) / PICTURE_S)):
        t = k * PICTURE_S
        lost, anew = anew_s is not None and LOST_S <= t < anew_s, anew_s is not None and t >= anew_s
        yield ord("g") if k == 0 else 255, "FIND" if lost else "RACE", t / LAP_S, dict(known=True, roads=1 + anew), True
    yield from wait(0.5)


def passes_a_car() -> Iterator[tuple]:
    """The key G on a known road, and in the race the car drives past another one."""
    for k, (key, word, laps, info, drives) in enumerate(race()):
        yield key, word, laps, dict(info, gear=3, car="PASS LEFT" if PASSES_S[0] < (k + 0.5) * PICTURE_S < PASSES_S[1] else ""), drives


def first_race() -> Iterator[tuple]:
    """The key G on a road that the car does not know: the warm-up lap, and right after it a whole race."""
    for k in range(int((FIRST_S + RACE_S + 0.1) / PICTURE_S)):
        t = k * PICTURE_S
        learned = t >= FIRST_S
        yield ord("g") if k == 0 else 255, "RACE" if learned else "LEARN", 1 + (t - FIRST_S) / LAP_S if learned else t / FIRST_S, dict(known=learned, roads=int(learned)), True
    yield from wait(0.5)


def race_until(key: str) -> Iterator[tuple]:
    """The key G on a known road, and in the middle of the race this key."""
    yield from itertools.islice(race(), round(ENDS_S / PICTURE_S))
    yield ord(key), "RACE", ENDS_S / LAP_S, dict(known=True, roads=1), True


def other_board() -> Iterator[tuple]:
    """The key G, and another board lies there."""
    for k in range(int((LEARNED_S + RACE_S + 0.1) / PICTURE_S)):
        t = k * PICTURE_S
        word = "FIND" if t < SEEKS_S else "LEARN" if t < LEARNED_S else "RACE"
        yield ord("g") if k == 0 else 255, word, SAID * t / LEARNED_S if t < LEARNED_S else SAYS + (t - LEARNED_S) / LAP_S, dict(known=True, roads=1 + (t >= LEARNED_S)), True
    yield from wait(0.5)


def warm_up(seconds: float) -> Iterator[tuple]:
    """The key W, the car learns for so many seconds, then SPACE."""
    n = int(seconds / PICTURE_S)
    yield from ((ord("w") if k == 0 else ord(" ") if k == n - 1 else 255, "LEARN", k * PICTURE_S / LAP_S, dict(known=False, roads=1), True) for k in range(n))


def wait(seconds: float, known: bool = True) -> Iterator[tuple]:
    """Nobody presses anything, the car stands on a road. known: it has learned it."""
    yield from ((255, "STOP", 0.0, dict(known=known, roads=int(known)), False) for _ in range(int(seconds / PICTURE_S)))


def play(*parts: Iterator[tuple], x_s: float = math.inf) -> SimpleNamespace:
    """Runs main() through these parts and then presses Q. x_s: so long after the key G somebody closes the window with its X. Returns what it wanted to draw, with the time in the played clock: heads (the headline),
    seconds, thirds (the second and the third line), orders: what it told the driving part, and asked: when it asked for the age of the connection."""
    clock, seen, notes = SimpleNamespace(now=100.0), SimpleNamespace(heads=[], seconds=[], thirds=[], asked=[], saved=[], orders=[]), queue.Queue()
    steps, number = (step for part in (wait(0.2), *parts) for step in part), iter(range(1, 10 ** 6))
    begin = clock.now + int(0.2 / PICTURE_S) * PICTURE_S            # time 0 = the first picture of the first part

    def key(_: int) -> int:
        """Takes the place of cv2.waitKey: the next picture arrives and perhaps somebody presses a key."""
        clock.now += PICTURE_S
        step = next(steps, None)
        if step is None:
            return ord("q")
        pressed, word, laps, info, racing = step
        notes.put(("picture", next(number), clock.now, (0x80, 0x98 if racing else STOP, word), 0,
                   (racing, ([(0, 0)] * 5, []), laps, dict(info), (None, None, None, False, [], []), 5.0), []))
        return pressed

    def draw(img: np.ndarray, head: str, color: tuple, lines: tuple = (), third: str = "", *_) -> np.ndarray:
        """Takes the place of race_car.draw()."""
        seen.heads.append((clock.now - begin, head))
        seen.seconds.append((clock.now - begin, "   ".join(q[0] for q in lines)))
        seen.thirds.append((clock.now - begin, third))
        return img

    def send(order: tuple) -> None:
        """An order to the driving part. It answers "stop" with the commands that were not written down yet."""
        seen.orders.append((clock.now - begin, order))
        if order[0] == "stop":
            notes.put(("log", []))

    class Recording:
        """Takes the place of the recording: writes nothing."""

        def __init__(self, title: str, _: tuple[int, int] = (0, 0)) -> None:
            """Remembers nothing."""
            self.commands, self.t0, self.title = [], 0.0, title

        def add(self, *_) -> None:
            """A picture."""

        def close(self, _: float) -> str:
            """The end of the drive."""
            seen.saved.append(self.title)
            return "played"

    class Memory:
        """Takes the place of the memory that both parts share."""

        def __init__(self, create: bool, size: int) -> None:
            """Ordinary memory."""
            self.buf, self.name = bytearray(size), "played"

        def close(self) -> None:
            """Nothing to do."""
        unlink = close

    process = SimpleNamespace(start=lambda: None, is_alive=lambda: True, join=lambda _: setattr(process, "is_alive", lambda: False), terminate=lambda: None)
    pipe = SimpleNamespace(send=send)
    wifi = SimpleNamespace(words=lambda: seen.asked.append(clock.now - begin) or OLD)
    windows = SimpleNamespace(waitKey=key, imshow=lambda *_: None, getWindowProperty=lambda *_: not seen.orders or clock.now - begin - seen.orders[0][0] < x_s - PICTURE_S / 2, WND_PROP_VISIBLE=4, destroyAllWindows=lambda: None)
    with mock.patch.multiple(race_car, cv2=windows, draw=draw, Recording=Recording, IS_FILE=False, on_screen=lambda: None, first_in_line=lambda *_: None, stop_car=lambda: None,
                             only_one=lambda: SimpleNamespace(close=lambda: None), told_to_close=lambda _: False, when_black_window_closes=lambda _: None, laptop=lambda: ("played",),
                             Doctor=lambda _: SimpleNamespace(text=("NO PICTURE", ""), on=True), time=SimpleNamespace(perf_counter=lambda: clock.now, sleep=lambda _: None),
                             mp=SimpleNamespace(Pipe=lambda: (pipe, pipe), Queue=lambda: notes, Process=lambda **_: process), shared_memory=SimpleNamespace(SharedMemory=Memory)), \
            mock.patch.object(race_car, "Wifi", lambda: wifi, create=True), mock.patch("builtins.print"):
        race_car.main()
    return seen


if __name__ == "__main__":
    unittest.main()
