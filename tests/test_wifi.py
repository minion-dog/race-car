"""How old is the connection to the car's WiFi? (TC-WIF): wifi.py. Unit tests: nothing here asks Windows, no network is touched.

In 58 real drives the pictures stopped 114 times for 0.09 to 0.36 seconds, and all but one of these pauses lay in the same few short times after the laptop had connected to the car. So before a
start the window warns when such a time lies in the minute that begins now. The only source is Windows' own list of connections. Here a made-up list takes its place, and a played clock.

Run only this file:  python -m unittest discover -s tests -p test_wifi.py -v
"""

import datetime
import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock

import helpers  # noqa: F401  (sets the paths for the next one)
import wifi

# =====================================================================
# CONSTANTS
# =====================================================================

NOW = datetime.datetime(2026, 12, 27, 3, 30, 0, tzinfo=datetime.timezone.utc).timestamp()      # the moment "now" of the played clock
EVENT = ('<Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event"><System><Provider Name="Microsoft-Windows-WLAN-AutoConfig"/><EventID>8001</EventID>'
         '<TimeCreated SystemTime="{time}"/></System><EventData><Data Name="ProfileName">{name}</Data><Data Name="SSID">{name}</Data></EventData></Event>')
CAR, OTHER_CAR, HOME = "WL_FPV_11112222", "WL_FPV_33334444", "Home of somebody"                # two cars and another network, all made up
CAR_TIME = "2026-12-27T03:28:05.1234567Z"
RACE_S = 64                         # a race with a moment for the key: written down here again, not taken from the program
LONG_PAUSES = (180, 200), (270, 285)                                # seconds after connecting: here the long pauses of the real drives were, 3:00 to 3:20 and 4:30 to 4:45
SURELY_QUIET = 20, 100, 300, 3600   # seconds after connecting: no long pause in the minute that begins then

# =====================================================================
# PUBLIC
# =====================================================================


class ConnectedTest(unittest.TestCase):
    """The list of Windows, newest connection first."""

    def test_tc_wif_1_newest_car(self) -> None:
        """TC-WIF-1: of two connections to cars the newest one counts, and its time is read as world time, not as the time on the wall."""
        text = event(CAR_TIME, CAR) + event("2026-12-27T01:02:03.0Z", OTHER_CAR)
        self.assertEqual(NOW - 115, wifi.connected(text))

    def test_tc_wif_2_other_networks_and_rubbish(self) -> None:
        """TC-WIF-2: other networks do not count, also when they are newer. A list without a car, an empty one, half of one and pure rubbish give None, no crash."""
        self.assertEqual(NOW - 115, wifi.connected(event("2026-12-27T03:29:59.0Z", HOME) + event(CAR_TIME, CAR)))
        for name, text in {"only another network": event(CAR_TIME, HOME), "nothing": "", "rubbish": "\x00<<Event>> 8001 ???", "cut off before the time": event(CAR_TIME, CAR)[:150],
                           "a car without a time": event("", CAR), "access denied": "Zugriff verweigert"}.items():
            with self.subTest(name):
                self.assertIsNone(wifi.connected(text))


class WordsTest(unittest.TestCase):
    """What the window says before a start."""

    def test_tc_wif_3_silent(self) -> None:
        """TC-WIF-3: it says nothing when it knows no connection, and nothing when no long pause lies in the next minute, for example right after connecting."""
        self.assertEqual("", said(None))
        for old in SURELY_QUIET:
            with self.subTest(f"{old} s after connecting"):
                self.assertEqual("", said(old))

    def test_tc_wif_4_warns(self) -> None:
        """TC-WIF-4: for every second after connecting: a long pause lies in a race that begins now, so it warns, says how old the connection is, and what to do."""
        for begin, end in LONG_PAUSES:
            for old in range(begin - RACE_S + 1, end):
                words = said(old)
                self.assertTrue(words.startswith(f"WIFI {old // 60}:{old % 60:02d} OLD"), f"{old} s after connecting it says {words!r}")
                self.assertIn("Connect to the car's WiFi again", words)

    def test_tc_wif_5_asks_windows_seldom(self) -> None:
        """TC-WIF-5: it asks Windows only when somebody wants the words, at most every 5 seconds, only reads, and never holds up the window. When Windows does not answer it says nothing."""
        clock, asked = SimpleNamespace(now=100.0), []

        def run(command, **more):
            """Takes the place of subprocess.run: writes down the question and gives the made-up list."""
            asked.append((clock.now, command, more))
            return SimpleNamespace(stdout=event(CAR_TIME, CAR))
        with played(clock, run):
            seen = wifi.Wifi()
            self.assertEqual([], asked, "it asked before anybody wanted to know")
            for _ in range(300):                                    # 12 seconds, a picture every 0.04 s
                clock.now += 0.04
                seen.words()
            self.assertEqual(3, len(asked))
            self.assertTrue(all(b[0] - a[0] > 5.0 for a, b in zip(asked, asked[1:])))
            self.assertTrue(all(command[:2] == ["wevtutil", "qe"] and more["timeout"] <= 5 for _, command, more in asked), "only a question about the list of events, and not for longer than 5 s")
            self.assertTrue(seen.words().startswith("WIFI 1:55 OLD"))

        def fails(*_, **__):
            """Windows has no such list, or takes too long."""
            raise subprocess.TimeoutExpired("wevtutil", 5)
        with played(clock, fails):
            clock.now += 6.0
            seen.words()
            self.assertEqual("", seen.words())


# =====================================================================
# HELPERS
# =====================================================================


def event(time: str, name: str) -> str:
    """Returns one connection as Windows writes it down."""
    return EVENT.format(time=time, name=name)


def said(old: int | None) -> str:
    """Returns what the window says so many seconds after connecting. None = no connection to a car is known."""
    with played(SimpleNamespace(now=100.0), None):
        seen = wifi.Wifi()
        seen.since, seen.asked = None if old is None else NOW - old, 100.0      # it has just asked
        return seen.words()


def played(clock: SimpleNamespace, run) -> mock._patch:
    """A clock that only goes on when the test says so, threads that do their work at once, and run() instead of Windows."""
    class AtOnce:
        """Takes the place of threading.Thread."""

        def __init__(self, target, daemon: bool) -> None:
            """Remembers the work. The window must not wait for it, so it must be a daemon thread."""
            assert daemon
            self.start = target
    return mock.patch.multiple(wifi, time=SimpleNamespace(perf_counter=lambda: clock.now, time=lambda: NOW), threading=SimpleNamespace(Thread=AtOnce),
                               subprocess=SimpleNamespace(run=run))


if __name__ == "__main__":
    unittest.main()
