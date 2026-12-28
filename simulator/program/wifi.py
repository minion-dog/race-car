"""How long is the laptop connected to the car's WiFi? The answer stands in Windows' own list of connections, which is only read.
Why it matters: in 58 real drives (58 minutes) the pictures stopped 114 times for 0.09 to 0.36 s, and all but one of these pauses lay in the same few short times after connecting. The long ones (0.15 s and
more, enough to throw the car off the road at full speed) came 3:00 to 3:20 and 4:30 to 4:45 after it. So a race should begin right after connecting."""
import datetime
import re
import subprocess
import threading
import time

STOPS = (178, 200), (268, 286)                                 # seconds after connecting. Not in here: 2:00 to 2:10 and 5:00 to 5:20, there no pause was longer than 0.12 s
RACE = 64                                                      # so long a race takes, with a moment for the key
LOG, NAME = "Microsoft-Windows-WLAN-AutoConfig/Operational", "WL_FPV"      # event 8001 = connected; the network of every car begins like this


def connected(text):
    """The newest connection to a car in Windows' list (newest first), as time.time(); None when there is none"""
    for event in text.split("</Event>"):
        when = re.search(r"SystemTime=['\"](\d+-\d+-\d+T\d+:\d+:\d+)", event)
        if NAME in event and when:
            return datetime.datetime.fromisoformat(when[1]).replace(tzinfo=datetime.timezone.utc).timestamp()
    return None


class Wifi:
    """words() asks Windows at most every 5 s, in a thread of its own, and only when it is called: never while the car drives"""
    since, asked = None, -99.0

    def ask(self):
        try:
            self.since = connected(subprocess.run(["wevtutil", "qe", LOG, "/q:*[System[(EventID=8001)]]", "/c:20", "/rd:true", "/f:xml"],
                                                  capture_output=True, text=True, errors="replace", timeout=5, creationflags=0x08000000).stdout)
        except Exception:                                      # no such list: then it says nothing
            self.since = None

    def words(self):
        """A warning when the pictures may stop during a race that begins now, else nothing"""
        if time.perf_counter() - self.asked > 5.0:
            self.asked = time.perf_counter()
            threading.Thread(target=self.ask, daemon=True).start()
        old = time.time() - self.since if self.since else 0.0
        if not any(old < b and old + RACE > a for a, b in STOPS):
            return ""
        return "WIFI %d:%02d OLD, the pictures may stop during the race. Connect to the car's WiFi again and start right away." % (old // 60, old % 60)