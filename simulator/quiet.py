"""Starts the simulator without a black window beside it: "START Race Car.bat" runs quiet.py, that starts itself once more without a console, and there studio.py runs. All programs it starts have no black window either.
What they say goes into last_start.txt; when the simulator ends with a mistake, a message box shows the last lines"""
import ctypes
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "last_start.txt"
NO_WINDOW = 0x08000000


def last_words(text, n=4):
    """The last lines that say something"""
    return "\n".join([q.rstrip() for q in text.splitlines() if q.strip()][-n:])


def run(words, program=HERE / "studio.py", box=None):
    """Runs the program to its end. Returns its code"""
    with open(LOG, "w", encoding="utf-8") as log:
        code = subprocess.call([sys.executable, "-X", "utf8", str(program), *words], cwd=HERE.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if code:
        said = "The simulator stopped with a mistake.\n\n%s\n\nEverything it said is in %s" % (last_words(LOG.read_text(encoding="utf-8", errors="replace")), LOG)
        (box or (lambda q: ctypes.windll.user32.MessageBoxW(None, q, "Race Car", 0x30)))(said)
    return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2:])
    else:
        subprocess.Popen([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "run", *sys.argv[1:]], creationflags=NO_WINDOW, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
