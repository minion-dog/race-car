"""The Virtual Car: up to four simulated cars on one board, as ghosts or in a race, driven by Race Cars, by you, by a phone or by another PC.
It has a window of its own. This one waits meanwhile and comes back when it is closed. Only there when the folder virtual_car lies beside the simulator (menu/pack.py puts them together)"""
import json
import os
import sys
from pathlib import Path

import boards
import extras_page
from worlds import WORLDS

FOLDER = Path(__file__).resolve().parent.parent / "virtual_car"


def there():
    return (FOLDER / "virtual_car.py").exists()


class Page(extras_page.Page):
    """Waits like the page of the real car, but here is nothing to choose: the Virtual Car has a first page of its own"""

    def __init__(self, app, words=(), start=(), back=None):
        """words: what is already chosen on its first page, see Menu.preset in virtual_car.py. start: this game begins at once, see from_words there. back: the page that comes afterwards, (name, what it needs)"""
        self.back_to = back
        self.app, self.race, self.step, self.t, self.old, self.mine, self.log, self.sorry = app, None, "choose", 0.0, {}, None, None, False
        more = [q for q in os.environ.get("VIRTUAL_ARGS", "").split("|") if q] or list(start) or (["menu", *words] if words else [])      # the first only for testing
        maps = [(m.name, str(m.file.resolve()), WORLDS[m.world]["name"]) for m in boards.all_maps()]
        self.open([sys.executable, "-X", "utf8", str(FOLDER / "virtual_car.py"), *more], FOLDER, dict(os.environ, VIRTUAL_MAPS=json.dumps(maps)), FOLDER / "last_run.txt")

    def over(self, say=""):
        self.back()
        self.sorry = bool(say)

    def draw(self):
        if self.step != "choose":
            self.look()
        if self.step == "choose":                                   # it is closed: back to the opening page
            if self.back_to and not self.sorry:
                self.app.go(self.back_to[0], **self.back_to[1])
            else:
                self.app.go("start", sorry=self.sorry)
            return self.app.page.draw()
        return self.wait("THE VIRTUAL CAR", "SIMULATION: up to four cars on one board", "Close its window and you are back here.")

    def key(self, k):
        pass

    def mouse(self, event, x, y, flags):
        pass
