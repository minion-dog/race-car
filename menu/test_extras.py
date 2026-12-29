"""Tests of the settings and of the combined start (TC-SET-1 to 9): python -B test_extras.py. Run it inside a packed folder (pack.py) or with race_car 22 or newer beside menu/"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.pop("ui", None)          # the race program has a ui.py of its own, and another test file may have loaded that one
import settings as S  # noqa: E402

ASK = """
import sys, json; sys.path.insert(0, %r)
import race_with_extras as E, race_driver
D = E.race_car.RaceDriver
d = D(auto=True)
print(json.dumps(dict(on=E.ON, chain=[c.__name__ for c in D.__mro__], eyes=d.others is not None, small=d.others is not None and d.others.small is not None, title=E.race_car.TITLE, s=E.race_car.RACE_S, loaded=[q for q in ("signs", "sign_driver", "night", "names", "race_with_names", "look") if q in sys.modules], info=type(d.info).__name__)))
""" % str(HERE)


def start(on, seconds="60"):
    env = dict(os.environ, RACE_EXTRAS=",".join(on), RACE_SECONDS=seconds, RACE_OTHERS="1", RACE_LOOK="1")      # the last two must not come through
    p = subprocess.run([sys.executable, "-B", "-c", ASK], capture_output=True, text=True, env=env, cwd=str(HERE.parent / "race_car"))
    if p.returncode:
        raise AssertionError(p.stderr[-900:])
    return json.loads(p.stdout.strip().splitlines()[-1])


class SettingsTest(unittest.TestCase):
    def test_1_nothing_ticked_is_the_usual_race(self):
        q = start([])
        self.assertEqual((q["on"], q["eyes"], q["loaded"], q["chain"][0], q["s"]), ([], False, [], "RaceDriver", 60.0))

    def test_2_only_what_is_ticked_is_there(self):
        """Every one alone, and all together"""
        for on in (*[[k] for k, *_ in S.EXTRAS], [k for k, *_ in S.EXTRAS]):
            q = start(on)
            self.assertEqual((q["eyes"], q["small"]), (bool({"cars", "small", "signs"} & set(on)), bool({"small", "signs"} & set(on))), on)
            self.assertEqual("SignDriver" in q["chain"], "signs" in on, on)
            self.assertEqual("NightEyes" in q["chain"], "night" in on, on)
            self.assertEqual("Tells" in q["chain"], "names" in on, on)
            self.assertEqual("look" in q["loaded"], "look" in on or "names" in on, on)
            self.assertEqual("sign_driver" in q["loaded"], "signs" in on, on)

    def test_3_pairs(self):
        for on in combinations(["cars", "signs", "night", "names"], 2):
            q = start(on)
            self.assertEqual(set(on) <= set(q["on"]), True)

    def test_4_seconds(self):
        self.assertEqual([start([], s)["s"] for s in ("180", "rubbish", "1")], [180.0, 60.0, 10.0])

    def test_5_rubbish_in_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "settings.json"
            for words in ("", "[]", "{", '{"on": 5, "driver": "x", "seconds": "many"}', '{"on": ["names", "bomb"]}', "null"):
                f.write_text(words, encoding="utf-8")
                q = S.load(f)
                self.assertEqual(q, S.clean(q))
            self.assertEqual(q, dict(driver="program", on=["look"], seconds=60))
            S.save(dict(driver="program", on=["cars", "signs"], seconds=180), f)
            self.assertEqual(S.load(f), dict(driver="program", on=["cars", "signs"], seconds=180))

    def test_6_clicks_and_keys(self):
        p = S.Page(dict(driver="program", on=[], seconds=60))
        for i, b in enumerate(p.rows):
            p.mouse(cv2.EVENT_LBUTTONDOWN, b.x + 30, b.y + 20)
            p.mouse(cv2.EVENT_LBUTTONUP, b.x + 30, b.y + 20)
            if S.EXTRAS[i][0] != "look":                             # the names have switched it on already
                self.assertIn(S.EXTRAS[i][0], p.q["on"])
            p.draw()
        p.q["on"] = ["look", "names"]
        p.key(ord("6"))
        self.assertEqual(p.q["on"], [])                              # no names without the look
        p.key(ord("2"))
        self.assertEqual(p.q["on"], ["cars", "small"])               # small things are found by the eyes for cars
        p.key(ord("1"))
        self.assertEqual(p.q["on"], [])
        p.key(ord("1"))
        self.assertEqual(p.q["on"], ["cars"])
        for k, *_ in S.DRIVERS[1:]:
            p.key(S.ui.DOWN)
            p.draw()
            self.assertEqual((p.q["driver"], p.q["on"]), (k, ["cars"]))
        for driver, *_ in S.DRIVERS[1:]:                             # TC-SET-13: a switch always does something: THE PROGRAM drives then, and the switch is on
            for i, b in enumerate(p.rows):
                for before in ([], [S.EXTRAS[i][0]]):
                    page = S.Page(dict(driver=driver, on=before, seconds=60))
                    page.mouse(cv2.EVENT_LBUTTONDOWN, b.x + 600, b.y + 30)
                    page.mouse(cv2.EVENT_LBUTTONUP, b.x + 600, b.y + 30)
                    self.assertEqual("program", page.q["driver"])
                    self.assertIn(S.EXTRAS[i][0], page.q["on"])
        p.key(S.ui.ENTER)
        self.assertEqual(p.done, "start")

    def test_7_what_start_runs(self):
        for k, _, _, file in S.DRIVERS:
            words, folder, env = S.command(dict(driver=k, on=["cars"], seconds=120))
            self.assertTrue(Path(words[1]).exists(), file)
            self.assertEqual(env.get("RACE_EXTRAS"), "cars" if k == "program" else None)

    def test_9_signs_know_people(self):
        """The sign PEOPLE CROSS HERE needs the eyes for people, also when nothing else is ticked. They are the same as in the start file of the signs"""
        q = start(["signs"])
        self.assertEqual((q["eyes"], q["small"], q["on"]), (True, True, ["signs"]))
        words = (HERE.parent / "signs" / "Race Car with Signs.bat").read_text(encoding="utf-8")
        self.assertTrue("RACE_OTHERS=1" in words and "RACE_SMALL=1" in words)

    def test_8_the_race_program_is_not_changed(self):
        for q in (HERE.parent / "race_car").glob("*.py"):
            self.assertNotIn("RACE_EXTRAS", q.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()