"""The pages of the simulator: every button and every key does something (TC-SET-14, 15, TC-PAG). No window opens, no camera is opened, no sound is made, and nothing is saved.

Run only this file:  python -m unittest discover -s simulator/tests -p test_pages.py -v
"""

import os
import sys
import time
import types
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from unittest import mock

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "simulator")]
import boards  # noqa: E402
import drive_page  # noqa: E402
import options  # noqa: E402
import settings_page  # noqa: E402
import start_page  # noqa: E402
import ui  # noqa: E402


class App:
    """Stands for the window: remembers where a page wants to go"""

    def __init__(self):
        self.at, self.went = (-1, -1), []

    def go(self, name, **more):
        self.went.append(name)


def click(page, x, y):
    page.app.at = x, y
    page.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
    page.mouse(cv2.EVENT_LBUTTONUP, x, y, 0)


def press(page, button):
    click(page, button.x + button.w // 2, button.y + button.h // 2)


class PagesTest(unittest.TestCase):
    def setUp(self):
        self.kept = dict(options.FIRST)
        for name, fake in (("get", self.kept.get), ("put", lambda **q: self.kept.update(q))):
            patch = mock.patch.object(options, name, fake)
            patch.start()
            self.addCleanup(patch.stop)


class SettingsTest(PagesTest):
    def test_tc_set_14_every_row_does_something(self) -> None:
        """TC-SET-14: the gear wheel of the opening page opens the settings. There every row reacts to a click and to its number, and BACK and ESC go back."""
        start = start_page.Page(App())
        press(start, start.sound)
        start.key(ord("s"))
        self.assertEqual(["settings", "settings"], start.app.went)
        page = settings_page.Page(App())
        self.assertEqual(5, len(page.rows))
        for (name, _), b in zip(settings_page.KEYS, page.keys):
            press(page, b)
            self.assertEqual(name, self.kept["keys"])
        page.key(ord("1"))
        self.assertEqual("both", self.kept["keys"])
        for i, name in ((1, "beeps"), (2, "motion")):
            before = self.kept[name]
            press(page, page.rows[i])
            self.assertEqual(not before, self.kept[name])
            page.key(ord("1") + i)
            self.assertEqual(before, self.kept[name])
        press(page, page.rows[3])
        press(page, page.rows[4])
        press(page, page.back)
        page.key(ui.ESC)
        self.assertEqual(["sound", "extras", "start", "start"], page.app.went)
        self.assertEqual((720, 1280, 3), page.draw().shape)

    def test_tc_set_15_a_broken_file(self) -> None:
        """TC-SET-15: a file of settings with nonsense in it, or one from before: the first values are used."""
        for wrong in ("x", 3, None):
            self.assertEqual("both", options.clean(dict(keys=wrong))["keys"])
        self.assertTrue(options.clean({})["beeps"])


class Engine:
    """Stands for the simulator behind the page: it only remembers what it was told"""

    def __init__(self, m, reverse=False, who="program"):
        self.who, self.said, self.gears = who, {}, []

    def tell(self, **what):
        self.gears += [what["gear"]] if "gear" in what else []
        self.said.update(what)

    def news(self):
        return []

    def seen(self):
        return None

    def alive(self):
        return True

    def close(self):
        pass


class Camera:
    """Stands for the laptop's camera with two hands in front of it. answer: what the hands say, None = not seen"""

    def __init__(self):
        self.on, self.alive, self.locked, self.answer, self.t_seen = False, True, True, None, -9.0
        self.eyes, self.learned = types.SimpleNamespace(state="EMPTY"), 0

    def switch(self):
        self.on = not self.on

    def learn_again(self):
        self.learned += 1

    def order(self, now):
        return self.answer


class DriveTest(PagesTest):
    def setUp(self):
        super().setUp()
        self.held, self.beeps, self.camera = {}, [], Camera()
        view = types.SimpleNamespace(draw=lambda img, *a, **k: img, mirrored=lambda camera: camera.on, BUTTON=(380, 300, 900, 400))
        for name, fake in (("Engine", Engine), ("beep", lambda high, ms: self.beeps.append(high)), ("hand_camera", lambda: self.camera), ("hand_view", lambda: view)):
            patch = mock.patch.object(drive_page, name, fake)
            patch.start()
            self.addCleanup(patch.stop)

    def page(self, who="program"):
        page = drive_page.Page(App(), boards.all_maps()[0].key, who)
        page.keys = types.SimpleNamespace(held=lambda: dict(dict(up=False, down=False, left=False, right=False), **self.held))
        page.draw()
        page.draw()
        self.assertEqual("choose", page.step)
        return page

    def go(self, page):
        """Through the start light"""
        page.ready = True
        page.go -= 3 * drive_page.COUNT_S
        page.draw()
        self.assertEqual("drive", page.step)

    def test_tc_pag_1_the_choice(self) -> None:
        """TC-PAG-1: DRIVE A MAP: three drivers, two directions and the room, each by click and by key. The words say who drives: BY ITSELF, YOU: KEYS, YOU: HANDS."""
        page = self.page()
        self.assertEqual(["BY ITSELF", "YOU: KEYS", "YOU: HANDS"], [b.words for b in page.b_who])
        self.assertEqual(["CLOCKWISE", "ANTI-CLOCKWISE"], [b.words for b in page.b_way])
        for i, who in enumerate(("program", "you", "hands")):
            press(page, page.b_who[(i + 1) % 3])
            press(page, page.b_who[i])
            self.assertEqual(who, page.driver())
            page.key(ord("1") + (i + 1) % 3)
            page.key(ord("1") + i)
            self.assertEqual((who, "program" if who == "program" else "you"), (page.driver(), page.engine.who))
            page.draw()
        page.key(ui.LEFT)
        self.assertEqual("you", page.driver())
        press(page, page.b_way[1])
        self.assertTrue(page.reverse)
        page.key(ord("4"))
        self.assertFalse(page.reverse)
        world = page.map.world
        page.key(ord("5"))
        self.assertNotEqual(world, page.map.world)
        page.map.world = world

    def test_tc_pag_6_more_on_the_road(self) -> None:
        """TC-PAG-6: other cars, signs, cone and person, and the light are switches on the page before the start, each with a key. START then takes all of them together to the Virtual Car, on this map, in this world and this way round,
        and afterwards this page comes back. Nothing added: START is the usual race. Without the folder of the Virtual Car the switches are not there."""
        self.addCleanup(lambda: drive_page.added.__setitem__(slice(None), [0] * 5))
        went = []
        with mock.patch.object(drive_page.virtual_page, "there", lambda: True):
            page = self.page()
        page.app.go = lambda name, **more: went.append((name, more))
        self.assertEqual(5, len(page.b_more))
        self.assertFalse(page.more())
        press(page, page.b_more[1])
        self.assertFalse(page.more(), "ghosts alone add nothing")
        press(page, page.b_more[1])
        for i in (0, 2, 3, 4):
            press(page, page.b_more[i])
        for _ in range(2):
            page.key(ord("8"))
        press(page, page.b_way[1])
        press(page, page.b_start)
        name, what = went.pop()
        file = str(page.map.file.resolve().with_suffix(""))
        self.assertEqual((name, what["back"]), ("virtual", ("drive", dict(board=page.map.key, who="program", reverse=True))))
        self.assertEqual(what["start"], ["whole", "world=" + drive_page.WORLDS[page.map.world]["name"], "shape=" + file, "reverse", "race", "signs", "road", "objects", "night", "slow", "obeys"])
        press(page, page.b_all)
        self.assertEqual(went.pop()[1]["start"], ["menu", *what["start"][1:]])
        with mock.patch.object(drive_page.virtual_page, "there", lambda: False):
            page = self.page()
        self.assertEqual([], page.b_more)
        page.key(ord("6"))
        self.assertEqual([], page.app.went)

    def test_tc_pag_7_the_small_map(self) -> None:
        """TC-PAG-7: while the car drives, a click on the small round map opens the whole map, and one more closes it."""
        page = self.page()
        page.step = "drive"
        for view in (2, 0):
            click(page, 1142, 136)
            self.assertEqual(view, page.view)

    def test_tc_pag_2_the_start_light(self) -> None:
        """TC-PAG-2: three red lamps, one after the other, each with a beep; then GO with a higher one. It waits while the simulator is not ready. The numbers 3 2 1 and GO are drawn too, so nobody needs the colours."""
        page, seen = self.page("you"), []
        page.draw_light = lambda img, n, old=page.draw_light: (seen.append(n), old(img, n))
        page.key(ui.ENTER)
        page.draw()
        for _ in range(3):
            page.go -= drive_page.COUNT_S
            page.draw()
        self.assertEqual(([0, 1, 2, 2], [620] * 3, "count"), (seen, self.beeps, page.step))
        page.ready = True
        page.draw()
        self.assertEqual((3, [620] * 3 + [1240], "drive"), (seen[-1], self.beeps, page.step))

    def test_tc_pag_3_which_keys(self) -> None:
        """TC-PAG-3: arrows, W A S D or both drive, as the settings say. Nothing else does."""
        memory = shared_memory.SharedMemory(create=True, size=256)
        self.addCleanup(memory.unlink)
        self.addCleanup(memory.close)
        with mock.patch.dict(os.environ, RACE_SIM_KEYS=memory.name):
            keys = drive_page.Keys()
        self.addCleanup(keys.test.close)
        for which, arrows, letters in (("both", True, True), ("arrows", True, False), ("letters", False, True)):
            self.kept["keys"] = which
            for codes, works in (((0x26, 0x28, 0x25, 0x27), arrows), (b"WSAD", letters), (b"QEZX", False)):
                for code, way in zip(codes, ("up", "down", "left", "right")):
                    memory.buf[code] = 1
                    self.assertEqual({q: works and q == way for q in ("up", "down", "left", "right")}, keys.held(), (which, code))
                    memory.buf[code] = 0

    def test_tc_pag_4_the_hands_drive(self) -> None:
        """TC-PAG-4: the hands drive the simulated car. Only after START the camera is on, first it learns the hands, then comes the start light. They drive only after the stick was in N. Left is left, R goes back, a key
        wins, and hands that are gone let the car roll out. C and L work, and leaving the page closes the camera."""
        page, camera = self.page("hands"), self.camera
        self.assertIsNone(page.cam)
        press(page, page.b_start)
        page.draw()
        self.assertEqual(("learn", True), (page.step, camera.on))
        camera.eyes.state, camera.t_seen = "FOLLOW", time.perf_counter()
        page.draw()
        self.assertEqual("count", page.step)
        self.go(page)
        said = page.engine.said

        def drives(answer, **held):
            camera.answer, self.held = answer, held
            page.draw()
            return said["wheel"], said["up"], said["down"]

        self.assertEqual((None, False, False), drives((0.5, 3, False)), "the stick was not in N yet")
        self.assertEqual((-0.0, False, False), drives((0.0, 0, True)))
        self.assertFalse(camera.locked)
        self.assertEqual((-0.5, True, False), drives((0.5, 3, False)))
        self.assertEqual((0.7, False, True), drives((-0.7, -1, False)))
        self.assertEqual([3, 1], page.engine.gears)
        self.assertEqual((None, True, False), drives((0.5, 3, False), up=True), "a key wins")
        self.assertEqual((None, False, False), drives((0.5, 3, False)), "after a key the hands begin in N again")
        drives((0.0, 0, True))
        self.assertEqual((None, False, False), drives(None))
        self.assertTrue(camera.locked)
        page.key(ord("l"))
        page.key(ord("c"))
        self.assertEqual((1, False), (camera.learned, camera.on))
        click(page, 640, 350)
        self.assertTrue(camera.on, "the big button switches it on again")
        press(page, page.b_view[1])
        self.assertEqual(1, page.view)
        press(page, page.b_out)
        self.assertEqual(["maps"], page.app.went)
        page.close()
        self.assertEqual((False, False), (camera.on, camera.alive))

    def test_tc_pag_5_the_result_has_a_name(self) -> None:
        """TC-PAG-5: the result says who drove, and the camera is off as soon as the race is over."""
        for who, name in (("program", drive_page.program_name()), ("you", "YOU"), ("hands", "YOUR HANDS")):
            with self.subTest(who), mock.patch.object(boards, "add_result", return_value=None) as add:
                page = self.page(who)
                page.begin()
                page.finish(dict(phase="done", warm=9.0, laps=3.2, lap_t=[10.0, 21.0], outs=0))
                self.assertEqual(name, add.call_args.args[3])
                self.assertEqual((720, 1280, 3), page.draw().shape)
                self.assertFalse(self.camera.on)


class StripTest(unittest.TestCase):
    """The keys under the picture, for whoever uses only the mouse"""

    def test_tc_pag_8_enter_and_escape_as_buttons(self) -> None:
        """TC-PAG-8: ESC, SPACE and ENTER are buttons under the picture on every page. A click is that key, once; the page gets no click there, and nothing of its picture is covered."""
        import studio
        app = studio.App()
        app.page = page = mock.Mock()
        y = studio.H + ui.Strip.HIGH // 2
        for i, k in enumerate((ui.ESC, ui.SPACE, ui.ENTER)):
            x = int((i + 0.5) * studio.W / 3)
            app.mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0)
            app.mouse(cv2.EVENT_LBUTTONUP, x, y, 0)
            self.assertEqual([mock.call(k)], page.key.call_args_list)
            page.key.reset_mock()
        self.assertNotIn(cv2.EVENT_LBUTTONDOWN, [q.args[0] for q in page.mouse.call_args_list])
        app.mouse(cv2.EVENT_LBUTTONDOWN, 200, 300, 0)
        page.key.assert_not_called()
        self.assertEqual(cv2.EVENT_LBUTTONDOWN, page.mouse.call_args.args[0])
        img = page.draw.return_value = cv2.UMat(studio.H, studio.W, cv2.CV_8UC3, (9, 9, 9)).get()
        with mock.patch.object(cv2, "imshow") as show:
            app.show()
        out = show.call_args.args[1]
        self.assertEqual((studio.H + ui.Strip.HIGH, studio.W, 3), out.shape)
        self.assertTrue((out[:studio.H] == img).all())


if __name__ == "__main__":
    unittest.main()
