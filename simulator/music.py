"""Plays music beside everything else: the player of Windows (winmm) in a thread of its own. It belongs to the window, never to the process that drives the car.
Songs: our own ones (songs.py), and every mp3 or wav that somebody puts into the folder "My Music". When there is no sound, everything goes on without it."""
import ctypes
import os
import queue
import threading
from pathlib import Path

import options
import songs

HERE = Path(__file__).resolve().parent
OWN = HERE / "songs"
MINE = (HERE.parent if (HERE.parent / "menu").exists() else HERE) / "My Music"
NOTE = "Put your own mp3 or wav files here, and they appear in the song list.\nOnly files that you bought or may use. They stay on this computer.\n"


def found():
    """All songs as (name, file): our own first"""
    own = [(q[0], OWN / (q[0] + ".wav")) for q in songs.TRACKS]
    try:
        mine = sorted(q for q in MINE.iterdir() if q.suffix.lower() in (".mp3", ".wav"))
    except OSError:
        mine = []
    return own + [(q.stem, q) for q in mine]


def tell(words):
    """One order for the player of Windows. (it worked, its answer)"""
    out = ctypes.create_unicode_buffer(260)
    return ctypes.windll.winmm.mciSendStringW(words, out, 260, None) == 0, out.value


class Music:
    def __init__(self, quiet=None):
        """quiet: for tests, the volume is always 0"""
        self.quiet, self.orders, self.trouble, self.playing = os.environ.get("RACE_QUIET") == "1" if quiet is None else quiet, queue.Queue(), "", None
        try:
            MINE.mkdir(exist_ok=True)
            if not (MINE / "READ ME.txt").exists():
                (MINE / "READ ME.txt").write_text(NOTE, encoding="utf-8")
        except OSError:
            pass
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        self.change()

    # ---- what the pages use
    def song(self):
        """The chosen song (name, file); one that is gone is the first one"""
        every = found()
        return next((q for q in every if q[0] == options.get("song")), every[0])

    def move(self, by):
        every = [q[0] for q in found()]
        options.put(song=every[(every.index(self.song()[0]) + by) % len(every)])
        self.change()

    def change(self):
        """Play what the options say now"""
        self.orders.put((options.get("music"), self.song()[1], options.get("volume")))

    def close(self):
        self.orders.put(None)
        self.thread.join(1.0)

    # ---- the thread: the player listens only to the one who has opened it
    def run(self):
        while True:
            q = self.orders.get()
            while not self.orders.empty():                          # only the newest wish counts
                q = self.orders.get()
            try:
                if q is None:
                    tell("close racesong")
                    return
                self.play(*q)
            except Exception as e:
                self.trouble, self.playing = "NO SOUND (%s)" % type(e).__name__, None

    def play(self, on, file, volume):
        if self.playing and (not on or self.playing != file):
            tell("close racesong")
            self.playing = None
        if on and self.playing is None:
            if file.parent == OWN and not file.exists():
                songs.make(OWN)
            self.trouble = ""
            if not tell('open "%s" type mpegvideo alias racesong' % file)[0]:
                self.trouble = "THIS SONG CANNOT BE PLAYED"
                return
            tell("setaudio racesong volume to %d" % (0 if self.quiet else volume * 10))
            if not tell("play racesong repeat")[0]:
                tell("close racesong")
                self.trouble = "NO SOUND ON THIS LAPTOP"
                return
            self.playing = file
        if self.playing:
            tell("setaudio racesong volume to %d" % (0 if self.quiet else volume * 10))