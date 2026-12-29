"""Music and motion: on or off, which song, how loud; and whose the famous race songs are"""
import os
import webbrowser

import cv2

import motion
import music
import options
import ui

FAMOUS = (("Gas Gas Gas", "Manuel", "Apple Music", "https://music.apple.com/us/album/gas-gas-gas-extended-mix/1466031917?i=1466031918"),
          ("Deja Vu", "Dave Rodgers", "YouTube, avex", "https://www.youtube.com/watch?v=KKZ7LIAaJXw"),
          ("Formula 1 Theme", "Brian Tyler", "Apple Music", "https://music.apple.com/us/album/formula-1-theme/1361376573?i=1361376912"))


def switch(img, x, y, on):
    """Its place and its word say it, the colour only helps"""
    ui.sheet(img, x, y, 92, 36, ui.BLUE if on else (70, 60, 52), 1)
    ui.sheet(img, x + (50 if on else 4), y + 4, 38, 28, ui.WHITE, 1)
    ui.text(img, "ON" if on else "OFF", x + (25 if on else 66), y + 25, 17, ui.INK if on else ui.WHITE, 700, "center")


class Page:
    def __init__(self, app):
        self.app, self.songs = app, [q[0] for q in music.found()]
        self.back = ui.Button("BACK", 40, 34, 104, 40, size=19)
        self.on, self.moves = ui.Button("", 60, 150, 560, 66), ui.Button("", 60, 500, 560, 66)
        self.before, self.after = ui.Button("<", 60, 290, 62, 56, size=30), ui.Button(">", 558, 290, 62, 56, size=30)
        self.less, self.more = ui.Button("-", 60, 412, 62, 48, size=30), ui.Button("+", 558, 412, 62, 48, size=30)
        self.folder = ui.Button("OPEN MY MUSIC", 60, 600, 270, 46, size=19)
        self.listen = [ui.Button("LISTEN", 1086, 236 + 104 * i, 128, 44, size=18) for i in range(len(FAMOUS))]

    def draw(self):
        img, at, on, loud = motion.floor(), self.app.at, options.get("music"), options.get("volume")
        self.back.draw(img, at)
        ui.italic(img, "MUSIC AND MOTION", 164, 70, 42)
        for b, words, what, yes in ((self.on, "MUSIC", "M = on or off", on), (self.moves, "MOTION", "lines, band and car behind the pages", options.get("motion"))):
            ui.sheet(img, b.x, b.y, b.w, b.h, ui.EDGE if b.inside(*at) else ui.PAPER, 4)
            ui.text(img, words, b.x + 24, b.y + 30, 24, ui.TEXT, 700)
            ui.text(img, what, b.x + 24, b.y + 53, 16, ui.SOFT, 500)
            switch(img, b.x + b.w - 116, b.y + 15, yes)
        m = self.app.music
        name, k = (m.song()[0] if m else self.songs[0]), 0
        k = self.songs.index(name) + 1 if name in self.songs else 1
        ui.text(img, "SONG %d of %d   LEFT and RIGHT" % (k, len(self.songs)), 62, 270, 18, ui.BLUE, 650)
        ui.sheet(img, 132, 290, 416, 56, ui.PAPER, 4)
        wide = cv2.getTextSize((1280, 720), name, (0, 0), ui.SANS, 26, 650)[2]
        ui.text(img, name, 340, 327, int(26 * min(390 / max(wide, 1), 1)), ui.TEXT if on else ui.PALE, 650, "center")
        said = m.trouble if m and on else ""
        ui.text(img, said or ("" if on else "The music is off"), 340, 368, 16, ui.YELLOW, 600, "center")
        ui.text(img, "VOLUME %d   UP and DOWN" % loud, 62, 398, 18, ui.BLUE, 650)
        ui.sheet(img, 132, 420, 416, 32, ui.PAPER, 3)
        for i in range(20):                                         # twenty steps: how many are full says it without colour
            x = 140 + 20 * i
            cv2.rectangle(img, (x, 444 - 1 * i // 2 - 8), (x + 13, 446), (ui.YELLOW if on else ui.PALE) if loud >= 5 * (i + 1) else (74, 48, 34), -1)
        for b in (self.before, self.after, self.less, self.more, self.folder):
            b.draw(img, at)
        ui.text(img, "Your own mp3 files go in this folder.", 346, 622, 16, ui.SOFT, 500)
        ui.text(img, "Only files you bought or may use.", 346, 643, 16, ui.SOFT, 500)
        ui.sheet(img, 680, 150, 560, 496, ui.PAPER, 5)
        ui.italic(img, "MUSIC CREDITS", 704, 190, 26)
        ui.text(img, "Not in this program. The songs belong to their owners.", 704, 216, 15, ui.SOFT, 500)
        for i, ((title, who, where, _), b) in enumerate(zip(FAMOUS, self.listen)):
            y = b.y
            cv2.line(img, (704, y - 10), (1216, y - 10), ui.EDGE, 1)
            ui.text(img, title, 704, y + 22, 23, ui.TEXT, 700)
            ui.text(img, "by %s   \u00a9 its owners" % who, 704, y + 46, 16, ui.SOFT, 500)
            ui.text(img, "The real one: " + where, 704, y + 68, 15, ui.PALE, 500)
            b.draw(img, at)
        cv2.line(img, (704, 538), (1216, 538), ui.EDGE, 1)
        ui.text(img, "Full Throttle, Last Lap, Pit Lane", 704, 566, 20, ui.TEXT, 700)
        ui.text(img, "Made by this project with songs.py. They play without internet.", 704, 590, 15, ui.SOFT, 500)
        ui.text(img, "LISTEN opens the page in your browser. That needs internet.", 704, 624, 15, ui.SOFT, 500)
        ui.text(img, "ESC = back", 1216, 690, 17, ui.SOFT, 500, "right")
        return img

    def set(self, **more):
        options.put(**more)
        if self.app.music:
            self.app.music.change()

    def song(self, by):
        if self.app.music:
            self.app.music.move(by)
        self.songs = [q[0] for q in music.found()]

    def key(self, k):
        if k == ui.ESC:
            self.app.go("settings")
        elif k in (ord("m"), ord("M")):
            self.set(music=not options.get("music"))
        elif k in (ui.LEFT, ui.RIGHT):
            self.song(1 if k == ui.RIGHT else -1)
        elif k in (ui.UP, ui.DOWN):
            self.set(volume=options.get("volume") + (5 if k == ui.UP else -5))

    def mouse(self, event, x, y, flags):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        hit = lambda b: b.inside(x, y)
        if hit(self.back):
            self.app.go("settings")
        elif hit(self.on):
            self.set(music=not options.get("music"))
        elif hit(self.moves):
            self.set(motion=not options.get("motion"))
        elif hit(self.before) or hit(self.after):
            self.song(1 if hit(self.after) else -1)
        elif hit(self.less) or hit(self.more) or 132 <= x < 548 and 420 <= y < 452:
            self.set(volume=options.get("volume") + 5 if hit(self.more) else options.get("volume") - 5 if hit(self.less) else 5 * round((x - 132) / 20))
        elif hit(self.folder):
            try:
                os.startfile(music.MINE)
            except OSError:
                pass
        for (_, _, _, link), b in zip(FAMOUS, self.listen):
            if hit(b):
                webbrowser.open(link)

    def close(self):
        pass