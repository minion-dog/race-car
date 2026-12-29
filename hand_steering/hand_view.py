"""What the driver with the hands sees, in the design of the simulator: the car's own picture fills the window, over it lie a big steering wheel and the big boxes of the gears, and in them the real hands of the
person, cut out of the picture of the laptop's camera. Only drawing: nothing here steers. Hand Car (hand_car.py) and the simulator use it."""
import importlib
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import hand_eyes as he
import hand_stick as hs
from hand_camera import GONE_S


def paint():
    """(ui, WayHud): the paint of all pages and the instruments, as in the simulator. The Race Car has older files with the same names: they stay what they are for it. Without the folder of the simulator there are no
    instruments (None), everything else works"""
    names, root = ("ui", "hud_art", "hud", "direction"), Path(__file__).resolve().parent.parent
    inside = hasattr(sys.modules.get("ui"), "DEEP")      # in the simulator itself they are already there
    kept, folders = {} if inside else {q: sys.modules.pop(q) for q in names if q in sys.modules}, [str(root / "simulator"), str(root / "menu")]
    sys.path[:0] = folders
    try:
        ui = importlib.import_module("ui")
        try:
            return ui, importlib.import_module("direction").WayHud
        except ImportError:
            return ui, None
    finally:
        for q in folders:
            sys.path.remove(q)
        if not inside:
            for q in names:
                sys.modules.pop(q, None)
            sys.modules.update(kept)


ui, WayHud = paint()

W, H, DOWN = 1280, 720, 50                               # the window; so many pixels lower than in the camera's picture everything lies: above are the laps and the round map
BUTTON = 380, 300, 900, 400                              # the button that switches the laptop's camera on: x, y, x, y
WHEEL = 220                                              # radius of the wheel (pixels). The hand holds it at the top, its lower half lies under the window


def at(x, y):
    """From a place in the camera's picture (shares of its width) to pixels of the window"""
    return x * W, y * W + DOWN


def line(out, words, x, y, size, room, color, weight=600):
    """One line of text in the middle of x, made smaller when it is wider than room"""
    wide = cv2.getTextSize((W, H), words, (0, 0), ui.SANS, size, weight)[2]
    ui.text(out, words, x, y, size if wide <= room else int(size * room / wide), color, weight, "center")


def whole(view):
    """The picture of the laptop's camera, as big as the window"""
    big, out = cv2.resize(view, (W, round(W * view.shape[0] / view.shape[1]))), np.full((H, W, 3), ui.NIGHT, np.uint8)
    n = min(big.shape[0], H - DOWN)
    out[DOWN:DOWN + n] = big[:n]
    return out


def ring(out, x, y, r, color, thick=6, share=1.0):
    for c, w in ((ui.NIGHT, thick + 5), (color, thick)):
        cv2.ellipse(out, (int(x), int(y)), (int(r), int(r)), -90, 0, 360 * share, c, w, cv2.LINE_AA)


def hand(out, view, q):
    """The real hand, cut out round, where it is: so the person sees it on the wheel and in the box of the gear"""
    x, y = at(q.x, q.y)
    m = int(1.38 * q.r * W)
    k = W / view.shape[1]
    A = np.float32([[1 / k, 0, (x - m) / k], [0, 1 / k, (y - DOWN - m) / k]])
    part = cv2.warpAffine(view, A, (2 * m, 2 * m), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    x0, y0 = int(x) - m, int(y) - m
    a, b, c, d = max(y0, 0), min(y0 + 2 * m, H), max(x0, 0), min(x0 + 2 * m, W)
    if a >= b or c >= d:
        return
    mask = np.zeros((2 * m, 2 * m), np.uint8)
    cv2.circle(mask, (m, m), int(0.9 * m), 255, -1)
    mask = cv2.blur(mask, (9, 9))[a - y0:b - y0, c - x0:d - x0, None].astype(np.float32) / 255
    under = out[a:b, c:d]
    under[:] = (under * (1 - mask) + part[a - y0:b - y0, c - x0:d - x0] * mask).astype(np.uint8)


def draw_wheel(out, rest, wheel, v, seen):
    """The upper half of a big blue wheel. It turns with the hand. In its middle: the speed and how far it is turned"""
    x, y = at(rest.x, rest.y)
    y, R = y + WHEEL, WHEEL
    a = math.asin(max(-0.95, min(0.95, wheel.cm * rest.r * W / hs.FIST / R)))
    x0, y0, x1 = max(int(x) - R - 30, 0), max(int(y) - R - 30, 0), int(x) + R + 30
    cut = np.s_[y0:H, x0:x1]
    q = out[cut].copy()
    c = int(x) - x0, int(y) - y0
    for color, thick in ((ui.NIGHT, 50), (ui.RACE, 40), (ui.LIGHT, 14)):
        cv2.circle(q, c, R, color, thick, cv2.LINE_AA)
    for u in (a + 1.75, a - 1.75, a + math.pi):          # the spokes
        end = int(c[0] + (R - 18) * math.sin(u)), int(c[1] - (R - 18) * math.cos(u))
        cv2.line(q, c, end, ui.NIGHT, 40, cv2.LINE_AA)
        cv2.line(q, c, end, ui.DEEP, 30, cv2.LINE_AA)
    cv2.circle(q, c, 118, ui.NIGHT, -1, cv2.LINE_AA)
    cv2.circle(q, c, 118, ui.WHITE, 3, cv2.LINE_AA)
    for u in np.linspace(a - 0.16, a + 0.16, 9):         # the yellow mark at the top of the wheel: where the hand holds it
        cv2.circle(q, (int(c[0] + R * math.sin(u)), int(c[1] - R * math.cos(u))), 21, ui.YELLOW, -1, cv2.LINE_AA)
    out[cut] = cv2.addWeighted(q, 0.86, out[cut], 0.14, 0)
    says = "HAND NOT SEEN" if not seen else "STRAIGHT" if not wheel.turn else "%s %d %%" % ("LEFT" if wheel.turn > 0 else "RIGHT", round(100 * abs(wheel.turn)))
    y = min(int(y), H + 20)
    if v is not None:
        ui.text(out, "%.1f" % (abs(v) * 0.036), x - 6, y - 74, 44, ui.WHITE, 700, "center", ui.ITALIC)
        ui.text(out, "km/h", x, y - 57, 14, ui.SOFT, 600, "center")
    ui.text(out, says, x, y - 60 + (0 if v is None else 28), 21 if len(says) < 12 else 17, ui.YELLOW, 700, "center")


def draw_boxes(out, gear, ready):
    """The gears as big boxes; the one that is in is yellow with dark letters and a thick white frame. ready: False = the hand must go to N first, so N is the yellow one"""
    boxes = [(name, hs.box(*place)) for place, name in hs.ROWS.items()]
    n = hs.COLUMNS[0] - hs.WIDE / 2, hs.N_AT - hs.N_HALF, hs.COLUMNS[-1] + hs.WIDE / 2, hs.N_AT + hs.N_HALF
    for name, (x0, y0, x1, y1) in [*boxes, (0, n)]:
        (x0, y0), (x1, y1) = at(x0, y0), at(x1, y1)
        x0, y0, x1, y1 = int(x0) + 3, int(y0) + 3, int(x1) - 3, int(y1) - 3
        on = name == (gear if ready else 0)
        ui.glass(out, x0, y0, x1 - x0, y1 - y0, ui.YELLOW if on else ui.DEEP, 0.80 if on else 0.42)
        cv2.rectangle(out, (x0, y0), (x1, y1), ui.WHITE, 6 if on else 2, cv2.LINE_AA)
        color = ui.INK if on else ui.WHITE
        if name == 0:
            ui.text(out, "N", x0 + 16, y0 + 54, 54, color, 700, face=ui.ITALIC)
            ui.text(out, "N FIRST: put your hand here" if not ready else "no gear, the car stops", x1 - 14, y1 - 14, 19, color, 700 if on else 600, "right")
        else:
            ui.text(out, "R" if name == hs.R else str(name), x0 + 12, y0 + 46, 48, color, 700, face=ui.ITALIC)
            if name == hs.R:
                ui.text(out, "BACK", x1 - 12, y1 - 12, 18, color, 700, "right")


def advice(camera, ready=True, road=True):
    """What the person should do now: big words, smaller words; ("", "") = nothing, just drive"""
    eyes = camera.eyes
    if camera.word:
        return camera.word, ""
    if eyes.state != "FOLLOW" and ": " in eyes.hint:     # what went wrong, and what helps
        wrong, helps = eyes.hint.split(": ", 1)
        return "!  " + wrong, "What helps: %s." % helps
    if eyes.state == "EMPTY":
        return "1 of 2:  " + eyes.hint, "The camera must see your place once without hands."
    if eyes.state == "HOLD":
        return "2 of 2:  " + eyes.hint, "Two fists, knuckles to the screen, for 2 seconds. It does not see them? Hands down, then L."
    if time.perf_counter() - camera.t_seen > GONE_S:
        return "!  HANDS NOT SEEN, THE CAR STOPS", "Put both fists back to the marks with the ?.   L = learn them again"
    if not road:
        return "!  NO PICTURE FROM THE CAR, THE HANDS DO NOT DRIVE", "Without the car you can practise: wheel and gears follow your hands."
    if not ready:
        return "MOVE YOUR RIGHT HAND TO N, then your hands drive", "Up = 1 3 5.   Down = 2 4 6 and R (back).   Middle = N = stop."
    return "", ""


def plate(out, big, small, y=62):
    """The words for the person on a dark plate, at the top in the middle"""
    if big:
        size = 27 if len(big) < 42 else 21
        wide = 640 if len(big) < 42 else 700
        ui.sheet(out, 640 - wide // 2, y, wide, 74 if small else 48, lift=5)
        cv2.rectangle(out, (640 - wide // 2, y), (640 - wide // 2 + 7, y + (73 if small else 47)), ui.YELLOW, -1)
        line(out, big, 640, y + 33, size, wide - 40, ui.TEXT, 700)
        if small:
            line(out, small, 640, y + 60, 16, wide - 40, ui.SOFT, 500)


def draw(out, camera, ready=True, road=True, v=None, photo=True, at_mouse=(-1, -1), car=None):
    """Everything of the hands over the picture of the car (1280 x 720, it is changed itself). ready: may the hands drive, or must the stick go to N first? road: is there a picture of the car?
    v: speed (cm/s). photo: False = nothing of the person is drawn, for the film that is saved. car: the picture of the car alone, small beside the big picture of the person while the hands are learned"""
    with camera.lock:
        view, wheel, stick, seen = camera.view, camera.wheel, camera.stick, time.perf_counter() - camera.t_seen < GONE_S
        eyes, found = camera.eyes, list(camera.eyes.hands)
    if not camera.on or view is None:
        x0, y0, x1, y1 = BUTTON
        ui.sheet(out, x0 - 40, y0 - 84, x1 - x0 + 80, 300, lift=8)
        ui.stripe(out, x0 - 40, y0 - 81, x1 - x0 + 79)
        ui.text(out, "DRIVE WITH YOUR HANDS", 640, y0 - 28, 38, ui.TEXT, 700, "center", ui.ITALIC)
        if not camera.on:
            ui.Button("C   CAMERA ON", x0, y0, x1 - x0, y1 - y0, ui.YELLOW, 42).draw(out, at_mouse)
        else:
            ui.text(out, "THE CAMERA STARTS ...", 640, y0 + 60, 30, ui.YELLOW, 700, "center")
        line(out, camera.word if camera.word and not camera.on else "Left hand = steering wheel.   Right hand = gears, up and down.", 640, y1 + 44, 20, 560, ui.YELLOW if camera.word else ui.TEXT)
        line(out, "Your picture is not saved and not sent.   The arrow keys always work and always win.", 640, y1 + 76, 16, 560, ui.SOFT, 500)
        return out
    state, rests = eyes.state, list(eyes.rest)           # the camera part goes on meanwhile and may begin to learn anew
    if state != "FOLLOW" or None in rests:
        out[:] = whole(view) if photo else ui.floor()
        if car is not None:
            out[96:276, 940:1260] = cv2.resize(car, (320, 180))
            cv2.rectangle(out, (940, 96), (1260, 276), ui.WHITE, 2)
        for (x, y), name in zip(he.CIRCLES, ("STEERING WHEEL", "GEARS")):
            x, y = at(x, y)
            ring(out, x, y, 0.066 * W, ui.WHITE, 6)
            if state == "HOLD" and eyes.done:
                ring(out, x, y, 0.082 * W, ui.YELLOW, 14, eyes.done)
            ui.glass(out, x - 140, y + 118, 280, 42, ui.NIGHT, 0.8)
            ui.text(out, name, x, y + 148, 24, ui.WHITE, 700, "center", ui.ITALIC)
        x, y = at(*he.OVAL[:2])                          # here the face belongs: it has the colour of the hands, so the program must know it
        for c, thick in ((ui.NIGHT, 10), (ui.YELLOW if state == "EMPTY" else ui.WHITE, 5)):
            cv2.ellipse(out, (int(x), int(y)), (int(he.OVAL[2] * W), int(1.4 * he.OVAL[2] * W)), 0, 0, 360, c, thick, cv2.LINE_AA)
        if state == "EMPTY":
            ui.glass(out, x - 60, y + 160, 120, 38, ui.NIGHT, 0.8)
            ui.text(out, "FACE", x, y + 187, 24, ui.YELLOW, 700, "center", ui.ITALIC)
        plate(out, *advice(camera), y=12)
        return out
    if not seen:                                         # nobody steers: straight on, no gear. The whole person is shown, so the hands find their places again
        wheel, stick = hs.Wheel(), hs.Stick()
        if photo:
            cv2.addWeighted(out, 0.45, whole(view), 0.55, 0, dst=out)
    draw_boxes(out, stick.gear, ready or not road)       # who practises without the car wants to see the gear too
    draw_wheel(out, rests[0], wheel, v, seen)
    for i, (q, rest) in enumerate(zip(found, rests)):
        if seen and q:
            if photo:
                hand(out, view, q)
            ring(out, *at(q.x, q.y), 1.25 * q.r * W, ui.YELLOW, 5)
        else:                                            # where the hand is expected
            x, y = at(rest.x, rest.y) if i == 0 else at(*he.CIRCLES[1])
            ring(out, x, y, 1.3 * rest.r * W, ui.ORANGE, 8)
            ui.text(out, "?", x, y + 24, 66, ui.WHITE, 700, "center")
    if seen and found[1] and stick.gear:                 # the hand covers the number of its box: it stands beside the hand too
        x, y = at(found[1].x, found[1].y)
        x, y = int(min(x + 1.05 * found[1].r * W, W - 40)), int(max(y - 1.05 * found[1].r * W, 40))
        cv2.circle(out, (x, y), 33, ui.NIGHT, -1, cv2.LINE_AA)
        cv2.circle(out, (x, y), 30, ui.YELLOW, -1, cv2.LINE_AA)
        ui.text(out, "R" if stick.gear == hs.R else str(stick.gear), x, y + 16, 44, ui.INK, 700, "center")
    plate(out, *advice(camera, ready, road))
    return out
