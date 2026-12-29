"""What the driver with the hands sees, in the design of the simulator: the car's own picture fills the window, over it lie a big steering wheel and the big boxes of the gears, and in them the real hands of the
person, cut out of the picture of the laptop's camera. Only drawing: nothing here steers. Hand Car (hand_car.py) and the simulator use it."""
import importlib.util
import math
import time
from pathlib import Path

import cv2
import numpy as np

import cockpit
import hand_eyes as he
import hand_stick as hs
from hand_camera import GONE_S


def design():
    """menu/skin.py: the design of the simulator for all windows"""
    spec = importlib.util.spec_from_file_location("race_skin", Path(__file__).resolve().parent.parent / "menu" / "skin.py")
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


skin = design()
ui, WayHud, line, plate = skin.ui, skin.WayHud, skin.line, skin.plate

W, H, DOWN = 1280, 720, 50                               # the window; so many pixels lower than in the camera's picture everything lies: above are the laps and the round map
BUTTON = 380, 300, 900, 400                              # the button that switches the laptop's camera on: x, y, x, y
WHEEL, WHEEL_AT = 215, 575                                # radius of the wheel and how low its middle lies (pixels)
HELD = 0.80                                              # the hands on the wheel and on the stick are drawn so much smaller than they are, so one sees the wheel and the plate too
WORD_AT = 196                                            # here is the word of the instruments while the mirror takes its place at the top


def at(x, y):
    """From a place in the camera's picture (shares of its width) to pixels of the window"""
    return x * W, y * W + DOWN


def whole(view):
    """The picture of the laptop's camera, as big as the window"""
    big, out = cv2.resize(view, (W, round(W * view.shape[0] / view.shape[1]))), np.full((H, W, 3), ui.NIGHT, np.uint8)
    n = min(big.shape[0], H - DOWN)
    out[DOWN:DOWN + n] = big[:n]
    return out


def ring(out, x, y, r, color, thick=6, share=1.0):
    for c, w in ((ui.NIGHT, thick + 5), (color, thick)):
        cv2.ellipse(out, (int(x), int(y)), (int(r), int(r)), -90, 0, 360 * share, c, w, cv2.LINE_AA)


def hand(out, view, q, x, y, size=HELD):
    """The real hand, cut out round, with its middle at x, y of the window: so the person sees it on the wheel and on the stick"""
    m, k = int(1.38 * q.r * W * size), W / view.shape[1] * size
    if m < 2:
        return
    A = np.float32([[1 / k, 0, q.x * view.shape[1] - m / k], [0, 1 / k, q.y * view.shape[1] - m / k]])
    part = cv2.warpAffine(view, A, (2 * m, 2 * m), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    mask = np.zeros((2 * m, 2 * m), np.uint8)
    cv2.circle(mask, (m, m), int(0.9 * m), 255, -1)
    cockpit.over(out, part, cv2.blur(mask, (9, 9)).astype(np.float32) / 255, x - m, y - m)


def draw_wheel(out, rest, wheel, v, seen):
    """The big racing wheel. It turns with the hand; below its middle: the speed and how far it is turned. -> where the hand holds it"""
    x, y = at(rest.x, 0)[0], WHEEL_AT
    a = math.asin(max(-0.95, min(0.95, wheel.cm * rest.r * W / hs.FIST / WHEEL)))
    cockpit.draw_wheel(out, x, y, WHEEL, a, ui)
    says = "HAND NOT SEEN" if not seen else "STRAIGHT" if not wheel.turn else "%s %d %%" % ("LEFT" if wheel.turn > 0 else "RIGHT", round(100 * abs(wheel.turn)))
    ui.glass(out, x - 145, 652, 290, 40, ui.NIGHT, 0.85)
    if v is not None:
        ui.text(out, "%.1f" % (abs(v) * 0.036), x - 84, 683, 32, ui.WHITE, 700, "center", ui.ITALIC)
        ui.text(out, "km/h", x - 56, 682, 14, ui.SOFT, 600)
    line(out, says, x if v is None else x + 62, 680, 21, 150 if v is not None else 270, ui.YELLOW, 700)
    return x + 0.88 * WHEEL * math.sin(a), y - 0.88 * WHEEL * math.cos(a)


def draw_gears(out, stick, ready):
    """The metal plate with the slots of the gears. ready: False = the hand must go to N first, so that is written into the way across. -> where the stick is"""
    img, there, x, y = cockpit.gate(at, ui)
    cockpit.over(out, img, there, x, y)
    spots, middle = cockpit.lanes(at)
    X = [q[0] for q in spots.values()]
    if not ready:
        cv2.line(out, (int(min(X)), int(middle)), (int(max(X)), int(middle)), ui.YELLOW, cockpit.SLOT, cv2.LINE_AA)
    if ready:
        line(out, "N = STOP", (spots[6][0] + spots[hs.R][0]) / 2, middle + 7, 19, 100, ui.WHITE, 700)
    else:
        line(out, "N FIRST: put your hand here", (min(X) + max(X)) / 2, middle + 7, 21, 400, ui.INK, 700)
    return cockpit.in_slot(at, stick.x, stick.up, stick.gear)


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


def mirrored(camera):
    """Does draw() lay the wheel, the plate of the gears and the mirror over the picture? Not before the hands are learned"""
    return camera.on and camera.view is not None and camera.eyes.state == "FOLLOW"


def draw(out, camera, ready=True, road=True, v=None, photo=True, at_mouse=(-1, -1), car=None, things=(), word=""):
    """Everything of the hands over the picture of the car (1280 x 720, it is changed itself). ready: may the hands drive, or must the stick go to N first? road: is there a picture of the car?
    v: speed (cm/s). photo: False = nothing of the person is drawn, for the film that is saved. car: the picture of the car alone, small beside the big picture of the person while the hands are learned.
    things: what the car sees, [(name, cm)]. word: the word of the instruments; the mirror lies where it was, so it is written below it"""
    cockpit.prepare(WHEEL, at, ui)                       # only the first time, on the page with the button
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
    ready = ready or not road                            # who practises without the car wants to see the gear too
    stands = draw_gears(out, stick, ready)
    held = draw_wheel(out, rests[0], wheel, v, seen)
    name = "N" if not stick.gear else "R" if stick.gear == hs.R else str(stick.gear)
    for i, (q, rest, (x, y)) in enumerate(zip(found, rests, (held, stands))):
        if seen and q:
            low = 0 if i == 0 else 26                    # the fist holds the stick just below its knob
            if photo:
                hand(out, view, q, x, y + low)
            ring(out, x, y + low, 1.25 * q.r * W * HELD, ui.YELLOW, 4)
        else:                                            # the hand is expected here
            ring(out, x, y, 1.3 * rest.r * W * HELD, ui.ORANGE, 8)
            ui.text(out, "?", x, y + 24, 66, ui.WHITE, 700, "center")
    if seen and found[1]:                                # the knob is above the hand, so one can always read the gear
        cockpit.knob(out, stands[0], stands[1] - 46, name, ui)
    marks = [(q.x, q.y, q.r, words) for q, words in zip(found, ("WHEEL", "GEAR " + name if stick.gear else "N")) if seen and q]
    cockpit.draw_mirror(out, view if photo else None, marks, ui)
    big, small = advice(camera, ready, road)
    if big:
        plate(out, big, small, y=158)
    else:
        cockpit.draw_things(out, things, ui)
    if word:
        size = 27 if len(word) < 24 else 19
        wide, y = cv2.getTextSize((W, H), word, (0, 0), ui.SANS, size, 700)[2] + 60, WORD_AT + 44 * bool(big)
        ui.glass(out, 640 - wide // 2, y, wide, 36, ui.NIGHT, 0.72)
        ui.text(out, word, 640, y + 18 + round(0.36 * size), size, ui.WHITE, 700, "center", ui.ITALIC)
    return out
