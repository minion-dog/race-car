"""What the driver with the hands sees, in the design of the simulator: the car's own picture fills the window, over it lie a small steering wheel on the left and the small plate of the
gears on the right, and at the top a mirror with the person and all points of the hands. Only drawing: nothing here steers. Hand Car (hand_car.py) and the simulator use it."""
import importlib.util
import time
from pathlib import Path

import cv2
import numpy as np

import cockpit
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

W, H = 1280, 720
BUTTON = 380, 300, 900, 400                              # the button that switches the laptop's camera on: x, y, x, y
WHEEL, WHEEL_AT = 92, (230, 585)                         # radius of the wheel and its middle (pixels): small, so that the road can be seen (wish of 29 Dec 2026)
TURNS = 1.7                                              # so far the drawn wheel turns when the front wheels are turned all the way (rad)
WORD_AT = 228                                            # here is the word of the instruments while the mirror takes its place at the top


def whole(view):
    """The picture of the laptop's camera, as big as the window; what is higher or lower than the window is cut off. -> picture, and by how much it was moved up (pixels)"""
    big, out = cv2.resize(view, (W, round(W * view.shape[0] / view.shape[1]))), np.full((H, W, 3), ui.NIGHT, np.uint8)
    up = max(big.shape[0] - H, 0) // 2
    n = min(big.shape[0], H)
    out[:n] = big[up:up + n]
    return out, up


def draw_wheel(out, wheel, v, seen):
    """The racing wheel. It turns with the hand; below its middle: the speed and how far it is turned"""
    x, y = WHEEL_AT
    cockpit.draw_wheel(out, x, y, WHEEL, max(-1.0, min(1.0, wheel.cm / hs.FULL)) * TURNS, ui)
    says = "NO HAND" if not seen else "STRAIGHT" if not wheel.turn else "%s %d %%" % ("LEFT" if wheel.turn > 0 else "RIGHT", round(100 * abs(wheel.turn)))
    ui.glass(out, x - 112, 655, 224, 36, ui.NIGHT, 0.8)
    if v is not None:
        ui.text(out, "%.1f" % (abs(v) * 0.036), x - 82, 682, 25, ui.WHITE, 700, "center", ui.ITALIC)
        ui.text(out, "km/h", x - 58, 681, 13, ui.SOFT, 600)
    line(out, says, x if v is None else x + 46, 680, 19, 116 if v is not None else 210, ui.YELLOW, 700)


def draw_gears(out, stick, ready):
    """The metal plate with the slots of the gears, and the knob where the stick is. ready: False = the hand must go to N first, so the way across is yellow"""
    img, there, x, y = cockpit.gate(ui)
    cockpit.over(out, img, there, x, y)
    if not ready:
        first, middle, step = cockpit.GEARS
        cv2.line(out, (first, middle), (first + 3 * step, middle), ui.YELLOW, cockpit.SLOT, cv2.LINE_AA)
    cockpit.knob(out, *cockpit.in_slot(stick), gear_name(stick.gear), ui)


def gear_name(gear):
    return "N" if not gear else "R" if gear == hs.R else str(gear)


def advice(camera, ready=True, road=True):
    """What the person should do now: big words, smaller words; ("", "") = nothing, just drive"""
    eyes = camera.eyes
    if camera.word:
        return camera.word, ""
    left, right = eyes.found
    if eyes.state != "FOLLOW":
        if left and right:
            return "HOLD BOTH HANDS STILL FOR A MOMENT", "Where they are now: the left one takes the steering wheel, the right one the gears."
        if left or right:
            return "NOW YOUR %s HAND TOO" % ("RIGHT" if left else "LEFT"), "Anywhere in the picture, open or as a fist."
        return "SHOW BOTH HANDS TO THE CAMERA", "Anywhere in the picture, open or as fists. Left = steering wheel, right = gears."
    if time.perf_counter() - camera.t_seen > GONE_S:
        return ("HOLD YOUR LEFT HAND STILL FOR A MOMENT" if left else "!  LEFT HAND NOT SEEN, THE CAR STOPS"), "Where you hold it still, the wheel is straight again. The gear stays in."
    if not road:
        return "!  NO PICTURE FROM THE CAR, THE HANDS DO NOT DRIVE", "Without the car you can practise: wheel and gears follow your hands."
    if not ready:
        return "RIGHT HAND TO THE MIDDLE (N), then your hands drive", "Up = 1 3 5.   Down = 2 4 6 and R (back).   Middle = N = stop."
    return "", ""


def mirrored(camera):
    """Does draw() lay the wheel, the plate of the gears and the mirror over the picture? Not before both hands have taken hold"""
    return camera.on and camera.view is not None and camera.eyes.state == "FOLLOW"


def draw(out, camera, ready=True, road=True, v=None, photo=True, at_mouse=(-1, -1), car=None, things=(), word=""):
    """Everything of the hands over the picture of the car (1280 x 720, it is changed itself). ready: may the hands drive, or must the stick go to N first? road: is there a picture of the car?
    v: speed (cm/s). photo: False = nothing of the person is drawn, for the film that is saved. car: the picture of the car alone, small beside the big picture of the person before the hands have taken hold.
    things: what the car sees, [(name, cm)]. word: the word of the instruments; the mirror lies where it was, so it is written below it"""
    cockpit.prepare(WHEEL, ui)                       # only the first time, on the page with the button
    with camera.lock:
        view, wheel, stick, seen = camera.view, camera.wheel, camera.stick, time.perf_counter() - camera.t_seen < GONE_S
        state, found = camera.eyes.state, list(camera.eyes.found)
    if not camera.on or view is None:
        x0, y0, x1, y1 = BUTTON
        ui.sheet(out, x0 - 40, y0 - 84, x1 - x0 + 80, 300, lift=8)
        ui.stripe(out, x0 - 40, y0 - 81, x1 - x0 + 79)
        ui.text(out, "DRIVE WITH YOUR HANDS", 640, y0 - 28, 38, ui.TEXT, 700, "center", ui.ITALIC)
        if not camera.on:
            ui.Button("C   CAMERA ON", x0, y0, x1 - x0, y1 - y0, ui.YELLOW, 42).draw(out, at_mouse)
        else:
            ui.text(out, "THE CAMERA STARTS ...", 640, y0 + 60, 30, ui.YELLOW, 700, "center")
        line(out, camera.word if camera.word and not camera.on else "Left hand = steering wheel.   Right hand = gears.   Anywhere, nothing to learn.", 640, y1 + 44, 20, 560, ui.YELLOW if camera.word else ui.TEXT)
        line(out, "Your picture is not saved and not sent.   The arrow keys always work and always win.", 640, y1 + 76, 16, 560, ui.SOFT, 500)
        return out
    words = "STEERING WHEEL", "GEARS"
    if state != "FOLLOW":
        big, up = whole(view)
        out[:] = big if photo else ui.floor()
        if car is not None:
            out[96:276, 940:1260] = cv2.resize(car, (320, 180))
            cv2.rectangle(out, (940, 96), (1260, 276), ui.WHITE, 2)
        for q, name in zip(found, words):
            if q:
                cockpit.hand(out, q.points * W - (0, up), ui, 5)
                x, y = int(q.x * W), int(min(q.points[:, 1].max() * W - up + 14, 640))
                ui.glass(out, x - 120, y, 240, 38, ui.NIGHT, 0.8)
                ui.text(out, name, x, y + 27, 22, ui.WHITE, 700, "center", ui.ITALIC)
        plate(out, *advice(camera), y=12)
        return out
    if not seen:                                         # nobody steers: straight on. The gear stays where it is
        wheel = hs.Wheel()
    draw_gears(out, stick, ready or not road)            # who practises without the car wants to see the gear too
    draw_wheel(out, wheel, v, seen)
    cockpit.draw_mirror(out, view if photo else None, [(q, name) for q, name in zip(found, ("WHEEL", "GEAR " + gear_name(stick.gear) if stick.gear else "N")) if q], ui)
    big, small = advice(camera, ready, road)
    if big:
        plate(out, big, small, y=190)
    else:
        cockpit.draw_things(out, things, ui)
    if word:
        size = 27 if len(word) < 24 else 19
        wide, y = cv2.getTextSize((W, H), word, (0, 0), ui.SANS, size, 700)[2] + 60, WORD_AT + 44 * bool(big)
        ui.glass(out, 640 - wide // 2, y, wide, 36, ui.NIGHT, 0.72)
        ui.text(out, word, 640, y + 18 + round(0.36 * size), size, ui.WHITE, 700, "center", ui.ITALIC)
    return out
