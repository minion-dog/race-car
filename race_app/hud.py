"""hud.py - Race App dashboard v10 (frosted glass over the live car video, 1280 x 720).

    import hud
    H = hud.HUD()                       # once (loads fonts, builds the static layers lazily)
    view = H.draw(frame_bgr_1280x720, state)

draw() never throws: on any error it returns the plain frame with one line of text.
It draws IN PLACE on the given frame (pass a copy if you still need the clean picture) and returns it.

state keys (all optional; missing = sensible default):
    mode          "READY" | "DRIVING" | "KEEPS_TURNING" | "NO_LINE" | "BY_HAND" | "STOPPED" | "NO_VIDEO"
    message       one line under the state word (default text per mode)
    line_seen     READY only: False -> tells him to put the car on the dashed line first
    clock_s       race seconds LEFT (None = not racing, shows 1:00.0 dimmed)
    laps, best_lap_s, putbacks
    speed_cm_s    measured speed, None = cannot be measured ("?")
    throttle_pct  0..100
    steer_deg     + = LEFT, - = RIGHT (race_app.wheel_to_deg)
    max_steer_deg default 19
    fps, age_ms, response_s (None = not measured)
    on_s          seconds the car has been ON since B (None = B never pressed), full_s default 900
    rec           True while recording
    chain_cm      [(cm ahead, cm LEFT), ...] dashes it follows, nearest first (pilot.eyes.chain)
    target_cm     (cm ahead, cm LEFT) the point it aims at, or None
    cam           dict(f=270, cx=320, horizon=195, height_cm=3.1, w=640) camera at the analysis size
    pill_override (title, subtitle) to force the big centre message
"""
from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL = True
except Exception:                      # no Pillow: the OpenCV fallback below still works
    _PIL = False

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1280, 720
M = 24                                  # gap from the screen edge (floating elements)


def _bgr(hexs: str):
    h = hexs.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


# ---- the palette: ONE accent, everything else neutral (graphite, not flat black) ----
ACCENT = _bgr("#D9FF3F")        # "volt": status + main action only
ON_ACCENT = _bgr("#11140A")     # text on the accent
WHITE = _bgr("#F3F5F7")
TINT = np.array(_bgr("#10141A"), np.float32)   # glass tint (cool graphite)
INK = _bgr("#0D1014")           # text on white (alarm)

MODES = ("READY", "DRIVING", "KEEPS_TURNING", "NO_LINE", "BY_HAND", "STOPPED", "NO_VIDEO")
WORD = {"READY": "READY", "DRIVING": "DRIVING", "KEEPS_TURNING": "KEEPS TURNING", "NO_LINE": "NO LINE",
        "BY_HAND": "BY HAND", "STOPPED": "STOPPED", "NO_VIDEO": "NO VIDEO"}
MSG = {"READY": "The car sees the dashed line",
       "DRIVING": "Following the dashed line",
       "KEEPS_TURNING": "Line lost in the turn - holding the turn to find it",
       "NO_LINE": "Standing still - it sees no dashed line",
       "BY_HAND": "Hold a key to drive - let go and it stops",
       "STOPPED": "Stopped",
       "NO_VIDEO": "The car stopped by itself (no picture = no driving)"}
KEYS = {"READY": [("G", "race"), ("W A S D", "by hand"), ("B", "just charged"), ("Q", "quit")],
        "DRIVING": [("SPACE", "stop"), ("+ / -", "throttle"), ("L", "lap"), ("P", "put back")],
        "KEEPS_TURNING": [("SPACE", "stop"), ("+ / -", "throttle"), ("P", "put back")],
        "NO_LINE": [("SPACE", "stop"), ("P", "put back"), ("+ / -", "throttle")],
        "BY_HAND": [("W A S D", "hold to drive"), ("SPACE", "stop"), ("+ / -", "throttle"), ("G", "race")],
        "STOPPED": [("G", "race"), ("W A S D", "by hand"), ("B", "just charged"), ("Q", "quit")],
        "NO_VIDEO": [("Q", "quit")]}


# =====================================================================================
#  small image helpers (all work on uint8 BGR frames, sprites are premultiplied float32)
# =====================================================================================
class Sprite:
    """Premultiplied colour pm and inverse alpha ia, both uint8 3-channel, so blending is 2 fast OpenCV calls."""
    __slots__ = ("pm", "ia", "w", "h", "base")

    def __init__(self, pm, a=None, base=0, ia=None):
        if ia is None:                                  # built from float layers
            pm = np.clip(np.rint(pm), 0, 255).astype(np.uint8)
            ia = np.repeat(np.clip(np.rint(255.0 - a * 255.0), 0, 255).astype(np.uint8), 3, axis=2)
        self.pm, self.ia = np.ascontiguousarray(pm), np.ascontiguousarray(ia)
        self.h, self.w = self.pm.shape[:2]
        self.base = base


def _sprite_from_layers(w, h, layers):
    """layers: [(mask uint8 HxW, x, y, colour_bgr, opacity)] composited bottom -> top."""
    pm = np.zeros((h, w, 3), np.float32)
    a = np.zeros((h, w, 1), np.float32)
    for m, x, y, col, op in layers:
        mh, mw = m.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + mw, w), min(y + mh, h)
        if x1 <= x0 or y1 <= y0:
            continue
        ma = m[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) * (op / 65025.0)
        pm[y0:y1, x0:x1] = pm[y0:y1, x0:x1] * (1 - ma) + ma * np.array(col, np.float32)
        a[y0:y1, x0:x1] = a[y0:y1, x0:x1] * (1 - ma) + ma
    return Sprite(pm, a)


def _put(dst, x, y, s: Sprite):
    """Blend a premultiplied sprite onto dst at (x, y), clipped to the frame."""
    x, y = int(round(x)), int(round(y))
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + s.w, dst.shape[1]), min(y + s.h, dst.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    if x0 == x and y0 == y and x1 - x0 == s.w and y1 - y0 == s.h:
        ia, pm = s.ia, s.pm
    else:
        ia = s.ia[y0 - y:y1 - y, x0 - x:x1 - x]
        pm = s.pm[y0 - y:y1 - y, x0 - x:x1 - x]
    r = cv2.multiply(dst[y0:y1, x0:x1], ia, scale=1.0 / 255.0)
    dst[y0:y1, x0:x1] = cv2.add(r, pm)


def _ss_mask(w, h, painter, ss=4):
    """Anti-aliased mask: paint at ss x size with Pillow, scale down."""
    im = Image.new("L", (w * ss, h * ss), 0)
    painter(ImageDraw.Draw(im), ss)
    return np.asarray(im.resize((w, h), Image.LANCZOS))


def _rrect_mask(w, h, r, ss=4, inset=0.0, width=None):
    def p(d, s):
        box = [inset * s, inset * s, (w - inset) * s - 1, (h - inset) * s - 1]
        if width is None:
            d.rounded_rectangle(box, radius=max(r - inset, 0) * s, fill=255)
        else:
            d.rounded_rectangle(box, radius=max(r - inset, 0) * s, outline=255, width=max(1, int(width * s)))
    return _ss_mask(w, h, p, ss)


def _circle_mask(d, ss=4, inset=0.0, width=None):
    def p(dr, s):
        box = [inset * s, inset * s, (d - inset) * s - 1, (d - inset) * s - 1]
        if width is None:
            dr.ellipse(box, fill=255)
        else:
            dr.ellipse(box, outline=255, width=max(1, int(width * s)))
    return _ss_mask(d, d, p, ss)


# =====================================================================================
#  fonts: Windows first, then the open fonts shipped next to this file, then system
# =====================================================================================
WIN = r"C:\Windows\Fonts"


def _try_font(path, size, axes=None):
    try:
        if not os.path.exists(path):
            return None
        f = ImageFont.truetype(path, size)
        if axes:
            try:
                have = f.get_variation_axes()
                vals = []
                for ax in have:
                    nm = ax["name"].decode() if isinstance(ax["name"], bytes) else str(ax["name"])
                    vals.append(axes.get(nm.lower(), ax["default"]))
                f.set_variation_by_axes(vals)
            except Exception:
                pass
        return f
    except Exception:
        return None


class Fonts:
    """hero = condensed bold numbers and the state word; ui = small text; uib = small bold."""

    def __init__(self):
        self.cache = {}
        self.source = {}
        fdir = os.path.join(HERE, "fonts")
        self.plan = {
            "hero": [(os.path.join(WIN, "bahnschrift.ttf"), {"weight": 700, "width": 75}),
                     (os.path.join(fdir, "Roboto-wdth-wght.ttf"), {"weight": 760, "width": 75}),
                     ("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", None)],
            "heromid": [(os.path.join(WIN, "bahnschrift.ttf"), {"weight": 600, "width": 87}),
                        (os.path.join(fdir, "Roboto-wdth-wght.ttf"), {"weight": 620, "width": 80}),
                        ("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", None)],
            "ui": [(os.path.join(WIN, "segoeui.ttf"), None),
                   (os.path.join(fdir, "Inter-Medium.otf"), None),
                   ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", None)],
            "uib": [(os.path.join(WIN, "seguisb.ttf"), None),
                    (os.path.join(fdir, "Inter-SemiBold.otf"), None),
                    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", None)],
        }
        self.ok = _PIL and self.get("ui", 16) is not None and self.get("hero", 40) is not None

    def get(self, kind, size):
        k = (kind, size)
        if k not in self.cache:
            f = None
            for path, axes in self.plan[kind]:
                f = _try_font(path, size, axes)
                if f is not None:
                    self.source[kind] = os.path.basename(path)
                    break
            self.cache[k] = f
        return self.cache[k]


# =====================================================================================
#  the HUD
# =====================================================================================
class HUD:
    def __init__(self):
        self.F = Fonts()
        self.txt = {}            # (text, kind, size, colour, opacity, tab) -> Sprite
        self.static = {}         # static layers
        self.last_ms = 0.0

    # ------------------------------------------------------------------ text
    def text(self, s, kind, size, col=WHITE, op=1.0, tab=False):
        """Sprite of one line of text. base = baseline row. tab = digits in equal cells (tabular)."""
        key = (s, kind, size, col, op, tab)
        sp = self.txt.get(key)
        if sp is not None:
            return sp
        if len(self.txt) > 3000:
            self.txt.clear()
        f = self.F.get(kind, size)
        asc, desc = f.getmetrics()
        if tab:
            cell = max(f.getlength(c) for c in "0123456789")
            xs, x = [], 0.0
            for c in s:
                adv = cell if c.isdigit() else f.getlength(c)
                xs.append((c, x + (adv - f.getlength(c)) / 2))
                x += adv
            width = int(math.ceil(x)) + 4
        else:
            width = int(math.ceil(f.getlength(s))) + 4
        im = Image.new("L", (max(width, 1), asc + desc + 4), 0)
        d = ImageDraw.Draw(im)
        if tab:
            for c, cx in xs:
                d.text((2 + cx, 2 + asc), c, font=f, fill=255, anchor="ls")
        else:
            d.text((2, 2 + asc), s, font=f, fill=255, anchor="ls")
        m = np.asarray(im)
        sp = _sprite_from_layers(m.shape[1], m.shape[0], [(m, 0, 0, col, op * 255)])
        sp.base = 2 + asc
        self.txt[key] = sp
        return sp

    def put_text(self, dst, s, x, baseline, kind, size, col=WHITE, op=1.0, align="l", tab=False):
        sp = self.text(s, kind, size, col, op, tab)
        if align == "c":
            x -= sp.w / 2
        elif align == "r":
            x -= sp.w
        _put(dst, x - 2, baseline - sp.base, sp)
        return sp.w - 4

    def tw(self, s, kind, size, tab=False):
        return self.text(s, kind, size, WHITE, 1.0, tab).w - 4

    # ------------------------------------------------------------------ glass
    def _glass_parts(self, w, h, r, shape):
        key = ("glass", w, h, r, shape)
        g = self.static.get(key)
        if g is None:
            S = 16                                            # shadow spread
            if shape == "circle":
                mask = _circle_mask(w).astype(np.float32)[..., None] / 255
                border = _circle_mask(w, inset=0.5, width=1.0)
                hi = _circle_mask(w, inset=1.5, width=1.0)
            else:
                mask = _rrect_mask(w, h, r).astype(np.float32)[..., None] / 255
                border = _rrect_mask(w, h, r, inset=0.5, width=1.0)
                hi = None
            sh = np.zeros((h + 2 * S, w + 2 * S), np.float32)
            sh[S + 6:S + 6 + h, S:S + w] = mask[..., 0]       # 6 px lower: light from above
            sh = cv2.GaussianBlur(sh, (0, 0), 9)
            sh = sh * (1 - np.pad(mask[..., 0], S)) * 0.45    # only outside the panel
            layers = [(border, 0, 0, WHITE, 0.16 * 255)]
            if hi is not None:
                top = hi.copy()
                top[h // 2:, :] = 0
                layers.append((top, 0, 0, WHITE, 0.06 * 255))
            m2 = np.ascontiguousarray(mask[..., 0])
            g = (m2, np.ascontiguousarray(1.0 - m2), sh, S, _sprite_from_layers(w, h, layers), {})
            self.static[key] = g
        return g

    def glass(self, dst, x, y, w, h, r=22, shape="rrect", strength=1.0, solid=None):
        """Frosted glass: soft shadow, blurred + tinted video, 1 px light inner border.
        The tint gets darker over a bright board so white text keeps its contrast.
        solid = colour: an opaque panel (used for the alarm / the action pill)."""
        mask, imask, sh, S, border, cc = self._glass_parts(w, h, r, shape)
        # shadow (uint8 factor image, cached per strength)
        fac = cc.get(("sh", strength))
        if fac is None:
            fac = np.repeat(np.clip(np.rint(255.0 * (1.0 - sh[..., None] * strength)), 0, 255).astype(np.uint8), 3, axis=2)
            cc[("sh", strength)] = fac
        x0, y0 = x - S, y - S
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x0 + w + 2 * S, W), min(y0 + h + 2 * S, H)
        if cx1 > cx0 and cy1 > cy0:
            dst[cy0:cy1, cx0:cx1] = cv2.multiply(dst[cy0:cy1, cx0:cx1], fac[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0],
                                                 scale=1.0 / 255.0)
        reg = dst[y:y + h, x:x + w]
        if reg.shape[0] != h or reg.shape[1] != w:
            return
        if solid is not None:
            top = cc.get(("solid", solid))
            if top is None:
                top = np.empty((h, w, 3), np.uint8)
                top[:] = solid
                cc[("solid", solid)] = top
        else:
            small = cv2.resize(reg, (max(w // 6, 2), max(h // 6, 2)), interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 1.6)
            blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
            lum = float(small.mean())
            t = float(np.clip(0.52 + (lum - 80.0) / 255.0 * 0.55, 0.52, 0.84)) * strength
            tint = cc.get("tint")
            if tint is None:
                tint = np.empty((h, w, 3), np.uint8)
                tint[:] = TINT.astype(np.uint8)
                cc["tint"] = tint
            top = cv2.addWeighted(blur, 1.0 - t, tint, t, 0.0)
        dst[y:y + h, x:x + w] = cv2.blendLinear(top, np.ascontiguousarray(reg), mask, imask)
        if solid is None:
            _put(dst, x, y, border)

    # ------------------------------------------------------------------ glyphs (shapes, no emoji)
    def glyph(self, mode, size, col, turn_left=False):
        key = ("glyph", mode, size, col, turn_left)
        g = self.static.get(key)
        if g is not None:
            return g
        s = size

        def paint(d, k):
            S = s * k
            lw = max(1, int(0.13 * S))
            if mode == "READY":                        # ring: ready, waiting
                d.ellipse([lw, lw, S - lw, S - lw], outline=255, width=lw)
                d.ellipse([S * .36, S * .36, S * .64, S * .64], fill=255)
            elif mode == "DRIVING":                    # play triangle
                d.polygon([(S * .18, S * .08), (S * .92, S * .5), (S * .18, S * .92)], fill=255)
            elif mode == "KEEPS_TURNING":              # clockwise arrow = turning right (mirrored for left)
                bb = [S * .12, S * .12, S * .88, S * .88]
                d.arc(bb, 160, 405, fill=255, width=lw)
                th = math.radians(405)
                cx, cy, r = S / 2, S / 2, S * .38 - lw / 2
                px, py = cx + r * math.cos(th), cy + r * math.sin(th)
                tx, ty = -math.sin(th), math.cos(th)          # clockwise tangent (y down)
                nx, ny = math.cos(th), math.sin(th)
                L, Wd = S * .30, S * .21
                d.polygon([(px + tx * L * .75, py + ty * L * .75),
                           (px - tx * L * .25 + nx * Wd, py - ty * L * .25 + ny * Wd),
                           (px - tx * L * .25 - nx * Wd, py - ty * L * .25 - ny * Wd)], fill=255)
            elif mode == "NO_LINE":                    # pause bars: standing
                d.rounded_rectangle([S * .18, S * .1, S * .42, S * .9], radius=S * .05, fill=255)
                d.rounded_rectangle([S * .58, S * .1, S * .82, S * .9], radius=S * .05, fill=255)
            elif mode == "BY_HAND":                    # W A S D keys
                q = S * .28
                g_ = S * .06
                cx = S / 2
                d.rounded_rectangle([cx - q / 2, S * .14, cx + q / 2, S * .14 + q], radius=q * .2, fill=255)
                y2 = S * .14 + q + g_
                for i in (-1, 0, 1):
                    x0 = cx - q / 2 + i * (q + g_)
                    d.rounded_rectangle([x0, y2, x0 + q, y2 + q], radius=q * .2, fill=255)
            elif mode == "STOPPED":                    # square
                d.rounded_rectangle([S * .14, S * .14, S * .86, S * .86], radius=S * .1, fill=255)
            elif mode == "NO_VIDEO":                   # warning triangle with a bar and a dot cut out
                d.polygon([(S * .5, S * .06), (S * .96, S * .9), (S * .04, S * .9)], fill=255)
                d.rounded_rectangle([S * .455, S * .34, S * .545, S * .64], radius=S * .03, fill=0)
                d.ellipse([S * .45, S * .70, S * .55, S * .80], fill=0)

        m = _ss_mask(s, s, paint)
        if mode == "KEEPS_TURNING" and turn_left:
            m = m[:, ::-1].copy()
        g = _sprite_from_layers(s, s, [(m, 0, 0, col, 255)])
        self.static[key] = g
        return g

    # ------------------------------------------------------------------ keycaps row
    def keys_sprite(self, items, max_w, col=WHITE, dark=False):
        key = ("keys", tuple(items), max_w, col, dark)
        sp = self.static.get(key)
        if sp is not None:
            return sp
        fs, kh, gap = 15, 26, 13
        f = self.F.get("uib", fs)
        fl = self.F.get("ui", fs)
        asc, _ = f.getmetrics()
        rows, cur, x = [], [], 0
        widths = []
        for k, lab in items:
            kw = int(f.getlength(k)) + 16
            lw = int(fl.getlength(lab))
            iw = kw + 7 + lw
            if cur and x + iw > max_w:
                rows.append(cur); widths.append(x - gap); cur, x = [], 0
            cur.append((k, lab, x, kw))
            x += iw + gap
        if cur:
            rows.append(cur); widths.append(x - gap)
        wtot = max(widths) if widths else 1
        htot = len(rows) * kh + (len(rows) - 1) * 8
        layers = []
        for ri, row in enumerate(rows):
            y = ri * (kh + 8)
            for k, lab, x, kw in row:
                cap = _rrect_mask(kw, kh, 6, inset=0.5, width=1.3)
                layers.append((cap, x, y, col, 0.55 * 255))
                im = Image.new("L", (kw, kh), 0)
                ImageDraw.Draw(im).text((kw / 2, kh / 2 + 1), k, font=f, fill=255, anchor="mm")
                layers.append((np.asarray(im), x, y, col, 255))
                im2 = Image.new("L", (int(fl.getlength(lab)) + 4, kh), 0)
                ImageDraw.Draw(im2).text((0, kh / 2 + 1), lab, font=fl, fill=255, anchor="lm")
                layers.append((np.asarray(im2), x + kw + 7, y, col, 0.72 * 255))
        sp = _sprite_from_layers(int(wtot) + 2, htot, layers)
        self.static[key] = sp
        return sp

    # ------------------------------------------------------------------ gauges (static art + angle maps)
    def _speed_art(self, D):
        key = ("speedo", D)
        g = self.static.get(key)
        if g is not None:
            return g
        N, a0, a1 = 40, 135.0, 405.0
        c = D / 2
        r_out, r_in = c - 12, c - 30
        seg = (a1 - a0) / N

        def ring(d, k):
            for i in range(N):
                s0 = a0 + i * seg + 0.9
                s1 = a0 + (i + 1) * seg - 0.9
                pts = []
                for aa in np.linspace(s0, s1, 5):
                    t = math.radians(aa)
                    pts.append(((c + r_out * math.cos(t)) * k, (c + r_out * math.sin(t)) * k))
                for aa in np.linspace(s1, s0, 5):
                    t = math.radians(aa)
                    pts.append(((c + r_in * math.cos(t)) * k, (c + r_in * math.sin(t)) * k))
                d.polygon(pts, fill=255)
        segm = _ss_mask(D, D, ring)
        # throttle: thin continuous arc inside the segments
        r_t = r_in - 8

        def tarc(d, k):
            d.arc([(c - r_t) * k, (c - r_t) * k, (c + r_t) * k, (c + r_t) * k], a0, a1, fill=255, width=int(4 * k))
        tm = _ss_mask(D, D, tarc)
        # tick numbers 0..80
        lab_layers = []
        f = self.F.get("ui", 13)
        for i, v in ((1, 20), (2, 40), (3, 60)):          # 0 and 80 sit where the "?" hint goes: left out
            t = math.radians(a0 + (a1 - a0) * i / 4)
            rr = r_t - 20
            im = Image.new("L", (40, 20), 0)
            ImageDraw.Draw(im).text((20, 10), str(v), font=f, fill=255, anchor="mm")
            lab_layers.append((np.asarray(im), int(c + rr * math.cos(t) - 20), int(c + rr * math.sin(t) - 10), WHITE, 0.45 * 255))
        yy, xx = np.mgrid[0:D, 0:D].astype(np.float32) - c + 0.5
        ang = (np.degrees(np.arctan2(yy, xx)) - a0) % 360.0          # 0 at the start of the sweep
        off = _sprite_from_layers(D, D, [(segm, 0, 0, WHITE, 0.16 * 255), (tm, 0, 0, WHITE, 0.12 * 255)] + lab_layers)
        base = [(tm, 0, 0, WHITE, 0.12 * 255)] + lab_layers
        on_s = _sprite_from_layers(D, D, [(segm, 0, 0, WHITE, 255)] + base)
        on_t = _sprite_from_layers(D, D, [(segm, 0, 0, WHITE, 0.16 * 255), (tm, 0, 0, WHITE, 0.85 * 255)] + lab_layers)
        tmask = (tm > 0)[..., None]
        g = dict(off=off, on_s=on_s, on_t=on_t, ang=ang[..., None], seg=seg, N=N, sweep=a1 - a0, tmask=tmask)
        self.static[key] = g
        return g

    def _steer_art(self, Wd, R):
        key = ("steer", Wd, R)
        g = self.static.get(key)
        if g is not None:
            return g
        N = 12                                       # segments per side
        Hh = R + 8
        cx, cy = Wd / 2, R + 4
        r_out, r_in = R, R - 16
        seg = 90.0 / N

        def ring(d, k):
            for side in (-1, 1):
                for i in range(N):
                    s0, s1 = i * seg + 0.9, (i + 1) * seg - 0.9
                    pts = []
                    for aa in np.linspace(s0, s1, 4):
                        t = math.radians(-90 + side * aa)
                        pts.append(((cx + r_out * math.cos(t)) * k, (cy + r_out * math.sin(t)) * k))
                    for aa in np.linspace(s1, s0, 4):
                        t = math.radians(-90 + side * aa)
                        pts.append(((cx + r_in * math.cos(t)) * k, (cy + r_in * math.sin(t)) * k))
                    d.polygon(pts, fill=255)
        segm = _ss_mask(Wd, Hh, ring)

        def tick(d, k):                               # centre mark = straight ahead
            d.rounded_rectangle([(cx - 2) * k, (cy - r_out - 7) * k, (cx + 2) * k, (cy - r_in + 2) * k], radius=2 * k, fill=255)
        tk = _ss_mask(Wd, Hh, tick)
        yy, xx = np.mgrid[0:Hh, 0:Wd].astype(np.float32)
        ang = np.degrees(np.arctan2(xx - cx + 0.5, -(yy - cy + 0.5)))   # 0 = up, + = right
        off = _sprite_from_layers(Wd, Hh, [(segm, 0, 0, WHITE, 0.16 * 255), (tk, 0, 0, WHITE, 0.9 * 255)])
        on = _sprite_from_layers(Wd, Hh, [(segm, 0, 0, WHITE, 255), (tk, 0, 0, WHITE, 0.9 * 255)])
        g = dict(off=off, on=on, ang=ang[..., None], seg=seg, N=N, cx=cx, cy=cy)
        self.static[key] = g
        return g

    @staticmethod
    def _mix(off: Sprite, on: Sprite, sel):
        return Sprite(np.where(sel, on.pm, off.pm), ia=np.where(sel, on.ia, off.ia))

    # ------------------------------------------------------------------ road: the path it wants
    def road(self, dst, st):
        chain = st.get("chain_cm") or []
        tgt = st.get("target_cm")
        if not chain and tgt is None:
            return
        cam = dict(f=270.0, cx=320.0, horizon=195.0, height_cm=3.1, w=640)
        cam.update(st.get("cam") or {})
        k = W / float(cam["w"])

        def px(P):
            P = np.asarray(P, np.float32).reshape(-1, 2)
            x = np.maximum(P[:, 0], 1e-3)
            u = cam["cx"] - P[:, 1] * cam["f"] / x
            v = cam["horizon"] + cam["height_cm"] * cam["f"] / x
            return np.stack([u * k, v * k], 1)

        pts = [tuple(p) for p in chain]
        if tgt is not None:
            pts = [p for p in pts if p[0] < tgt[0]] + [tuple(tgt)]
        if pts:
            P = np.array([(4.5, 0.0)] + pts, np.float32)           # from the car's nose (nearest visible ground)
            # smooth: Catmull-Rom-ish resample
            if len(P) >= 3:
                t = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
                tt = np.linspace(0, t[-1], 40)
                P = np.stack([np.interp(tt, t, P[:, 0]), np.interp(tt, t, P[:, 1])], 1)
                P[:, 1] = np.convolve(np.pad(P[:, 1], 3, mode="edge"), np.ones(7) / 7, "valid")
            Q = px(P)
            Q = Q[(Q[:, 1] < H + 40) & (Q[:, 1] > 0)]
            if len(Q) >= 2:
                n = len(Q)
                Qi = (Q * 4).astype(np.int32)                        # 2 bits of sub-pixel precision
                parts = [(Qi[i0:min(i0 + n // 4 + 2, n)], 11 - 2 * j) for j, i0 in enumerate(range(0, n, max(n // 4, 1)))]
                for seg, wdt in parts:                               # tapered: wide near, thin far
                    if len(seg) >= 2:
                        cv2.polylines(dst, [seg], False, (20, 22, 18), max(wdt, 3) + 4, cv2.LINE_AA, 2)
                for seg, wdt in parts:
                    if len(seg) >= 2:
                        cv2.polylines(dst, [seg], False, ACCENT, max(wdt, 3), cv2.LINE_AA, 2)
        for p in chain:                                              # the dashes it follows: small white rings
            q = px([p])[0].astype(int)
            if 0 <= q[0] < W and 0 <= q[1] < H:
                cv2.circle(dst, tuple(q), 8, (20, 22, 18), 4, cv2.LINE_AA)
                cv2.circle(dst, tuple(q), 8, WHITE, 2, cv2.LINE_AA)
        if tgt is not None:                                          # the point it aims at
            q = px([tgt])[0].astype(int)
            if 0 <= q[0] < W and 0 <= q[1] < H:
                cv2.circle(dst, tuple(q), 17, (20, 22, 18), 7, cv2.LINE_AA)
                cv2.circle(dst, tuple(q), 17, ACCENT, 4, cv2.LINE_AA)
                cv2.circle(dst, tuple(q), 5, ACCENT, -1, cv2.LINE_AA)

    # ------------------------------------------------------------------ main entry
    def draw(self, frame, st=None):
        t0 = time.perf_counter()
        try:
            if frame is None or frame.ndim != 3:
                frame = np.zeros((H, W, 3), np.uint8)
            if frame.shape[0] != H or frame.shape[1] != W:
                frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
            st = dict(st or {})
            if not self.F.ok:
                return self._basic(frame, st)
            self._draw(frame, st)
        except Exception as e:                                   # never throw into the car loop
            try:
                cv2.putText(frame, ("hud error: %r" % (e,))[:110], (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (255, 255, 255), 1, cv2.LINE_AA)
            except Exception:
                pass
        self.last_ms = (time.perf_counter() - t0) * 1000
        return frame

    def _draw(self, D, st):
        mode = st.get("mode", "READY")
        if mode not in MODES:
            mode = "READY"
        alarm = mode == "NO_VIDEO"
        if alarm:                                                # frozen picture: dim and grey it, so nobody
            g = cv2.cvtColor(D, cv2.COLOR_BGR2GRAY)              # mistakes it for live video
            D[:] = cv2.cvtColor(cv2.convertScaleAbs(g, alpha=0.45), cv2.COLOR_GRAY2BGR)
        else:
            self.road(D, st)

        self._state_card(D, st, mode)
        self._clock(D, st, mode)
        self._health(D, st, mode)
        self._steer(D, st, mode)
        self._speedo(D, st, mode)
        self._pill(D, st, mode)

    # ------------------------------------------------------------------ elements
    def _state_card(self, D, st, mode):
        x, y, w = M, M, 446
        alarm = mode == "NO_VIDEO"
        msg = st.get("message") or MSG[mode]
        if mode == "READY" and not st.get("line_seen", True) and not st.get("message"):
            msg = "It sees no dashed line under the car"
        keys = KEYS[mode]
        ks = self.keys_sprite(keys, w - 44, INK if alarm else WHITE)
        h = 20 + 56 + 14 + 26 + 16 + ks.h + 20
        if alarm:
            self.glass(D, x, y, w, h, 24, solid=WHITE)
        else:
            self.glass(D, x, y, w, h, 24)
        fg = INK if alarm else ACCENT
        word = WORD[mode]
        size = 56
        while size > 36 and self.tw(word, "hero", size) > w - 44 - 64:
            size -= 2
        gl = self.glyph(mode, 44, fg, turn_left=(st.get("steer_deg", 0) or 0) > 0)
        _put(D, x + 22, y + 26, gl)
        self.put_text(D, word, x + 22 + 44 + 16, y + 20 + 47, "hero", size, fg)
        # one-line message (shrinks before it would clip)
        fs = 19
        while fs > 14 and self.tw(msg, "ui", fs) > w - 44:
            fs -= 1
        self.put_text(D, msg, x + 22, y + 20 + 56 + 14 + 20, "ui", fs, INK if alarm else WHITE, 0.9)
        _put(D, x + 22, y + h - 20 - ks.h, ks)

    def _clock(self, D, st, mode):
        w, h = 296, 104
        x, y = (W - w) // 2, M
        self.glass(D, x, y, w, h, 24)
        left = st.get("clock_s")
        racing = left is not None
        if racing:
            left = max(0.0, float(left))
            s = "%d:%04.1f" % (int(left // 60), left % 60)
            col = ACCENT if left <= 10.0 else WHITE
            self.put_text(D, s, x + w / 2, y + 66, "hero", 64, col, 1.0, "c", tab=True)
            laps = int(st.get("laps", 0) or 0)
            best = st.get("best_lap_s")
            sub = "LAP %d" % laps + ("   BEST %.1f s" % best if best else "")
            pb = int(st.get("putbacks", 0) or 0)
            if pb:
                sub += "   PUT-BACKS %d" % pb
            self.put_text(D, sub, x + w / 2, y + 92, "uib", 15, WHITE, 0.75, "c")
        else:
            self.put_text(D, "1:00.0", x + w / 2, y + 66, "hero", 64, WHITE, 0.32, "c", tab=True)
            self.put_text(D, "1-MINUTE RACE", x + w / 2, y + 92, "uib", 15, WHITE, 0.5, "c")

    def _health(self, D, st, mode):
        w, h = 300, 104
        x, y = W - M - w, M
        self.glass(D, x, y, w, h, 24, strength=0.9)
        fps = st.get("fps")
        age = st.get("age_ms")
        bad = (fps is not None and fps < 12) or (age is not None and age > 300) or mode == "NO_VIDEO"
        col_op = 1.0 if bad else 0.72
        kind = "uib" if bad else "ui"
        if age is None:
            ages = "-"
        elif age < 1000:
            ages = "%.0f ms" % age
        else:
            ages = "%.1f s" % (age / 1000.0) if age < 60000 else "> 1 min"
        vs = "VIDEO  %s pictures/s" % ("-" if fps is None else "%.0f" % fps)
        if age is not None:
            vs += "   last one %s ago" % ages
        x0 = x + 20
        if bad:
            _put(D, x0, y + 16, self.glyph("NO_VIDEO", 18, WHITE))
            x0 += 26
        self.put_text(D, vs, x0, y + 31, kind, 15, WHITE, col_op)
        rs = st.get("response_s")
        if rs is not None:
            self.put_text(D, "CAR ANSWERS AFTER  %.2f s" % rs, x + 20, y + 53, "uib" if rs > 0.5 else "ui", 15, WHITE, 1.0 if rs > 0.5 else 0.72)
        if st.get("rec"):
            cv2.circle(D, (x + w - 56, y + h - 19), 5, WHITE, -1, cv2.LINE_AA)
            self.put_text(D, "REC", x + w - 46, y + h - 14, "uib", 13, WHITE, 0.8)
        # battery clock: the car reports no level, so this counts minutes ON since B
        on, full = st.get("on_s"), float(st.get("full_s", 900) or 900)
        by = y + h - 22
        nseg, sw, gap = 15, 11, 3
        if on is None:
            self.put_text(D, "CAR ON  ?   press B after charging", x + 20, by - 10, "ui", 15, WHITE, 0.72)
            frac_left = None
        else:
            on = float(on)
            low = on >= 12 * 60
            s = "CAR ON  %d:%02d  of ~%d:%02d" % (int(on) // 60, int(on) % 60, int(full) // 60, int(full) % 60)
            xx = x + 20
            if low:
                _put(D, xx, by - 25, self.glyph("NO_VIDEO", 18, WHITE)); xx += 26
                s = "CHARGE SOON  %d:%02d ON" % (int(on) // 60, int(on) % 60)
            self.put_text(D, s, xx, by - 10, "uib" if low else "ui", 15, WHITE, 1.0 if low else 0.72)
            frac_left = float(np.clip(1 - on / full, 0, 1))
        bx = x + 20
        for i in range(nseg):                       # one segment = one minute left
            lit = frac_left is not None and i < round(frac_left * nseg)
            x1 = bx + i * (sw + gap)
            ov = D[by:by + 6, x1:x1 + sw].astype(np.float32)
            op = 0.85 if lit else 0.18
            D[by:by + 6, x1:x1 + sw] = (ov * (1 - op) + np.array(WHITE, np.float32) * op).astype(np.uint8)

    def _steer(self, D, st, mode):
        w, h = 292, 172
        x, y = M, H - M - h
        self.glass(D, x, y, w, h, 28)
        mx = float(st.get("max_steer_deg", 19.0) or 19.0)
        deg = float(st.get("steer_deg", 0.0) or 0.0)
        art = self._steer_art(240, 104)
        frac = min(abs(deg) / mx, 1.0)
        n = int(round(frac * art["N"]))
        side = -1 if deg > 0 else 1                      # + deg = LEFT = segments on the left
        cut = n * art["seg"]
        a = art["ang"]
        ck = ("steer_lvl", n * side)
        spr = self.static.get(ck)
        if spr is None:
            sel = (a * side > 0) & (np.abs(a) <= cut + 1e-3) if n > 0 else np.zeros_like(a, bool)
            spr = self._mix(art["off"], art["on"], sel)
            self.static[ck] = spr
        ax, ay = x + (w - 240) // 2, y + 16
        _put(D, ax, ay, spr)
        cx = x + w / 2
        num = "%d°" % int(round(abs(deg)))
        self.put_text(D, num, cx + 8, y + 108, "hero", 58, WHITE, 1.0, "c", tab=True)
        if abs(deg) < 0.5:
            word = "STRAIGHT"
        else:
            word = "LEFT" if deg > 0 else "RIGHT"
        ww = self.put_text(D, word, cx, y + 146, "heromid", 24, WHITE, 0.9, "c")
        if word != "STRAIGHT":                           # a solid arrow on the side it turns to
            ax0 = cx + (ww / 2 + 14) * (1 if deg < 0 else -1)
            yy = y + 137
            d = 1 if deg < 0 else -1
            pts = np.array([[ax0, yy - 9], [ax0 + 12 * d, yy], [ax0, yy + 9]], np.int32)
            cv2.fillPoly(D, [pts], WHITE, cv2.LINE_AA)
        self.put_text(D, "STEER", x + 22, y + h - 16, "uib", 12, WHITE, 0.45)

    def _speedo(self, D, st, mode):
        Dm = 268
        x, y = W - M - Dm, H - M - Dm
        self.glass(D, x, y, Dm, Dm, Dm // 2, shape="circle")
        art = self._speed_art(Dm)
        v = st.get("speed_cm_s")
        thr = float(st.get("throttle_pct", 0.0) or 0.0)
        a = art["ang"]
        n = int(round(min(max(float(v), 0.0) / 80.0, 1.0) * art["N"])) if v is not None else 0
        nt = int(round(min(max(thr, 0.0), 100.0)))
        gk = (n, nt)
        lru = self.static.setdefault("speed_lru", {})
        spr = lru.get(gk)
        if spr is None:                                   # values change slowly: a small cache hits nearly always
            sel = a <= n * art["seg"] - 1e-3 if n > 0 else np.zeros_like(a, bool)
            spr = self._mix(art["off"], art["on_s"], sel)
            tsel = ((a <= art["sweep"] * nt / 100.0) & art["tmask"]) if nt > 0 else np.zeros_like(a, bool)
            spr = self._mix(spr, art["on_t"], tsel)
            if len(lru) > 96:
                lru.pop(next(iter(lru)))
            lru[gk] = spr
        _put(D, x, y, spr)
        cx, cy = x + Dm / 2, y + Dm / 2
        if v is None:
            self.put_text(D, "?", cx, cy + 26, "hero", 80, WHITE, 0.8, "c")
            self.put_text(D, "no dashes in view", cx, cy + 50, "ui", 13, WHITE, 0.55, "c")
        else:
            self.put_text(D, "%d" % int(round(max(float(v), 0.0))), cx, cy + 26, "hero", 84, WHITE, 1.0, "c", tab=True)
            self.put_text(D, "cm/s", cx, cy + 50, "uib", 15, WHITE, 0.6, "c")
        self.put_text(D, "THROTTLE  %d %%" % int(round(thr)), cx, y + Dm - 34, "uib", 14, WHITE, 0.85, "c")

    def _pill(self, D, st, mode):
        title, sub, key, alarm = None, None, None, False
        if st.get("pill_override"):
            title, sub = st["pill_override"]
        elif mode == "READY":
            if st.get("line_seen", True):
                key, title, sub = "G", "START RACE", "it drives only while it sees the dashed line"
            else:
                title, sub = "PUT THE CAR ON THE DASHED LINE", "then press  G  to race"
        elif mode == "STOPPED":
            key, title, sub = "G", "START RACE", st.get("pill_sub") or "or hold  W A S D  to drive by hand"
        elif mode == "NO_LINE":
            title, sub = "PUT THE CAR ON THE DASHED LINE", "it drives again by itself   -   SPACE stops"
        elif mode == "NO_VIDEO":
            alarm = True
            age = st.get("age_ms")
            title = "NO VIDEO FROM THE CAR"
            sub = "reconnecting...   car switched ON?   laptop on the car's WiFi?"
            if age is not None:
                sub = "last picture %.1f s ago   -   " % (float(age) / 1000.0) + "car ON?  laptop on the car's WiFi?"
        if not title:
            return
        fs = 46
        tw = self.tw(title, "hero", fs)
        kw = 0
        if key:
            kw = 64 + 18
        ph = 92
        pw = int(min(1180, tw + kw + 2 * 34))
        px, py = (W - pw) // 2, 232
        col_bg = WHITE if alarm else ACCENT
        col_fg = INK if alarm else ON_ACCENT
        self.glass(D, px, py, pw, ph, ph // 2, solid=col_bg)
        tx = px + 34
        if key:                                            # the key to press, as a dark keycap
            kc = self.static.get(("cap", key))
            if kc is None:
                kc = _sprite_from_layers(64, 64, [(_rrect_mask(64, 64, 14), 0, 0, ON_ACCENT, 255)])
                self.static[("cap", key)] = kc
            _put(D, tx, py + (ph - 64) // 2, kc)
            self.put_text(D, key, tx + 32, py + ph / 2 + 16, "hero", 44, ACCENT, 1.0, "c")
            tx += kw
        elif alarm:
            pass
        self.put_text(D, title, tx, py + ph / 2 + 17, "hero", fs, col_fg)
        if sub:
            sw = self.tw(sub, "uib", 17)
            gw = sw + 40
            gx = (W - gw) // 2
            self.glass(D, gx, py + ph + 12, gw, 38, 19)
            self.put_text(D, sub, W / 2, py + ph + 12 + 25, "uib", 17, WHITE, 0.92, "c")

    # ------------------------------------------------------------------ no TrueType font at all: OpenCV text
    def _basic(self, D, st):
        mode = st.get("mode", "READY")
        F = cv2.FONT_HERSHEY_DUPLEX
        ov = D.copy()
        cv2.rectangle(ov, (M, M), (M + 430, M + 110), (26, 20, 16), -1)
        cv2.addWeighted(ov, 0.6, D, 0.4, 0, D)
        cv2.putText(D, WORD.get(mode, mode), (M + 16, M + 56), F, 1.6, ACCENT, 2, cv2.LINE_AA)
        cv2.putText(D, (st.get("message") or MSG.get(mode, ""))[:48], (M + 16, M + 92), F, 0.6, WHITE, 1, cv2.LINE_AA)
        v = st.get("speed_cm_s")
        cv2.putText(D, ("?" if v is None else "%d" % v) + " cm/s", (W - 300, H - 60), F, 1.4, WHITE, 2, cv2.LINE_AA)
        cv2.putText(D, "%d deg %s" % (abs(st.get("steer_deg", 0)), "L" if st.get("steer_deg", 0) > 0 else "R"),
                    (M + 10, H - 60), F, 1.2, WHITE, 2, cv2.LINE_AA)
        return D


_DEFAULT = None


def draw(frame_bgr_1280x720, state):
    """Module-level shortcut with one shared HUD."""
    global _DEFAULT
    if _DEFAULT is None:
        try:
            _DEFAULT = HUD()
        except Exception:
            return frame_bgr_1280x720
    return _DEFAULT.draw(frame_bgr_1280x720, state)
