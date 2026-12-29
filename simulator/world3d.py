"""The world of the simulator as the graphics card draws it: a room in the late afternoon, the board on its floor, the yellow car, their light, their shadows and what they mirror.

Scene(board).draw(car, view, trail, plan, start) -> 1280 x 720 picture, the same questions and the same answers as car3d.Scene, which draws it in the simple way.
When the graphics card cannot do it, or anything goes wrong, car3d.Scene goes on with the work: nobody has to see an error because of a pretty picture.

How a picture is made: the car as the sun sees it (its shadow), the room upside down (what the floor mirrors), then everything four times finer than the picture and with real brightness,
then the lens: far things soft, fast things smeared, a little glow, and the curve of film that turns brightness into the colours of a screen.
The light that has bounced around in the room is worked out before (pack_world.py), only the sun, the car and the mirrored things are new in every picture."""
import ctypes
import math
import threading
import time
import weakref
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import car3d
import close3d
import light_programs as LP
from car3d import H, W, number, points, thinned
from car_model3d import Eye
from gl import GL, address
from worlds import WORLDS, place_of, usable

DATA = Path(__file__).resolve().parent / "world.npz"
VERTEX = np.dtype([("pos", "<i2", 4), ("normal", "i1", 4), ("color", "u1", 4), ("stuff", "u1", 4), ("light", "<f2", 4)])      # what the card gets for every corner: 28 bytes
FOCUS, DOWN, BACK, HIGH = 700.0, 0.215, 14.2, 8.3            # the flying camera: focal length (pixels), looks down (rad), behind the middle of the car, above the floor (cm)
NEAR, FAR = 2.0, 4200.0                                        # what is drawn: from so far to so far away (cm)
EXPOSURE, BLOOM, LENS, SHUTTER = 1.55, 0.05, 1.0, 0.45         # how bright; the glow; how soft far things are; so much of the way between two pictures is smeared
BLUE, ORANGE = (0.016, 0.162, 0.552), (0.760, 0.138, 0.0091)   # driven way, planned path (linear light)
MIRROR_CAR, LATE = True, 2                                     # the paper mirrors the car a little; a picture is fetched so many pictures later, so card and processor work at the same time
UNITS = {n: i for i, n in enumerate(("env", "floorLight", "sunPatch", "carShade", "carMap", "carDepth", "ink", "roomMap", "picture", "lines", "below", "img", "glow", "depth", "roomDepth"))}
WORK = 0x84C0 + 15                                             # the texture unit for making things
# numbers of OpenGL
TRI, STRIP, FLOAT, HALF, SHORT, BYTE, UBYTE, UINT = 4, 5, 0x1406, 0x140B, 0x1402, 0x1400, 0x1401, 0x1405
TEX, CUBE, RGBA, RGB, RED, BGR, DEPTH = 0x0DE1, 0x8513, 0x1908, 0x1907, 0x1903, 0x80E0, 0x1902
RGBA16F, RGBA8, R16F, R8, RGB16F, R11, DEPTH24 = 0x881A, 0x8058, 0x822D, 0x8229, 0x881B, 0x8C3A, 0x81A6
FB, FB_READ, FB_DRAW, RB, COLOR0, DEPTH_AT = 0x8D40, 0x8CA8, 0x8CA9, 0x8D41, 0x8CE0, 0x8D00
ARRAY, INDEX, STATIC, STREAM, PACK, READ = 0x8892, 0x8893, 0x88E4, 0x88E0, 0x88EB, 0x88E1
NEAREST, LINEAR, MIPS, CLAMP = 0x2600, 0x2601, 0x2703, 0x812F
SEE_DEPTH, BLEND, CUBE_EDGES, CUT = 0x0B71, 0x0BE2, 0x884F, 0x0C11
LID = 2                                                        # a part of the room that only the sun sees: the ceiling
_state, _lock = {}, threading.Lock()


def matrix(eye, near=NEAR, far=FAR):
    """The camera as a matrix: place in the world -> place in the picture"""
    R = np.eye(4)
    R[:3, :3], R[:3, 3] = eye.turn, -eye.turn @ eye.at
    P = np.array([[2 * eye.f / W, 0, 2 * eye.cx / W - 1, 0], [0, -2 * eye.f / H, 1 - 2 * eye.cy / H, 0], [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, 1, 0]])
    return P @ R


def from_the_sun(sun, middle, half, deep):
    """What the sun sees of a place: straight rays, so wide and so deep (cm to each side)"""
    z = -np.asarray(sun, float)
    x = np.cross(z, (0, 0, 1.0))
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = x / half, np.cross(x, z) / half, z / deep
    M[:3, 3] = -M[:3, :3] @ np.asarray(middle, float)
    return M


def shine(light, x, y, r, color):
    """The pool of light of a lamp on the floor (512 x 512 fields, 1200 cm); only as far as one can see it"""
    a = (np.arange(512) + 0.5) * (1200 / 512) - 600
    i, j = (slice(*np.searchsorted(a, (q - 3.2 * r, q + 3.2 * r))) for q in (y, x))
    light[i, j] += (np.exp(-(a[i] - y) ** 2 / (r * r))[:, None] * np.exp(-(a[j] - x) ** 2 / (r * r)))[..., None].astype(np.float32) * np.asarray(color, np.float32)


def pose(x, y, th, big=1.0, z=0.0, lean=0.0, nose=0.0):
    """Where the car is: its own system -> the room. lean: to its right side, nose: down (rad)"""
    c, s, a, b = math.cos(th), math.sin(th), math.sin(lean), math.sin(nose)
    M = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]]) @ np.array([[1, 0, b, 0], [0, 1, -a, 0], [-b, a, 1, 0], [0, 0, 0, 1.0]])
    M[:3, :3] *= big
    return M


def pack(pos, normal, color, rough=0.5, metal=0.0, coat=0.0, pattern=0, light=1.0, number=0, emit=None, uv=None, unit=None, join=True):
    """Arrays with one row for every corner -> (corners as the card wants them, their order, cm of the largest whole number)"""
    n = len(pos)
    unit = unit or float(np.abs(pos).max()) * 1.001 + 1e-6
    v = np.zeros(n, VERTEX)
    v["pos"][:, :3] = np.round(np.asarray(pos) / unit * 32767)
    v["normal"][:, :3] = np.round(np.clip(normal, -1, 1) * 127)
    v["color"][:, :3] = np.round(255 * np.sqrt(np.clip(color, 0, 1)))
    v["color"][:, 3] = np.round(255 * np.clip(coat, 0, 1))
    v["stuff"][:, 0], v["stuff"][:, 1], v["stuff"][:, 2], v["stuff"][:, 3] = np.round(255 * np.clip(rough, 0.02, 1)), np.round(255 * np.clip(metal, 0, 1)), pattern, number
    v["light"][:, :3] = np.asarray(light, np.float32)
    if emit is not None:
        on = np.asarray(emit).max(1) > 0.02                                                      # it shines by itself: then its own light is all one sees
        v["light"][on, :3], v["stuff"][on, 2] = np.asarray(emit)[on], 255
    if uv is not None:                                                                           # a place in a picture instead of the two spare numbers
        on = (v["stuff"][:, 2] >= 100) & (v["stuff"][:, 2] != 255)
        v["pos"][on, 3], v["stuff"][on, 3] = np.round(np.clip(uv[on, 0], 0, 1) * 32767), np.round(np.clip(uv[on, 1], 0, 1) * 255)
    if not join:
        return v, None, unit
    _, first, back = np.unique(v.view(np.dtype((np.void, VERTEX.itemsize))).ravel(), return_index=True, return_inverse=True)
    order = np.argsort(first)                                                                    # in the order in which they are needed first: the card reads them faster
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    return v[first[order]], place[back.ravel()].astype(np.uint32), unit


class Program:
    """A program on the card; program(name=value, ...) starts it with these values"""

    def __init__(self, gl, vertex, fragment):
        self.gl, self.id, self.at = gl, gl.CreateProgram(), {}
        ok, said = ctypes.c_int(), ctypes.create_string_buffer(4000)
        for kind, text in ((0x8B31, vertex), (0x8B30, fragment)):
            s, raw = gl.CreateShader(kind), ctypes.c_char_p(text.encode())
            gl.ShaderSource(s, 1, ctypes.byref(raw), None)
            gl.CompileShader(s)
            gl.GetShaderiv(s, 0x8B81, ctypes.byref(ok))
            if not ok.value:
                gl.GetShaderInfoLog(s, 4000, None, said)
                raise RuntimeError("a program of the card: " + said.value.decode(errors="replace"))
            gl.AttachShader(self.id, s)
        gl.LinkProgram(self.id)
        gl.GetProgramiv(self.id, 0x8B82, ctypes.byref(ok))
        if not ok.value:
            gl.GetProgramInfoLog(self.id, 4000, None, said)
            raise RuntimeError("linking: " + said.value.decode(errors="replace"))
        gl.UseProgram(self.id)
        for name, unit in UNITS.items():
            k = gl.GetUniformLocation(self.id, name.encode())
            if k >= 0:
                gl.Uniform1i(k, unit)

    def __call__(self, **values):
        self.gl.UseProgram(self.id)
        for name, v in values.items():
            self.set(name, v)
        return self

    def set(self, name, v):
        k = self.at.get(name)
        if k is None:
            k = self.at[name] = self.gl.GetUniformLocation(self.id, name.encode())
        if k < 0:
            return
        if isinstance(v, (bool, int)):
            self.gl.Uniform1i(k, int(v))
        elif np.ndim(v) == 0:
            self.gl.Uniform1f(k, float(v))
        elif np.ndim(v) == 2:
            self.gl.UniformMatrix4fv(k, 1, 1, address(np.ascontiguousarray(v, np.float32)))
        else:
            (self.gl.Uniform2f, self.gl.Uniform3f, self.gl.Uniform4f)[len(v) - 2](k, *(float(q) for q in v))


class Mesh:
    """Corners and their order on the card"""

    def __init__(self, gl, v, order=None, unit=1.0):
        self.gl, self.unit, self.array, self.buffer, self.order = gl, unit, gl.one(gl.GenVertexArrays), gl.one(gl.GenBuffers), None
        gl.BindVertexArray(self.array)
        gl.BindBuffer(ARRAY, self.buffer)
        for i, (name, kind) in enumerate((("pos", SHORT), ("normal", BYTE), ("color", UBYTE), ("stuff", UBYTE), ("light", HALF))):
            gl.EnableVertexAttribArray(i)
            gl.VertexAttribPointer(i, 4, kind, kind != HALF, VERTEX.itemsize, ctypes.c_void_p(VERTEX.fields[name][1]))
        self.fill(v, STATIC)
        if order is not None:
            self.order, self.count = gl.one(gl.GenBuffers), len(order)
            gl.BindBuffer(INDEX, self.order)
            gl.BufferData(INDEX, order.nbytes, address(order), STATIC)
        gl.BindVertexArray(0)

    def forget(self):
        gl = self.gl
        gl.DeleteVertexArrays(1, (ctypes.c_uint * 1)(self.array))
        gl.DeleteBuffers(2, (ctypes.c_uint * 2)(self.buffer, self.order or 0))

    def fill(self, v, how=STREAM):
        self.count = len(v)
        self.gl.BindBuffer(ARRAY, self.buffer)
        self.gl.BufferData(ARRAY, max(v.nbytes, 1), address(v), how)

    def draw(self, first=0, count=None):
        self.gl.BindVertexArray(self.array)
        count = self.count if count is None else count
        if self.order is not None:
            self.gl.DrawElements(TRI, int(count), UINT, ctypes.c_void_p(4 * int(first)))
        else:
            self.gl.DrawArrays(TRI, int(first), int(count))


class Flat:
    """Corners of flat things, new in every picture: a place (4 numbers) and a few more"""

    def __init__(self, gl, sizes=(4, 4)):
        self.gl, self.array, self.buffer, self.wide, at = gl, gl.one(gl.GenVertexArrays), gl.one(gl.GenBuffers), sum(sizes), 0
        gl.BindVertexArray(self.array)
        gl.BindBuffer(ARRAY, self.buffer)
        for i, n in enumerate(sizes):
            gl.EnableVertexAttribArray(i)
            gl.VertexAttribPointer(i, n, FLOAT, 0, 4 * self.wide, ctypes.c_void_p(4 * at))
            at += n

    def draw(self, a):
        a = np.ascontiguousarray(a, np.float32)
        self.gl.BindVertexArray(self.array)
        self.gl.BindBuffer(ARRAY, self.buffer)
        self.gl.BufferData(ARRAY, max(a.nbytes, 1), address(a), STREAM)
        self.gl.DrawArrays(TRI, 0, len(a))


def rectangle(lo, hi, z):
    """Two triangles on the ground, for Flat"""
    q = np.zeros((6, 8), np.float32)
    q[:, :2], q[:, 2] = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], z
    return q


def load():
    """Room and car from the disk (this may happen in a second thread, nothing of it needs the card)"""
    with _lock:
        if "data" not in _state:
            with np.load(DATA, allow_pickle=False) as d:
                _state["data"] = {k: d[k] for k in d.files}
    return _state["data"]


class Card:
    """Everything that stays on the card for all boards: programs, room, things, car, and the places where pictures are made"""

    def __init__(self):
        self.gl, self.thread, self.ready, self.world, self.cubes = GL(), threading.get_ident(), False, WORLDS[0], None
        self.work = self.make()

    def make(self):
        """The making of it in small steps (every yield is a place to stop for a moment)"""
        gl, self.d = self.gl, load()
        yield
        solid, ground, screen = LP.COMMON + LP.SOLID, LP.COMMON + LP.GROUND, LP.SCREEN_VERTEX
        self.p = {}
        for name, two in dict(solid=(LP.SOLID_VERTEX, solid), ground=(LP.GROUND_VERTEX, ground), puff=(LP.PUFF_VERTEX, LP.PUFF), shadow=(LP.SHADOW_VERTEX, LP.SHADOW), fall=(LP.FALL_VERTEX, LP.FALL), patch=(screen, LP.PATCH), line=(LP.LINE_VERTEX, LP.LINE), ink=(screen, LP.COPY_INK),
                  env=(screen, LP.BLUR_ENV), open=(screen, LP.UNSQUEEZE), smaller=(screen, LP.SMALLER), larger=(screen, LP.LARGER), far=(screen, LP.BLUR_FAR), finish=(screen, LP.FINISH)).items():
            self.p[name] = Program(gl, *two)
            yield
        gl.PixelStorei(0x0CF5, 1)
        gl.PixelStorei(0x0D05, 1)
        self.empty, self.flat, self.pieces, self.flag = gl.one(gl.GenVertexArrays), Flat(gl), Flat(gl, (4, 4, 1)), Mesh(gl, np.zeros(3, VERTEX), None, 40.0)
        mesh = lambda name: Mesh(gl, self.d[name + "_v"].view(VERTEX).reshape(-1), self.d[name + "_i"], float(self.d[name + "_unit"])) if name + "_v" in self.d else None
        self.room, self.outside, self.things, self.car = mesh("room"), mesh("outside"), mesh("things"), mesh("car")
        yield
        self.sun, self.sun_light, self.low, self.high = (np.asarray(self.d[k], float) for k in ("sun", "sun_light", "room_low", "room_high"))
        light = self.d["floor_light"]
        c = light.shape[0] // 2
        self.mean = light[c - 60:c + 60, c - 60:c + 60].astype(float).mean((0, 1))
        self.floor_light, self.car_shade = self.texture(TEX, RGB16F, light), self.texture(TEX, R8, self.d["car_shade"])
        self.pictures = {int(k.split("_")[1]): self.texture(TEX, RGBA8, self.d[k], MIPS) for k in self.d if k.startswith("picture_")}
        self.blank = self.texture(TEX, RGBA8, np.zeros((2, 2, 4), np.uint8))
        self.place, self.parts, self.base, self.wide, self.outdoor, self.patch = None, self.d["room_parts"].tolist(), light, 1200.0, 0.0, None      # what stands around: the room, or a place outside
        self.indoors = dict(room=self.room, outside=self.outside, parts=self.parts, sun=self.sun, sun_light=self.sun_light, low=self.low, high=self.high, mean=self.mean, base=light, wide=1200.0, outdoor=0.0, patch=None)
        self.made = {}
        self.paints = {None: self.car}
        self.car_at, self.car_big, self.car_sun = (1e4, 1e4, 1.0, 0.0), 1.0, np.eye(4)
        self.board, self.paper = (9e3, 9e3, 9e3 + 1, 9e3 + 1), (0.8, 0.8, 0.8)
        self.crowd, self.crowds = None, {}                                                         # what stands around the board outside, as one mesh; the last ones that were on the card
        self.built = {}                                                                          # solid things that stand there (Scene.stands): id of the shape -> (the shape, its Mesh)
        self.lies, self.things_sun, self.laid = [], None, []                                     # what lies around the board that is on the card now; laid = (scene, its textures, its places to draw) of the last boards
        self.samplers()
        self.places()
        yield
        yield from self.rooms_shadow()
        self.indoors["patch"] = self.patch
        yield from self.surroundings()
        gl.check("while the world was made")
        self.ready = True

    # ---- small helpers
    def texture(self, kind, form, a=None, how=LINEAR, size=None):
        gl = self.gl
        t = gl.one(gl.GenTextures)
        gl.ActiveTexture(WORK)
        gl.BindTexture(kind, t)
        if a is not None:
            a = np.ascontiguousarray(a)
            h, w = a.shape[:2]
            what = {np.dtype(np.uint8): UBYTE, np.dtype(np.float16): HALF, np.dtype(np.float32): FLOAT}[a.dtype]
            gl.TexImage2D(kind, 0, form, w, h, 0, {1: RED, 3: RGB, 4: RGBA}[1 if a.ndim == 2 else a.shape[2]], what, address(a))
        else:
            gl.TexImage2D(kind, 0, form, size[0], size[1], 0, DEPTH if form == DEPTH24 else RGBA, FLOAT, None)
        if how == MIPS:
            gl.GenerateMipmap(kind)
            gl.TexParameterf(kind, 0x84FE, 8.0)                                                  # sharp also when one looks along it
        for what, v in ((0x2801, how), (0x2800, NEAREST if how == NEAREST else LINEAR), (0x2802, CLAMP), (0x2803, CLAMP)):
            gl.TexParameteri(kind, what, v)
        return t

    def samplers(self):
        """The shadow maps are read in two ways: compared with a depth, or as they are"""
        gl, out = self.gl, []
        for compare in (1, 0):
            s = gl.one(gl.GenSamplers)
            for what, v in ((0x2801, LINEAR if compare else NEAREST), (0x2800, LINEAR if compare else NEAREST), (0x2802, CLAMP), (0x2803, CLAMP)):
                gl.SamplerParameteri(s, what, v)
            if compare:
                gl.SamplerParameteri(s, 0x884C, 0x884E)
                gl.SamplerParameteri(s, 0x884D, 0x0203)
            out.append(s)
        for name, s in (("carMap", out[0]), ("roomMap", out[0]), ("carDepth", out[1]), ("roomDepth", out[1])):
            gl.BindSampler(UNITS[name], s)

    def show(self, name, t, kind=TEX):
        self.gl.ActiveTexture(0x84C0 + UNITS[name])
        self.gl.BindTexture(kind, t)

    def store(self, form, w, h, fine=0):
        """A place for a picture that nobody reads as a texture"""
        gl = self.gl
        r = gl.one(gl.GenRenderbuffers)
        gl.BindRenderbuffer(RB, r)
        if fine:
            gl.RenderbufferStorageMultisample(RB, fine, form, w, h)
        else:
            gl.RenderbufferStorage(RB, form, w, h)
        return r

    def target(self, color=None, depth=None, color_store=None, depth_store=None):
        gl = self.gl
        f = gl.one(gl.GenFramebuffers)
        gl.BindFramebuffer(FB, f)
        if color:
            gl.FramebufferTexture2D(FB, COLOR0, TEX, color, 0)
        if depth:
            gl.FramebufferTexture2D(FB, DEPTH_AT, TEX, depth, 0)
        if color_store:
            gl.FramebufferRenderbuffer(FB, COLOR0, RB, color_store)
        if depth_store:
            gl.FramebufferRenderbuffer(FB, DEPTH_AT, RB, depth_store)
        if not color and not color_store:
            gl.DrawBuffer(0)
            gl.ReadBuffer(0)
        self.whole()
        return f

    def whole(self):
        n = self.gl.CheckFramebufferStatus(FB)
        if n != 0x8CD5:
            raise RuntimeError("this card cannot draw there: %x" % n)

    def screen(self, f, w, h):
        """One triangle over the whole of the picture f, with the program that was started last"""
        gl = self.gl
        gl.BindFramebuffer(FB, f)
        gl.Viewport(0, 0, w, h)
        gl.BindVertexArray(self.empty)
        gl.DrawArrays(TRI, 0, 3)

    def forget(self, most):
        """The pictures of older boards leave the card (each needs about 35 MB). When such a board is shown again, they are made again"""
        gl = self.gl
        while len(self.laid) > most:
            scene, textures, frames = self.laid.pop(0)
            scene = scene()
            if scene is not None:
                scene.on_card = None
            gl.DeleteFramebuffers(len(frames), (ctypes.c_uint * len(frames))(*frames))
            gl.DeleteTextures(len(textures), (ctypes.c_uint * len(textures))(*textures))

    # ---- made once
    def places(self):
        """Where pictures are made"""
        gl, plain = self.gl, lambda form, w=W, h=H, how=LINEAR: self.texture(TEX, form, None, how, (w, h))
        self.thing_map = plain(DEPTH24, 2048, 2048, NEAREST)
        self.f_thing = self.target(None, self.thing_map)
        self.car_map = plain(DEPTH24, 1024, 1024, NEAREST)
        self.f_car = self.target(None, self.car_map)
        self.below = plain(RGBA16F, W // 2, H // 2, MIPS)
        self.f_below = self.target(self.below, None, None, self.store(DEPTH24, W // 2, H // 2))
        self.f_fine = self.target(None, None, self.store(RGBA16F, W, H, 4), self.store(DEPTH24, W, H, 4))
        self.t_plain, self.t_depth, self.t_light, self.t_lens = plain(RGBA16F), plain(DEPTH24, W, H, NEAREST), plain(RGBA16F), plain(RGBA16F)
        self.f_plain, self.f_light, self.f_lens = self.target(self.t_plain, self.t_depth), self.target(self.t_light), self.target(self.t_lens)
        self.glow = [((W >> k, H >> k), t, self.target(t)) for k in range(1, 7) for t in [plain(R11, W >> k, H >> k)]]
        self.t_end = plain(RGBA8)
        self.f_end = self.target(self.t_end)
        self.fetch = [gl.one(gl.GenBuffers) for _ in range(LATE + 1)]
        for b in self.fetch:
            gl.BindBuffer(PACK, b)
            gl.BufferData(PACK, W * H * 3, None, READ)
        gl.BindBuffer(PACK, 0)
        self.waiting = []                                                                         # (whose, when, buffer) of the pictures that are on their way, the oldest first

    def rooms_shadow(self):
        """The room as the sun sees it, and from that: where the sun comes through the windows onto the floor"""
        gl, n = self.gl, 4096
        if getattr(self, "room_depth", None) is None:
            self.room_depth = self.texture(TEX, DEPTH24, None, NEAREST, (n, n))
            self.f_room = self.target(None, self.room_depth)
        f = self.f_room
        self.room_sun = from_the_sun(self.sun, (0, 0, 60), 830, 1100) if not self.outdoor else from_the_sun(self.sun, (0, 0, 60), 1250, 2000)
        gl.BindFramebuffer(FB, f)
        gl.Viewport(0, 0, n, n)
        gl.Enable(SEE_DEPTH)
        gl.DepthMask(1)
        gl.Clear(0x100)
        self.p["shadow"](view=self.room_sun, model=np.eye(4), unit=self.room.unit)
        for _, a, n_, _ in self.parts:
            self.room.draw(a, n_)
        if self.crowd is not None:
            self.p["shadow"].set("unit", self.crowd.unit)
            self.crowd.draw()
        gl.Disable(SEE_DEPTH)
        if self.patch is not None:                                                               # this place was here before
            return
        m = 1024 if not self.outdoor else 2048
        self.patch = self.texture(TEX, R8, None, LINEAR, (m, m))
        t = self.target(self.patch)
        self.show("roomDepth", self.room_depth)
        self.p["patch"](roomSun=self.room_sun, deep=0.0085, patchWide=self.wide)
        gl.Enable(CUT)
        for i in range(8):                                                                       # in strips: a long piece of work would stop the whole screen
            gl.Scissor(0, i * m // 8, m, m // 8)
            self.screen(t, m, m)
            gl.Finish()
            gl.Disable(CUT)
            yield
            self.show("roomDepth", self.room_depth)
            self.p["patch"](roomSun=self.room_sun, deep=0.0085, patchWide=self.wide)
            gl.Enable(CUT)
        gl.Disable(CUT)

    def cube(self, n, levels):
        gl = self.gl
        t = gl.one(gl.GenTextures)
        gl.ActiveTexture(WORK)
        gl.BindTexture(CUBE, t)
        for level in range(levels):
            for side in range(6):
                gl.TexImage2D(0x8515 + side, level, RGBA16F, max(n >> level, 1), max(n >> level, 1), 0, RGBA, FLOAT, None)
        for what, v in ((0x2801, MIPS), (0x2800, LINEAR), (0x2802, CLAMP), (0x2803, CLAMP), (0x8072, CLAMP), (0x813D, levels - 1)):
            gl.TexParameteri(CUBE, what, v)
        return t

    def light(self, p, eye):
        """What all programs with light need to know"""
        w = self.world
        for name, v in (("air", w["air"]), ("floorA", w["a"]), ("floorB", w["b"]), ("floorKind", w["floor"]), ("wallPaint", w["wall"]), ("wallHow", float(w["how"])), ("wallBand", w["band"]), ("wallLine", w["line"]), ("glowTint", (1, 1, 1)), ("bakedMean", self.indoors["mean"]), ("now", time.perf_counter() % 1000), ("outdoor", self.outdoor), ("patchWide", self.wide),
                        ("haze", w.get("haze", 0.0)), ("clouds", w.get("clouds", 0.0)), ("stars", w.get("stars", 0.0)), ("litShare", w.get("lit", 0.0)), ("beam", w.get("beam", 0.0)), ("wet", w.get("wet", 0.0)), ("skyUp", w.get("up", (0, 0, 0))), ("skyLow", w.get("low", (0, 0, 0))),
                        ("eye", eye), ("sun", self.sun), ("sunLight", self.sun_light * w["sun"]), ("envLevels", 7.0), ("roomLow", self.low), ("roomHigh", self.high), ("roomMean", self.mean), ("carAt", self.car_at), ("carBig", self.car_big), ("carSun", self.car_sun),
                        ("board", self.board), ("paper", self.paper), ("roomSun", self.room_sun)):
            p.set(name, v)

    def bind(self, ink=None, lines=None):
        """All pictures that the programs with light read"""
        for name, t in (("floorLight", self.floor_light), ("sunPatch", self.patch), ("carShade", self.car_shade), ("carMap", self.car_map), ("carDepth", self.car_map), ("roomMap", self.room_depth), ("ink", ink or self.blank), ("lines", lines or self.blank),
                        ("below", self.below), ("picture", self.blank)):
            self.show(name, t)
        self.show("env", self.env, CUBE)

    def surroundings(self):
        """The room photographed to all six sides from the middle, and blurred more and more: what smooth and rough things mirror"""
        gl = self.gl
        if self.cubes is None:
            self.cubes = self.cube(256, 9), self.cube(128, 7), self.store(DEPTH24, 256, 256), gl.one(gl.GenFramebuffers)
        raw, self.env, deep, f = self.cubes
        gl.BindFramebuffer(FB, self.f_car)
        gl.DepthMask(1)
        gl.Clear(0x100)
        self.bind()
        self.show("below", self.blank)
        at = np.array([0, 0, 40.0])
        P = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, (FAR + 1) / (FAR - 1), -2 * FAR / (FAR - 1)], [0, 0, 1, 0.0]])
        for side, (ahead, down) in enumerate((((1, 0, 0), (0, -1, 0)), ((-1, 0, 0), (0, -1, 0)), ((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, -1)), ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, -1, 0)))):
            ahead, up = np.array(ahead, float), np.array(down, float)                            # rows of such a picture run along "down", columns to the right of someone who looks at it from inside
            R = np.eye(4)
            R[0, :3], R[1, :3], R[2, :3] = np.cross(up, ahead) * (1 if side < 6 else 1), up, ahead
            R[0, :3] = np.cross(ahead, up) if np.allclose(np.cross(ahead, up), self.right_of(side)) else np.cross(up, ahead)
            R[:3, 3] = -R[:3, :3] @ at
            gl.BindFramebuffer(FB, f)
            gl.FramebufferTexture2D(FB, COLOR0, 0x8515 + side, raw, 0)
            gl.FramebufferRenderbuffer(FB, DEPTH_AT, RB, deep)
            self.whole()
            gl.Viewport(0, 0, 256, 256)
            gl.Enable(SEE_DEPTH)
            gl.ClearColor(*(float(q) / (1 + max(self.mean)) for q in self.mean * self.world["air"] * 0.7), 1.0)
            gl.Clear(0x4100)
            self.draw_room(P @ R, at, mirrors=0.0)
            self.draw_floor(P @ R, at, 0.0, 2.0 / 256, (256, 256))
            gl.Disable(SEE_DEPTH)
            gl.Finish()
            yield
            self.bind()
            self.show("below", self.blank)
        self.show("env", raw, CUBE)                                                              # the pictures are squeezed (see give() in light_programs.py): BLUR_ENV undoes it
        gl.GenerateMipmap(CUBE)
        for level in range(7):
            for side in range(6):
                self.p["env"](side=side, rough=max(level / 6.0, 0.03))
                gl.BindFramebuffer(FB, f)
                gl.FramebufferRenderbuffer(FB, DEPTH_AT, RB, 0)
                gl.FramebufferTexture2D(FB, COLOR0, 0x8515 + side, self.env, level)
                self.screen(f, 128 >> level, 128 >> level)
            gl.Finish()
            yield
            self.show("env", raw, CUBE)
        gl.Enable(CUBE_EDGES)
        self.show("env", self.env, CUBE)

    def enter(self, world):
        """Another world: what smooth things mirror is photographed again"""
        world = usable(world)
        self.world, things = world, self.things_sun
        self.car_at, self.board, self.things_sun, self.crowd = (1e4, 1e4, 1.0, 0.0), (9e3, 9e3, 9e3 + 1, 9e3 + 1), None, None
        self.gl.Disable(BLEND)
        self.go(world)
        for _ in self.surroundings():
            pass
        self.things_sun = things

    def go(self, world):
        """The room, or a place outside with its own houses, sun and sky. True = it is another one than before"""
        key = (world["place"], world.get("night", False)) if world.get("place") else None
        if key == self.place:
            return False
        if key is None:
            q = self.indoors
        elif key in self.made:
            q = self.made[key]
        else:
            p, one = place_of(world), lambda q: Mesh(self.gl, *q)
            base = np.repeat(np.repeat(np.asarray(p["light"], np.float32)[None, None], 512, 0), 512, 1)
            for px, py, r, color in p["pools"]:                                                   # lamps
                shine(base, px, py, r, color)
            s = np.asarray(world["sunAt"], float)
            q = self.made[key] = dict(room=one(p["near"]), outside=one(p["far"]), parts=[[-1, 0, len(p["near"][1]), 0]], sun=s / np.linalg.norm(s), sun_light=np.ones(3), low=np.array([-3700.0, -3700.0, 0]), high=np.array([3700.0, 3700.0, 3700.0]), mean=np.asarray(p["light"], float), base=base, wide=2000.0, outdoor=1.0, patch=None)
        self.place = key
        for k, v in q.items():
            setattr(self, k, v)
        self.show("roomDepth", self.blank)
        for _ in self.rooms_shadow():
            pass
        q["patch"] = self.patch
        return True

    @staticmethod
    def right_of(side):
        """The direction in which the columns of this side of a cube picture run"""
        return np.array(((0, 0, -1), (0, 0, 1), (1, 0, 0), (1, 0, 0), (1, 0, 0), (-1, 0, 0))[side], float)

    # ---- drawing
    def draw_room(self, view, eye, mirrors=1.0, flip=1.0):
        p = self.p["solid"](view=view, model=np.eye(4), unit=self.room.unit, flip=flip, kind=0, mirrors=mirrors, fade=1.0)
        self.light(p, eye)
        if self.crowd is not None:                                                              # it is the nearest: what it hides need not be painted
            p.set("unit", self.crowd.unit)
            self.crowd.draw()
            p.set("unit", self.room.unit)
        for picture, a, n, kind in self.parts:
            if kind == LID:
                continue
            if picture >= 0:
                self.show("picture", self.pictures[picture])
            self.room.draw(a, n)
        p.set("unit", self.outside.unit)
        p.set("glowTint", self.world["out"])
        self.outside.draw()

    def ground(self, view, eye, **values):
        """The program for what lies flat; its shadows are those of the small things"""
        p = self.p["ground"](view=view, **values)
        self.light(p, eye)
        p.set("roomSun", self.things_sun if self.things_sun is not None else np.diag([0, 0, 0, 1.0]) + np.array([[0, 0, 0, 9.0]] * 3 + [[0] * 4]))
        self.show("roomMap", self.thing_map)
        return p

    def draw_floor(self, view, eye, below, per_pixel, screen):
        self.ground(view, eye, kind=0, hasBelow=below, perPixel=per_pixel, screen=screen, folds=0.0)
        self.flat.draw(rectangle(self.low[:2], self.high[:2], 0.0))
        self.show("roomMap", self.room_depth)

    def draw_things(self, p, shadow=False):
        for k, M in self.lies:
            p.set("model", M)
            self.things.draw(self.d["things_first"][k], self.d["things_count"][k])
        if self.crowd is not None and shadow:
            p(model=np.eye(4), unit=self.crowd.unit)
            self.crowd.draw()

    def put_things(self, lies, crowd=None):
        """New things around a new board: their shadow in the sun, and the light of the room that they keep from the floor"""
        gl, self.lies = self.gl, lies if self.things is not None else []
        had, self.crowd = self.crowd is not None, None
        if crowd is not None:
            if id(crowd) not in self.crowds:
                while len(self.crowds) > 15:                                                     # as many as there are worlds stay on the card (about 6 MB each)
                    self.crowds.pop(next(iter(self.crowds)))[1].forget()
                self.crowds[id(crowd)] = crowd, Mesh(gl, crowd["v"], crowd["i"], crowd["unit"]), []
            self.crowd = self.crowds[id(crowd)][1]
        if had or crowd is not None:                                                             # they stand in each other's shadow, too
            for _ in self.rooms_shadow():
                pass
        self.things_sun = from_the_sun(self.sun, (0, 0, 4), 215, 260) if crowd is None else from_the_sun(self.sun, (0, 0, 20), 300, 420)
        gl.BindFramebuffer(FB, self.f_thing)
        gl.Viewport(0, 0, 2048, 2048)
        gl.Enable(SEE_DEPTH)
        gl.DepthMask(1)
        gl.Clear(0x100)
        p = self.p["shadow"](view=self.things_sun, unit=self.things.unit if self.things else 1.0)
        self.draw_things(p, True)
        gl.Disable(SEE_DEPTH)
        light, done = self.base.astype(np.float32), self.crowds[id(crowd)][2] if crowd is not None else []
        y, x = np.mgrid[0:512, 0:512] * (1200 / 512) - 600 + 600 / 512
        for k, M in self.lies:
            r, high = float(self.d["things_size"][k][0]), float(self.d["things_size"][k][1])
            d = np.maximum(np.hypot(x - M[0, 3], y - M[1, 3]) - r, 0)
            light *= (1 - (0.42 if high > 3 else 0.28) * np.exp(-d / (0.35 * high + 0.6)))[..., None]
        for px, py, turn, a, b, high in crowd["lie"] if crowd is not None and not done else ():
            r = int((math.hypot(a, b) + 0.9 * high + 4) / (1200 / 512)) + 1                        # only the piece of the floor near it
            i, j = int((py + 600) / 1200 * 512), int((px + 600) / 1200 * 512)
            f = slice(max(i - r, 0), i + r + 1), slice(max(j - r, 0), j + r + 1)
            c, s, u, v = math.cos(turn), math.sin(turn), x[f] - px, y[f] - py
            d = np.hypot(np.maximum(np.abs(c * u + s * v) - a, 0), np.maximum(np.abs(c * v - s * u) - b, 0))
            light[f] *= (1 - 0.40 * np.exp(-d / (0.16 * high + 0.8)))[..., None]
        for px, py, r, color in crowd["lamps"] if crowd is not None and not done else ():
            shine(light, px, py, r, color)
        if done:                                                                                 # worked out at the first visit
            light = done[0]
        elif crowd is not None:
            done.append(light)
        gl.ActiveTexture(WORK)
        gl.BindTexture(TEX, self.floor_light)
        gl.TexSubImage2D(TEX, 0, 0, 0, 512, 512, RGB, FLOAT, address(np.ascontiguousarray(light)))

    def car_painted(self, color):
        """The car in another paint (red, green, blue, 0-255 as on the screen; None = its own yellow). Every paint is made once"""
        if color not in self.paints:
            v = self.d["car_v"].view(VERTEX).reshape(-1).copy()
            r, g, b = v["color"][:, :3].astype(float).T
            paint = (r > 40) & (g > 0.55 * r) & (g < 0.9 * r) & (b < 0.4 * r)                      # what is yellow on it
            v["color"][paint, :3] = np.clip(np.asarray(color, float) * (r[paint] / 251)[:, None], 0, 255)
            self.paints[color] = Mesh(self.gl, v, self.d["car_i"], float(self.d["car_unit"]))
        return self.paints[color]

    def car_parts(self, body, steer, roll):
        """Every part of the car with its place: the body, then the wheels, which turn"""
        for (first, count), k in zip(self.d["car_parts"].tolist(), range(-1, 4)):
            if k < 0:
                yield body, first, count
                continue
            a = math.radians(26) * -steer if k > 1 else 0.0                                      # the front wheels; steer 1 = to the right
            c, s, u, v = math.cos(a), math.sin(a), math.cos(roll), math.sin(roll)
            M = np.eye(4)
            M[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[u, 0, v], [0, 1, 0], [-v, 0, u]])
            M[:3, 3] = self.d["wheels"][k]
            yield self.ground_pose @ M, first, count

    def draw_car(self, program, body, steer, roll):
        for M, first, count in self.car_parts(body, steer, roll):
            program.set("model", M)
            self.car.draw(first, count)

    # ---- the finished picture
    def finish(self, lens, shutter, back):
        """From the fine picture to the one on the screen"""
        gl = self.gl
        for a, b in ((FB_READ, self.f_fine), (FB_DRAW, self.f_plain)):
            gl.BindFramebuffer(a, b)
        gl.BlitFramebuffer(0, 0, W, H, 0, 0, W, H, 0x4000, NEAREST)
        if lens or shutter:
            gl.BlitFramebuffer(0, 0, W, H, 0, 0, W, H, 0x100, NEAREST)
        self.show("img", self.t_plain)
        self.p["open"]()
        self.screen(self.f_light, W, H)
        now = self.t_light
        if lens or shutter:
            self.show("img", now)
            self.show("depth", self.t_depth)
            self.p["far"](cell=(1 / W, 1 / H), range=(NEAR, FAR), lens=float(lens), shutter=float(shutter), back=back)
            self.screen(self.f_lens, W, H)
            now = self.t_lens
        source, size = now, (W, H)
        for k, ((w, h), t, f) in enumerate(self.glow):
            self.show("img", source)
            self.p["smaller"](cell=(1 / size[0], 1 / size[1]), first=float(k == 0))
            self.screen(f, w, h)
            source, size = t, (w, h)
        gl.Enable(BLEND)
        gl.BlendFunc(1, 1)
        for k in range(len(self.glow) - 2, -1, -1):
            (w, h), t, _ = self.glow[k + 1]
            self.show("img", t)
            self.p["larger"](cell=(1 / w, 1 / h))
            self.screen(self.glow[k][2], *self.glow[k][0])
        gl.Disable(BLEND)
        self.show("img", now)
        self.show("glow", self.glow[0][1])
        self.p["finish"](exposure=EXPOSURE * self.world["bright"], bloom=BLOOM, time=time.perf_counter() % 100, rich=self.world.get("rich", 1.09), hard=self.world.get("hard", 0.0), shadeTint=self.world.get("shade", (-0.006, 0.0, 0.014)), lightTint=self.world.get("light", (0.012, 0.003, -0.012)))
        self.screen(self.f_end, W, H)

    def picture(self, who):
        """The finished picture as an array. While pictures follow each other quickly, this gives the one LATE pictures before: the card can go on working on the newer ones"""
        gl, now = self.gl, time.perf_counter()
        self.waiting = [q for q in self.waiting if q[0] == who and now - q[1] < 0.20]             # of another board or view, or too old: nobody wants them any more
        this = next(b for b in self.fetch if all(b != q[2] for q in self.waiting))
        gl.BindFramebuffer(FB, self.f_end)
        gl.BindBuffer(PACK, this)
        gl.ReadPixels(0, 0, W, H, BGR, UBYTE, None)
        gl.Flush()                                                                               # without this the card only begins when somebody waits for the picture
        self.waiting.append((who, now, this))
        gl.BindBuffer(PACK, self.waiting[0][2])
        at = gl.MapBufferRange(PACK, 0, W * H * 3, 1)
        if not at:
            raise RuntimeError("the picture cannot be read")
        out = np.empty((H, W, 3), np.uint8)
        ctypes.memmove(out.ctypes.data, at, out.nbytes)
        gl.UnmapBuffer(PACK)
        gl.BindBuffer(PACK, 0)
        if len(self.waiting) > LATE:
            self.waiting.pop(0)
        return out


def begin():
    """Reads the world from the disk in the background"""
    threading.Thread(target=quiet, daemon=True).start()


def quiet():
    try:
        load()
    except Exception as e:
        broken(e)


def prepare(most=0.03):
    """Makes the world ready, a small piece with every call, so that a window can go on. True = ready, or it does not work on this computer"""
    t = time.perf_counter()
    try:
        if "broken" not in _state and "card" not in _state:
            if "data" not in _state:
                return False
            _state["card"] = Card()
        while "broken" not in _state and not _state["card"].ready:
            next(_state["card"].work, None)
            if time.perf_counter() - t > most:
                return _state["card"].ready
    except Exception as e:
        broken(e)
    return True


def the_card():
    """The card with the world on it, or None when it cannot be used (then the simple drawing is used)"""
    if "broken" not in _state and not ("card" in _state and _state["card"].ready):
        quiet()
        prepare(1e9)
    card = _state.get("card")
    return card if card is not None and card.thread == threading.get_ident() else None


def broken(e):
    """Something does not work on this computer: from now on the simple drawing is used"""
    _state["broken"] = "%s: %s" % (type(e).__name__, e)
    _state.pop("card", None)


def linear(bgr):
    """A colour of the screen (BGR, 0-255) as light (RGB, 0-1)"""
    c = np.asarray(bgr, float)[::-1] / 255
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


class Scene(car3d.Scene):
    """The same questions and the same answers as car3d.Scene. What belongs to one board goes to the card with its first picture, not before: boards are also made in a second thread"""

    def __init__(self, board):
        super().__init__(board)
        self.world = WORLDS[getattr(board, "world", 0) % len(WORLDS)]                              # which room it is (worlds.py)
        self.cloud, self.owed, self.puff_at, self.dice = np.zeros((0, 9)), 0.0, 0.0, np.random.default_rng(3)      # smoke, dust or snow behind the wheels
        self.paint, self.others, self.big, self.eyes = None, [], 1.0, deque(maxlen=LATE + 1)      # its paint; more cars: (x, y, heading, steer, turn of the wheels, paint, their way or None); the cameras of the last pictures
        self.stands = []                                                                         # solid things that stand on the board or beside it and may change from picture to picture: ((corners, order, unit), x, y, facing)
        self.aside = 0                                                                           # so many pixels further to the right is the car (for a page with something on the left)
        self.around, self.crowds = self.things_around(), {}
        self.middle, self.on_card, self.before, self.lean, self.dip, self.pace, self.seen_at = (self.lo + self.hi) / 2, None, None, 0.0, 0.0, None, 0.0
        try:
            load()
            self.around_in(usable(self.world))                                                 # building it takes a moment: here, not while a picture is waited for
        except Exception as e:
            broken(e)

    def things_around(self):
        """Where small things lie: along the edge of the paper, never on it, high things further away (the camera flies over there). The same board always has the same things"""
        try:
            d = load()
            names, sizes = [str(n) for n in d["things_name"]], d["things_size"]
        except Exception:
            return []
        half = (self.hi - self.lo) / 2
        rng, out, places = np.random.default_rng(int(abs(half.sum() * 100)) % 100000), [], []
        wish = ["cone", "stack of tyres", "marker pen", "cone", "masking tape", "mug", "screwdriver", "remote control", "battery", "cone", "scissors", "charger", "stack of tyres"]
        for name in wish:
            if name not in names:
                continue
            k = names.index(name)
            r, high = float(d["things_radius"][k]), float(sizes[k][1])
            for _ in range(60):
                side, a = rng.integers(4), rng.uniform(-1, 1)
                off = r + (rng.uniform(17, 32) if high > 6.3 else rng.uniform(1.5, 20))
                p = np.array([a * (half[0] + 12), (half[1] + off) * (1 if side == 0 else -1)]) if side < 2 else np.array([(half[0] + off) * (1 if side == 2 else -1), a * (half[1] + 12)])
                if np.hypot(*p) + r < 196 and all(np.hypot(*(p - q)) > r + s + 14 for q, s in places):
                    places.append((p, r))
                    out.append((k, pose(p[0], p[1], rng.uniform(-math.pi, math.pi))))
                    break
        return out

    def around_in(self, world):
        """What lies and stands around the board in this world: the small things of the lab, or the pieces of a place outside"""
        if not world.get("place"):
            return self.around, None
        key = world["place"], world.get("night", False)
        if key not in self.crowds:
            half = (self.hi - self.lo) / 2
            self.crowds[key] = close3d.crowd(half, *key, int(abs(half.sum() * 100)) % 100000)
        return ([], self.crowds[key]) if self.crowds[key] is not None else (self.around, None)

    # ---- the board on the card
    def lay(self, card):
        """The lines of the board as a picture that tells how far the next line is (so they are sharp from near), and a second one with small copies (so they are calm from far)"""
        gl, m = card.gl, self.middle
        lo, hi = self.lo - m, self.hi - m
        fine = min(24.0, 4096 / float((hi - lo).max()))
        w, h = (int(math.ceil(q * fine)) for q in hi - lo)
        ends, half = [], []
        for near, outer in self.lines:                                                            # the solid lines: their middle in pieces
            q = (near + outer) / 2 - m
            ends.append(np.hstack([q[:-1], q[1:]]))
            half.append(np.full(len(q) - 1, 0.17))
        if len(self.dash):                                                                       # the dashes have straight ends: a negative width says so
            q = self.dash - m
            ends.append(np.hstack([(q[:, 0] + q[:, 3]) / 2, (q[:, 1] + q[:, 2]) / 2]))
            half.append(np.full(len(q), -0.26))
        E, half = np.vstack(ends), np.concatenate(half)
        a, b = E[:, :2], E[:, 2:]
        t = b - a
        long = np.hypot(*t.T)[:, None] + 1e-9
        t, reach = t / long, (np.abs(half) + 0.9)[:, None]
        n = np.column_stack([-t[:, 1], t[:, 0]])
        corner = [a - t * reach - n * reach, b + t * reach - n * reach, b + t * reach + n * reach, a - t * reach + n * reach]
        v = np.zeros((len(E), 6, 9), np.float32)
        for i, k in enumerate((0, 1, 2, 0, 2, 3)):
            v[:, i, :2], v[:, i, 4:8], v[:, i, 8] = corner[k], E, half
        card.forget(1)                                                                            # with this one two boards are on the card
        lines, ink = card.texture(TEX, R16F, None, LINEAR, (w, h)), card.texture(TEX, R8, None, MIPS, (w, h))
        to_lines, to_ink = card.target(lines), card.target(ink)
        card.laid.append((weakref.ref(self), (lines, ink), (to_lines, to_ink)))
        gl.BindFramebuffer(FB, to_lines)
        gl.Viewport(0, 0, w, h)
        gl.ClearColor(1.0, 0, 0, 1)
        gl.Clear(0x4000)
        gl.Enable(BLEND)
        gl.BlendEquation(0x8007)                                                                  # the smaller number stays
        card.p["line"](board=(*lo, *hi))
        card.pieces.draw(v.reshape(-1, 9))
        gl.BlendEquation(0x8006)
        gl.Disable(BLEND)
        card.show("lines", lines)
        card.p["ink"](cell=1 / fine)
        card.screen(to_ink, w, h)
        gl.ActiveTexture(WORK)
        gl.BindTexture(TEX, ink)
        gl.GenerateMipmap(TEX)
        card.whose = None
        return dict(card=card, lines=lines, ink=ink, corners=(*lo, *hi), paper=linear(self.color))

    # ---- pictures
    def behind(self, x, y, th, steer, trail, plan):
        card = the_card()
        if card is None:
            return super().behind(x, y, th, steer, trail, plan)
        mx, my = x + 2.2 * math.cos(th) - self.middle[0], y + 2.2 * math.sin(th) - self.middle[1]
        far = (BACK + 2.0 * self.fast) / math.cos(self.turn)                                     # the car stays equally large when the camera turns
        eye = Eye(mx - far * math.cos(self.look), my - far * math.sin(self.look), HIGH - 0.5 * self.fast, self.look + self.turn, DOWN, FOCUS, W / 2 + self.aside)
        try:
            return self.shoot(card, "behind", eye, x, y, th, steer, trail, plan)
        except Exception as e:
            broken(e)
            return super().behind(x, y, th, steer, trail, plan)

    def begin(self, x, y, th):
        """Before the first picture: the car and the finish line are here. draw() does this by itself, but the view of the car's own camera may come first"""
        if self.start is None:
            self.follow(x, y, th, 0.0, False)
            self.start, self.line_at = (x, y, th), self.across(x, y, th)

    def sky(self, x, y, th, rows):
        """What the car's own camera sees of the room: the upper rows of its picture (the board below comes from the simulated camera)"""
        card = the_card()
        if card is None:
            return super().sky(x, y, th, rows)
        self.begin(x, y, th)
        c, s = math.cos(th), math.sin(th)
        try:
            return self.shoot(card, "camera", Eye(x + 3 * c - self.middle[0], y + 3 * s - self.middle[1], 3.4, th, -0.055, 580.0, 644.0, 360.0), x, y, th, 0.0, None, None)[:rows]
        except Exception as e:
            broken(e)
            return super().sky(x, y, th, rows)

    def above(self, x, y, th, steer, trail, plan):
        card = the_card()
        if card is None:
            return super().above(x, y, th, steer, trail, plan)
        o, m = self.over, self.middle
        eye = Eye(o.at[0] - m[0], o.at[1] - m[1], o.at[2], o.yaw, math.radians(66), o.f, o.cx, o.cy)
        try:
            return self.shoot(card, "above", eye, x, y, th, steer, trail, plan)
        except Exception as e:
            broken(e)
            return super().above(x, y, th, steer, trail, plan)

    def body(self, v, th, steer):
        """The body leans to the outside of a bend and dips its nose when it brakes, softly"""
        now = time.perf_counter()
        dt, self.seen_at = min(max(now - self.seen_at, 0.0), 0.1), now
        push = float(np.clip(v * v * steer / 7.0 / 400.0, -1, 1))
        speed = v if self.pace is None else self.pace
        self.pace = speed + (1 - math.exp(-dt / 0.12)) * (v - speed)
        self.lean += (1 - math.exp(-dt / 0.10)) * (-0.030 * push - self.lean)
        self.dip += (1 - math.exp(-dt / 0.10)) * (float(np.clip((self.pace - v) * 0.004, -0.022, 0.03)) - self.dip)
        return self.lean, self.dip

    def shoot(self, card, view, eye, x, y, th, steer, trail, plan):
        """One picture"""
        gl, m, low, own = card.gl, self.middle, view != "above", view == "camera"
        if self.on_card is None or self.on_card["card"] is not card:
            self.on_card = self.lay(card)
        if card.world is not usable(self.world):
            card.enter(self.world)
            card.whose = None
        if card.whose is not self:                                                               # another board or another world was shown before
            card.put_things(*self.around_in(card.world))
            card.whose = self
        b = self.on_card
        big = 1.0
        if not low:
            scale = eye.f / float((np.array([x - m[0], y - m[1], 0]) - eye.at) @ eye.turn[2])
            big = max(44 / 7 / scale, 1.0)
        self.big, card.car = big, card.car_painted(self.paint)
        lean, dip = self.body(self.slow, th, steer) if low else (0.0, 0.0)
        card.ground_pose = pose(x - m[0], y - m[1], th, big)
        body, roll = pose(x - m[0], y - m[1], th, big, 0.0, lean, dip), self.roll
        c = card.ground_pose @ (2.2, 0, 3.2, 1)
        card.car_at, card.car_big, card.board, card.paper = (x - m[0], y - m[1], math.cos(th), math.sin(th)), big, b["corners"], b["paper"]
        card.car_sun = from_the_sun(card.sun, c[:3], 6.4 * big, 30.0 * big)
        M = matrix(eye)
        gl.Disable(BLEND)
        gl.DepthMask(1)
        gl.Enable(SEE_DEPTH)
        # 1: the car as the sun sees it
        gl.BindFramebuffer(FB, card.f_car)
        gl.Viewport(0, 0, 1024, 1024)
        gl.Clear(0x100)
        if own:                                                                                  # the camera sits on the car: nothing of the car is in its picture, not even the shadow
            card.car_at = (1e4, 1e4, 1.0, 0.0)
        else:
            card.draw_car(card.p["shadow"](view=card.car_sun, unit=card.car.unit), body, steer, roll)
        card.bind(b["ink"], b["lines"])
        red, flag = self.red, self.cloth(card, eye)
        # 2: what the floor mirrors: the same world upside down
        if low:
            card.show("below", card.blank)
            gl.BindFramebuffer(FB, card.f_below)
            gl.Viewport(0, 0, W // 2, H // 2)
            gl.ClearColor(0, 0, 0, 1)
            gl.Clear(0x4100)
            under = eye.at * (1, 1, -1)
            card.draw_room(M, under, 0.0, -1.0)
            self.solids(card, M, under, body, steer, roll, red, flag, 0.0, -1.0, MIRROR_CAR and not own)
            gl.ActiveTexture(WORK)
            gl.BindTexture(TEX, card.below)
            gl.GenerateMipmap(TEX)
            card.show("below", card.below)
        # 3: the picture itself, near things first
        gl.BindFramebuffer(FB, card.f_fine)
        gl.Viewport(0, 0, W, H)
        gl.ClearColor(0.3, 0.3, 0.3, 1)
        gl.Clear(0x4100)
        self.solids(card, M, eye.at, body, steer, roll, red, flag, 1.0, 1.0, not own)
        card.ground(M, eye.at, kind=1, hasBelow=float(low), perPixel=1 / eye.f, screen=(W, H), folds=1.0, lineAt=(*(self.line_at[0] - m), math.cos(self.line_at[1]), math.sin(self.line_at[1])), lineWide=(*self.line_at[2], 0, 0))
        card.flat.draw(rectangle(b["corners"][:2], b["corners"][2:], 0.06))
        card.draw_floor(M, eye.at, float(low), 1 / eye.f, (W, H))
        card.draw_room(M, eye.at)
        # 4: the driven way and the planned path, painted on the paper
        gl.Enable(BLEND)
        gl.BlendFuncSeparate(0x0302, 0x0303, 0, 1)
        ours, lies = card.ground_pose, np.linalg.inv(M).T @ (0, 0, 1, -0.08)                     # the plane of the paper in the picture
        lies = -0.5 * lies / lies[2]
        lies = 2 * lies[0] / W, 2 * lies[1] / H, 0.5 + lies[3] - lies[0] - lies[1]
        if flag is not None:                                                                     # its shadow: every place only once, because the first piece there writes how near it is
            card.p["fall"](view=M, paper=lies, model=np.eye(4), unit=card.flag.unit, sun=card.sun, patchWide=card.wide, least=0.0)
            card.flag.draw()
        for ox, oy, turn, wheel, turned, *_ in self.others:
            card.ground_pose = pose(ox - m[0], oy - m[1], turn, big)
            card.draw_car(card.p["fall"](view=M, paper=lies, unit=card.car.unit, sun=card.sun, patchWide=card.wide, least=0.4), card.ground_pose, wheel, turned)
        card.ground_pose = ours
        for shape, at in self.standing(card):
            card.p["fall"](view=M, paper=lies, model=at, unit=shape.unit, sun=card.sun, patchWide=card.wide, least=0.0)
            shape.draw()
        gl.DepthMask(0)
        card.show("roomMap", card.thing_map)
        for way, color, wide, z, dashes in ((trail, self.way_color(self.paint), 0.30, 0.10, False), (plan, ORANGE, 0.26, 0.12, True), *self.others_ways()):
            q = self.strip_of(eye, way, wide, z, dashes) if way is not None else None
            if q is not None and len(q):
                card.p["ground"](kind=2, color=color)
                card.flat.draw(q)
        if view == "behind":
            q = self.puffs(eye, x - m[0], y - m[1], th, steer)
            if len(q):
                w = self.world
                card.p["puff"](view=M, color=np.asarray(w.get("dust", (0.75, 0.75, 0.75))) * (card.mean * w["air"] + 0.5 * card.sun_light * w["sun"]))
                card.flat.draw(q)
        gl.DepthMask(1)
        gl.Disable(BLEND)
        gl.Disable(SEE_DEPTH)
        # 5: the lens
        now, back, shutter = time.perf_counter(), np.eye(4), 0.0
        if low and not own and self.before is not None and now - self.before[1] < 0.15 and np.hypot(*(eye.at - self.before[2])[:2]) < 6:
            back, shutter = self.before[0] @ np.linalg.inv(M), SHUTTER
        self.before = (M, now, eye.at) if low and not own else None
        card.finish((0.35 if own else LENS if low else 0.0) * self.world.get("lens", 1.0), shutter, back)
        out = card.picture((id(self), view))
        if self.eyes and self.eyes[-1][0] != view:
            self.eyes.clear()
        self.eyes.append((view, eye))
        gl.check("in a picture")
        return out

    def solids(self, card, M, eye, body, steer, roll, red, flag, mirrors, flip, with_car):
        """Car, flag and the things that lie around"""
        p = card.p["solid"](view=M, unit=card.car.unit, flip=flip, kind=1, mirrors=mirrors, brakes=float(red), lampsOn=1.0, fade=1.0)
        card.light(p, eye)
        if with_car:
            card.draw_car(p, body, steer, roll)
        ours = card.ground_pose, card.car
        for x, y, th, steer, roll, paint, _ in self.others:
            card.ground_pose, card.car = pose(x - self.middle[0], y - self.middle[1], th, self.big), card.car_painted(paint)
            card.draw_car(p, card.ground_pose, steer, roll)
        card.ground_pose, card.car = ours
        if card.lies:
            p(unit=card.things.unit, kind=2)
            card.draw_things(p)
        for shape, at in self.standing(card):
            p(model=at, unit=shape.unit, kind=2)
            shape.draw()
        if flag is not None:
            card.flag.fill(flag)
            p(model=np.eye(4), unit=card.flag.unit, kind=3)
            card.flag.draw()

    def standing(self, card):
        """Every solid thing that stands there: its shape on the card (made once) and its place"""
        for shape, x, y, th in self.stands:
            if id(shape) not in card.built:
                card.built[id(shape)] = shape, Mesh(card.gl, *shape)
            yield card.built[id(shape)][1], pose(x - self.middle[0], y - self.middle[1], th, self.big)

    # ---- things that are new in every picture
    def way_color(self, paint):
        """The driven way: blue when there is one car, in the paint of its car when there are several"""
        return tuple(linear((paint or (236, 176, 20))[::-1])) if self.others or paint else BLUE

    def others_ways(self):
        """What the other cars leave on the paper: their driven way"""
        for *_, paint, way in self.others:
            if way is not None and len(way) > 1:
                yield way, self.way_color(paint), 0.30, 0.10, False

    def puffs(self, eye, x, y, th, steer):
        """Small clouds behind the back wheels: more of them the faster the car is and the more it steers. They grow, rise a little and fade"""
        now, rng = time.perf_counter(), self.dice
        dt, self.puff_at = min(max(now - self.puff_at, 0.0), 0.05), now
        q = self.cloud
        q[:, 0:3] += q[:, 3:6] * dt
        q[:, 3:6] *= math.exp(-2.5 * dt)
        q[:, 6] += dt
        q = q[q[:, 6] < q[:, 7]]
        much = float(np.clip((abs(self.slow) - 14) / 40, 0, 1)) * (0.25 + 0.75 * min(abs(steer) * 1.6, 1.0)) * self.world.get("dusty", 0.5)
        self.owed = min(self.owed + 75 * much * dt, 6.0)
        n, c, s = int(self.owed), math.cos(th), math.sin(th)
        self.owed -= n
        if n:
            side, back = rng.choice((-1.55, 1.55), n), rng.uniform(-0.8, 0.2, n)
            new = np.zeros((n, 9))
            new[:, 0], new[:, 1], new[:, 2] = x + c * back - s * side, y + s * back + c * side, 0.35
            push = rng.uniform(-0.45, -0.1, n) * self.slow
            new[:, 3], new[:, 4], new[:, 5] = c * push - s * side * rng.uniform(0, 3, n), s * push + c * side * rng.uniform(0, 3, n), rng.uniform(1.5, 5.0, n)
            new[:, 7], new[:, 8] = rng.uniform(0.35, 0.85, n), rng.uniform(0, 50, n)
            q = np.vstack([q, new])[-150:]
        self.cloud = q
        if not len(q):
            return q
        far = (q[:, :3] - eye.at) @ eye.turn[2]
        q = q[np.argsort(-far)]                                                                  # the furthest first
        age = q[:, 6] / q[:, 7]
        size, solid = 0.45 + 2.6 * np.sqrt(age), 0.30 * (1 - age) ** 1.3 * np.clip(q[:, 6] * 25, 0, 1)
        v = np.zeros((len(q), 6, 8), np.float32)
        for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))):
            v[:, i, :3] = q[:, :3] + size[:, None] * (a * eye.turn[0] - b * eye.turn[1])
            v[:, i, 4], v[:, i, 5], v[:, i, 6], v[:, i, 7] = a, b, solid, q[:, 8]
        v[:, :, 2] = np.maximum(v[:, :, 2], 0.13)
        return v.reshape(-1, 8)

    def strip_of(self, eye, way, wide, z, dashes):
        """A way as a band on the paper, never thinner than about a pixel"""
        way, out = way - self.middle, []
        for q, across, far in self.stretches(eye, way):
            half = np.maximum(wide / 2, 0.7 * far / eye.f)
            a, b = q - half[:, None] * across, q + half[:, None] * across
            v = np.zeros((len(q), 2, 8), np.float32)
            v[:, 0, :2], v[:, 1, :2], v[:, :, 2] = a, b, z
            v[:, 0, 4], v[:, 1, 4], v[:, :, 5], v[:, :, 7] = -1, 1, half[:, None], np.clip((far[:, None] - 6) / 4, 0, 1) if eye.at[2] < 20 else 1
            k = np.arange(0, len(q) - 1, 3 if dashes else 1)
            out.append(np.stack([v[k, 0], v[k + 1, 0], v[k + 1, 1], v[k, 0], v[k + 1, 1], v[k, 1]], 1).reshape(-1, 8))
        return np.concatenate(out) if out else None

    def stretches(self, eye, way):
        """The parts of a way that are drawn (points, unit vectors across, how far ahead); from above the whole way"""
        if eye.at[2] < 20:
            return super().stretches(eye, way)
        way = thinned(way[-4000:], 0.8)
        good, parts = np.ones(len(way), bool), []
        good[1:] &= np.hypot(*np.diff(way, axis=0).T) < 6
        far = eye.see(way)[1]
        for i, j in car3d.pieces(good):
            if j - i > 1:
                q = way[i:j]
                t = np.concatenate([q[1:2] - q[:1], q[2:] - q[:-2], q[-1:] - q[-2:-1]])
                parts.append((q, np.column_stack([-t[:, 1], t[:, 0]]) / (np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9), far[i:j]))
        return parts

    def cloth(self, card, eye):
        """A chequered flag on a thin pole beside the start line; it waves away from the road"""
        c, a, wide, k = self.line_at
        n = np.array([-math.sin(a), math.cos(a)])
        foot = c + n * k * (wide[0 if k > 0 else 1] + 1.5) - self.middle
        far = float((np.array([*foot, 0]) - eye.at) @ eye.turn[2])
        if far < 4:
            return None
        big = float(np.clip(far / 60, 1.0, 1.8)) if eye.at[2] < 20 else 36 / 6.6 / (eye.f / far)
        t = 5.0 * time.perf_counter()
        along = np.array([math.cos(a), math.sin(a)]) * 0.35 + n * k * 0.94
        i, j = np.meshgrid(np.arange(19), np.arange(9), indexing="ij")                           # 6 x 4 squares, each of 3 x 2 pieces
        u, w = i / 18 * 3.3, j / 8 * 2.1
        wave = np.sin(2.3 * u - t) * 0.16 * (u / 1.2).clip(0, 1) + np.sin(3.7 * u + 1.9 * w - 1.6 * t) * 0.05 * (u / 2).clip(0, 1)
        side = np.array([-along[1], along[0]])
        P = np.empty((19, 9, 3))
        P[..., :2] = u[..., None] * along + wave[..., None] * side
        P[..., 2] = 6.45 - w - 0.10 * (u / 3.3) ** 2 + 0.05 * np.sin(1.7 * u - t)
        N = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
        N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
        a0, b0 = np.meshgrid(np.arange(18), np.arange(8), indexing="ij")
        a0, b0 = a0.ravel(), b0.ravel()
        q = [(a0, b0), (a0 + 1, b0), (a0 + 1, b0 + 1), (a0, b0), (a0 + 1, b0 + 1), (a0, b0 + 1)]
        pos, nor = (np.stack([A[p] for p in q], 1).reshape(-1, 3) for A in (P, N))
        white = np.repeat((a0 // 3 + b0 // 2) % 2 == 0, 6)
        col = np.where(white[:, None], 0.80, 0.022) * np.ones(3)
        ring = np.linspace(0, 2 * math.pi, 13)
        e = np.column_stack([np.cos(ring), np.sin(ring), np.zeros(13)])
        for r0, r1, z0, z1, color in ((0.075, 0.06, 0.1, 6.62, 0.55), (0.62, 0.55, 0.0, 0.16, 0.05), (0.55, 0.05, 0.16, 0.24, 0.05), (0.13, 0.13, 6.56, 6.72, 0.5), (0.13, 0.0, 6.72, 6.78, 0.5)):      # pole, foot, knob
            lo, hi = e * r0 + (0, 0, z0), e * r1 + (0, 0, z1)
            s = np.stack([lo[:-1], lo[1:], hi[1:], lo[:-1], hi[1:], hi[:-1]], 1).reshape(-1, 3)
            up = (r0 - r1) / max(z1 - z0, 1e-3)
            nn = np.stack([e[:-1], e[1:], e[1:], e[:-1], e[1:], e[:-1]], 1).reshape(-1, 3) + (0, 0, min(up, 4))
            pos, nor = np.vstack([pos, s]), np.vstack([nor, nn / np.linalg.norm(nn, axis=1, keepdims=True)])
            col = np.vstack([col, np.full((len(s), 3), color)])
        cloth = np.arange(len(pos)) < len(white)
        pos = pos * big + (*foot, 0.06)
        o = np.array([0.0, 0, 0])
        unit = card.flag.unit = float(np.abs(pos).max()) * 1.01 + o[0]
        return pack(pos, nor, col, np.where(cloth, 0.75, 0.3), np.where(cloth, 0.0, 0.8), 0.0, np.where(cloth, 3, 0), card.mean, unit=unit, join=False)[0]
