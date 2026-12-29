"""OpenGL 3.3 without any extra package: a hidden window, a context, and the functions this program uses, straight from Windows (opengl32.dll) and the driver of the graphics card.

    gl = GL()            raises an exception when this computer cannot do it (then the simple drawing of car3d.py is used)
    gl.ClearColor(...)   every function by its name without the gl in front"""
import ctypes
from ctypes import wintypes as W

import numpy as np

F, I, U, P, S, B, Z = ctypes.c_float, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ubyte, ctypes.c_ssize_t
# name: (result, arguments)
OLD = dict(GetString=(S, U), GetError=(U,), Viewport=(None, I, I, I, I), ClearColor=(None, F, F, F, F), Clear=(None, U), Enable=(None, U), Disable=(None, U), BlendFunc=(None, U, U), DepthFunc=(None, U), DepthMask=(None, B),
           GenTextures=(None, I, P), DeleteTextures=(None, I, P), BindTexture=(None, U, U), TexImage2D=(None, U, I, I, I, I, I, U, U, P), TexSubImage2D=(None, U, I, I, I, I, I, U, U, P), TexParameteri=(None, U, U, I), TexParameterf=(None, U, U, F),
           TexParameterfv=(None, U, U, P), DrawArrays=(None, U, I, I), DrawElements=(None, U, I, U, P), ReadPixels=(None, I, I, I, I, U, U, P), PixelStorei=(None, U, I), CullFace=(None, U), ReadBuffer=(None, U), DrawBuffer=(None, U), Finish=(None,),
           PolygonOffset=(None, F, F), GetIntegerv=(None, U, P), ColorMask=(None, B, B, B, B), Scissor=(None, I, I, I, I), GetTexImage=(None, U, I, U, U, P), FrontFace=(None, U), Flush=(None,))
NEW = dict(CreateShader=(U, U), ShaderSource=(None, U, I, P, P), CompileShader=(None, U), GetShaderiv=(None, U, U, P), GetShaderInfoLog=(None, U, I, P, P), CreateProgram=(U,), AttachShader=(None, U, U), LinkProgram=(None, U), GetProgramiv=(None, U, U, P),
           GetProgramInfoLog=(None, U, I, P, P), UseProgram=(None, U), GetUniformLocation=(I, U, S), Uniform1i=(None, I, I), Uniform1f=(None, I, F), Uniform2f=(None, I, F, F), Uniform3f=(None, I, F, F, F), Uniform4f=(None, I, F, F, F, F),
           Uniform3fv=(None, I, I, P), Uniform1fv=(None, I, I, P), UniformMatrix4fv=(None, I, I, B, P), GenVertexArrays=(None, I, P), BindVertexArray=(None, U), GenBuffers=(None, I, P), BindBuffer=(None, U, U), BufferData=(None, U, Z, P, U),
           BufferSubData=(None, U, Z, Z, P), VertexAttribPointer=(None, U, I, U, B, I, P), EnableVertexAttribArray=(None, U), VertexAttribDivisor=(None, U, U), DrawArraysInstanced=(None, U, I, I, I), GenFramebuffers=(None, I, P), BindFramebuffer=(None, U, U), FramebufferTexture2D=(None, U, U, U, U, I),
           GenRenderbuffers=(None, I, P), BindRenderbuffer=(None, U, U), RenderbufferStorage=(None, U, U, I, I), RenderbufferStorageMultisample=(None, U, I, U, I, I), FramebufferRenderbuffer=(None, U, U, U, U), CheckFramebufferStatus=(U, U),
           BlitFramebuffer=(None, I, I, I, I, I, I, I, I, U, U), ActiveTexture=(None, U), GenerateMipmap=(None, U), DrawBuffers=(None, I, P), MapBufferRange=(P, U, Z, Z, U), UnmapBuffer=(B, U), DeleteBuffers=(None, I, P),
           BlendEquation=(None, U), BlendFuncSeparate=(None, U, U, U, U), Uniform4fv=(None, I, I, P), Uniform2fv=(None, I, I, P), GenQueries=(None, I, P), BeginQuery=(None, U, U), EndQuery=(None, U), GetQueryObjectui64v=(None, U, U, P),
           DeleteFramebuffers=(None, I, P), DeleteVertexArrays=(None, I, P), GetAttribLocation=(I, U, S), DeleteProgram=(None, U), DeleteShader=(None, U),
           GenSamplers=(None, I, P), BindSampler=(None, U, U), SamplerParameteri=(None, U, U, I))


class Format(ctypes.Structure):
    _fields_ = [("size", W.WORD), ("version", W.WORD), ("flags", W.DWORD), ("kind", B), ("color", B), ("rest", B * 13), ("depth", B), ("stencil", B), ("aux", B), ("layer", B), ("reserved", B), ("masks", W.DWORD * 3)]


class GL:
    def __init__(self):
        try:
            ctypes.WinDLL("nvapi64")                   # a laptop with two graphics cards gives a program the slow one, unless this file of the fast card is loaded first
        except OSError:
            pass                                       # there is no such card: then the one there is
        self.lib, user, gdi, core = (ctypes.WinDLL(q) for q in ("opengl32", "user32", "gdi32", "kernel32"))
        user.CreateWindowExW.restype, user.CreateWindowExW.argtypes = W.HWND, [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD, I, I, I, I, W.HWND, W.HMENU, W.HINSTANCE, P]
        user.GetDC.restype, user.GetDC.argtypes = W.HDC, [W.HWND]
        gdi.ChoosePixelFormat.argtypes, gdi.SetPixelFormat.argtypes = [W.HDC, P], [W.HDC, I, P]
        wgl = self.lib
        wgl.wglCreateContext.restype, wgl.wglCreateContext.argtypes = P, [W.HDC]
        wgl.wglMakeCurrent.argtypes, wgl.wglDeleteContext.argtypes = [W.HDC, P], [P]
        wgl.wglGetProcAddress.restype, wgl.wglGetProcAddress.argtypes = P, [S]
        self.window = user.CreateWindowExW(0, "STATIC", "", 0x80000000, 0, 0, 16, 16, None, None, None, None)      # never shown
        if not self.window:
            raise OSError("no window")
        self.dc = user.GetDC(self.window)
        f = Format(size=ctypes.sizeof(Format), version=1, flags=0x24, kind=0, color=32, depth=24)      # draws to a window, OpenGL
        if not gdi.SetPixelFormat(self.dc, gdi.ChoosePixelFormat(self.dc, ctypes.byref(f)), ctypes.byref(f)):
            raise OSError("no pixel format")
        first = wgl.wglCreateContext(self.dc)
        if not first or not wgl.wglMakeCurrent(self.dc, first):
            raise OSError("no context")
        make = wgl.wglGetProcAddress(b"wglCreateContextAttribsARB")
        if not make:
            raise OSError("no OpenGL 3")
        want = (I * 7)(0x2091, 3, 0x2092, 3, 0x9126, 1, 0)                          # version 3.3, core
        self.context = ctypes.WINFUNCTYPE(P, W.HDC, P, P)(make)(self.dc, None, want)
        if not self.context or not wgl.wglMakeCurrent(self.dc, self.context):
            raise OSError("no OpenGL 3.3")
        wgl.wglDeleteContext(first)
        for name, (result, *args) in OLD.items():
            f = getattr(wgl, "gl" + name)
            f.restype, f.argtypes = result, args
            setattr(self, name, f)
        for name, (result, *args) in NEW.items():
            at = wgl.wglGetProcAddress(b"gl" + name.encode())
            if not at:
                raise OSError("no gl" + name)
            setattr(self, name, ctypes.WINFUNCTYPE(result, *args)(at))
        self.card = "%s, %s" % (self.GetString(0x1F01).decode(), self.GetString(0x1F02).decode())

    def one(self, make):
        """A new texture, buffer, ... by the function that makes them"""
        n = U()
        make(1, ctypes.byref(n))
        return n.value

    def check(self, where=""):
        e = self.GetError()
        if e:
            raise RuntimeError("OpenGL error %x %s" % (e, where))


def address(a):
    return a.ctypes.data_as(P)