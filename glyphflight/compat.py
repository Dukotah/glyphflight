"""Lets scenes written for the original prototype run unchanged.

Those scenes start with `from fine import *` (or `mesh`, `engine`), sometimes `import flow` or
`import video`, and define `S = S_(...)` and `frame(n)`. `prepare()` answers those imports with this
package. Such scenes are always drawn at 1920x1200 and scaled to the size you ask for.
"""

import os  # noqa: F401  (the prototype's star import handed these to every scene)
import subprocess  # noqa: F401
import sys
import time  # noqa: F401
import types

import cv2  # noqa: F401
import numpy as np
from PIL import Image, ImageDraw, ImageFont  # noqa: F401

from . import engine, flow, mesh, video
from .engine import CHARS, COMMON, LUMA, Look, Shader, Texture  # noqa: F401

f4 = np.float32
W, H, CW, CH = 1920, 1200, 6, 12
COLS, ROWS = W // CW, H // CH
OVER = [None]  # (mask, glyph index, colour) per letter: text that must stay readable


class S_:
    """The prototype's settings object: loop and look in one."""

    def __init__(self, name, loop, fps=30, **look):
        self.name, self.loop, self.fps, self.N = name, loop, fps, int(round(loop * fps))
        self.look = Look.from_dict(look)

    def __getattr__(self, key):
        if key == "look":
            raise AttributeError(key)
        return getattr(self.look, key)


def main(S, frame):
    """Prototype scenes end in `main(S, frame)`. Rendering is the command line's job now."""
    print(f"Render this scene with: glyphflight render {sys.argv[0]}")


def __getattr__(name):
    if name == "ctx":
        return engine.gpu()
    raise AttributeError(name)


def prepare():
    """Answer the prototype's imports with this package."""
    OVER[0] = None
    gathered = types.ModuleType("fine")
    for key, value in globals().items():
        if not key.startswith("__") and key != "prepare":
            setattr(gathered, key, value)
    gathered.ctx = engine.gpu()
    meshes = types.ModuleType("mesh")
    meshes.__dict__.update({k: v for k, v in gathered.__dict__.items() if not k.startswith("__")})
    for key in ("cluster", "normals", "look", "gl", "T2", "Mesh"):
        setattr(meshes, key, getattr(mesh, key))
    import moderngl

    meshes.moderngl = moderngl
    sys.modules.update(fine=gathered, mesh=meshes, flow=flow, video=video)
