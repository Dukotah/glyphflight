import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))


@pytest.fixture(scope="session")
def has_gpu():
    from glyphflight.engine import GlyphflightError, gpu

    try:
        gpu()
    except GlyphflightError as error:
        pytest.skip(f"no OpenGL here: {error}")


SCENE = """
import numpy as np
from glyphflight.engine import Look, Shader

SOURCE = '''uniform float t;void main(){vec2 p=scr();float a=TAU*t;
 float d=length(p-vec2(.1*cos(a),.1*sin(a)));float rings=.5+.5*sin(d*24.);
 o=vec4(vec3(1.,.6,.25)*rings*exp(-d)+vec3(.05,.15,.3)*vn(p*6.),1);}'''


class Rings:
    name, credit, fps, loop = 'rings', 'Nobody, 2026, public domain', 30, SECONDS
    look = Look(sharp=1.6)

    def __init__(self, size):
        self.size, self.shader = size, Shader(SOURCE, size, dtype='f1')

    def frame(self, n):
        return self.shader(t=n / (self.loop * self.fps))[..., :3]


def make(size):
    return Rings(size)
"""


@pytest.fixture
def rings(tmp_path):
    """A small scene written in Python; call it with the loop length in seconds."""

    def write(seconds=5.0):
        path = tmp_path / "rings.py"
        path.write_text(textwrap.dedent(SCENE.replace("SECONDS", repr(seconds))), encoding="utf-8")
        return path

    return write
