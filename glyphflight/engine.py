"""The lettering engine: turns any picture into a dense field of coloured letters.

    letters = Lettering(size=(1920, 1200))
    image = letters.draw(rgb, n, Look())      # uint8, height x width x 3

It also holds the small GPU toolkit scenes are written with (`Shader`, `Texture`, `COMMON`).
The GPU context is created on first use, so importing this module is cheap and always works.
"""

from __future__ import annotations

import dataclasses
import difflib
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

f4 = np.float32
LUMA = np.array([0.30, 0.56, 0.14], f4)
CHARS = [chr(i) for i in range(32, 127) if chr(i) not in "_`"]
DEFAULT_SIZE = (1920, 1200)
DEFAULT_FONT = Path(__file__).parent / "fonts" / "DejaVuSansMono-Bold.ttf"

# Every letter forgets its past once in this many frames, each on its own turn. Two renders that
# start at different places therefore agree on every letter once they have run this long.
FORGET = 75
RUN_UP = FORGET
FULL_INK = 0.4515


class GlyphflightError(Exception):
    """A problem worth telling the user about in one plain sentence."""


# ---------------------------------------------------------------- the look


@dataclasses.dataclass
class Look:
    """How a picture becomes letters. The defaults suit most sources."""

    sharp: float = 1.3  # how strongly local contrast shapes the letters
    gamma: float = 0.8  # below 1 lifts the shadows
    ink: float = 1.0  # overall weight of the letters
    lift: float = 1.3  # brightness of the letter colours
    sat: float = 1.25  # saturation
    glow: float = 0.30  # soft bloom around bright letters
    keep: float = 0.04  # how reluctant a letter is to change; higher is calmer
    black: float = 0.03  # anything darker than this becomes empty
    tint: float = 0.08  # colour behind the letters
    flat: float = 0.16  # how readily a smooth area uses plain tone instead of outline shapes
    pop: float = 0.7  # local contrast in the colours
    cg: float = 0.62  # colour gamma
    crf: int = 20  # video quality, lower is better and bigger
    ground: tuple = (4, 5, 9)  # background colour, 0..255

    @classmethod
    def from_dict(cls, values: dict) -> "Look":
        """Build a Look from recipe values. `palette` is accepted and left for the scene to use."""
        known = {field.name for field in dataclasses.fields(cls)}
        values = {k: v for k, v in values.items() if k != "palette"}
        for key in values:
            if key not in known:
                near = difflib.get_close_matches(key, known, 1)
                hint = f" Did you mean '{near[0]}'?" if near else f" Known: {', '.join(sorted(known))}."
                raise GlyphflightError(f"Unknown setting '{key}' in [look].{hint}")
            if key != "ground" and (isinstance(values[key], bool) or not isinstance(values[key], (int, float))):
                raise GlyphflightError(f"'{key}' in [look] should be a number, not {values[key]!r}.")
            if key != "ground" and not abs(values[key]) <= 100:  # also catches nan
                raise GlyphflightError(f"'{key}' in [look] is out of range: {values[key]}.")
        if not 0 <= values.get("crf", 20) <= 51:
            raise GlyphflightError(f"'crf' in [look] should be between 0 and 51, not {values['crf']}.")
        if "crf" in values:
            values["crf"] = int(values["crf"])
        for key in ("gamma", "cg"):
            if not values.get(key, 1) > 0:
                raise GlyphflightError(f"'{key}' in [look] should be above 0.")
        if "ground" in values:
            ground = values["ground"]
            if not (isinstance(ground, (list, tuple)) and len(ground) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in ground)):
                raise GlyphflightError("'ground' in [look] should be [red, green, blue], each from 0 to 255.")
            values["ground"] = tuple(ground)
        return cls(**values)

    def to_dict(self) -> dict:
        values = dataclasses.asdict(self)
        values["ground"] = list(self.ground)
        return values


# ---------------------------------------------------------------- GPU toolkit

_context = None
_quad = None

VERTEX = "#version 330\nin vec2 p;void main(){gl_Position=vec4(p,0,1);}"

# Put in front of every fragment shader: output `o`, resolution `RES`, and noise helpers.
COMMON = """#version 330
#define PI 3.14159265359
#define TAU 6.28318530718
out vec4 o; uniform vec2 RES;
// aspect-correct screen coordinates: y in -1..1 (up), x in -aspect..aspect
vec2 scr(){return (gl_FragCoord.xy*2.-RES)/RES.y;}
uint uh(uvec3 q){q*=uvec3(1597334673U,3812015801U,2798796415U);uint n=q.x^q.y^q.z;n^=n>>15;n*=2246822519U;n^=n>>13;n*=3266489917U;return n^(n>>16);}
float h1(vec3 p){return float(uh(uvec3(ivec3(floor(p)))))/4294967295.;}
float h1(vec2 p){return h1(vec3(p,7.));} float h1(float p){return h1(vec3(p,3.,11.));}
vec3 h3(vec3 p){return vec3(h1(p),h1(p+37.),h1(p+91.));} vec2 h2(vec2 p){return vec2(h1(vec3(p,1.)),h1(vec3(p,2.)));}
// value noise and fractal noise
float vn(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*f*(f*(f*6.-15.)+10.);
 return mix(mix(mix(h1(i),h1(i+vec3(1,0,0)),f.x),mix(h1(i+vec3(0,1,0)),h1(i+vec3(1,1,0)),f.x),f.y),
 mix(mix(h1(i+vec3(0,0,1)),h1(i+vec3(1,0,1)),f.x),mix(h1(i+vec3(0,1,1)),h1(i+vec3(1,1,1)),f.x),f.y),f.z);}
float vn(vec2 x){return vn(vec3(x,.5));}
float fbm(vec3 p,int n){float s=0.,a=.5,t=0.;for(int i=0;i<n;i++){s+=a*vn(p);t+=a;a*=.5;p=p*2.03+17.1;}return s/t;}
mat2 rot(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
float smin(float a,float b,float k){float h=max(k-abs(a-b),0.)/k;return min(a,b)-h*h*k*.25;}
vec3 aces(vec3 x){return clamp((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14),0.,1.);}
"""


def gpu():
    """The shared, windowless OpenGL context. Created on first use."""
    global _context, _quad
    if _context is not None:
        return _context
    import moderngl

    chosen = os.environ.get("GLYPHFLIGHT_GL")
    if chosen:
        attempts = [{"backend": chosen}] if chosen != "default" else [{}]
    elif sys.platform.startswith("linux"):
        attempts = [{"backend": "egl"}, {}]
    else:
        attempts = [{}]
    problems = []
    for options in attempts:
        try:
            _context = moderngl.create_context(standalone=True, require=330, **options)
            break
        except Exception as error:  # drivers raise all sorts of things here
            problems.append(f"{options.get('backend', 'default')}: {error}")
    if _context is None:
        raise GlyphflightError(
            "Could not start OpenGL 3.3 (" + "; ".join(problems) + "). Update your graphics driver, or on a "
            "Linux machine without a graphics card install Mesa's software renderer (libegl1 and libgl1-mesa-dri)."
        )
    _quad = _context.buffer(np.array([-1, -1, 3, -1, -1, 3], f4).tobytes())
    return _context


def __getattr__(name):
    if name == "ctx":  # `from glyphflight.engine import ctx` still works, and starts the GPU
        return gpu()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Texture:
    """A picture on the GPU: HxW, HxWxC, or (3D) DxHxWxC, uint8 or float32. Row 0 is v = 0."""

    def __init__(self, array, repeat=(True, True), linear=True, mip=False):
        import moderngl

        ctx = gpu()
        array = np.ascontiguousarray(array)
        if array.dtype not in (np.uint8, f4):
            array = array.astype(f4)
        self.dt = "f1" if array.dtype == np.uint8 else "f4"
        if array.ndim == 4:
            depth, height, width, channels = array.shape
            self.t = ctx.texture3d((width, height, depth), channels, array.tobytes(), dtype=self.dt, alignment=1)
            self.t.repeat_x = self.t.repeat_y = self.t.repeat_z = True
        else:
            height, width = array.shape[:2]
            limit = ctx.info["GL_MAX_TEXTURE_SIZE"]
            if max(height, width) > limit:
                raise GlyphflightError(f"Picture is {width}x{height}; this graphics card takes at most {limit} a side.")
            channels = 1 if array.ndim == 2 else array.shape[2]
            self.t = ctx.texture((width, height), channels, array.tobytes(), dtype=self.dt, alignment=1)
            self.t.repeat_x, self.t.repeat_y = repeat
        self.mip = mip
        plain = moderngl.LINEAR if linear else moderngl.NEAREST
        if mip:
            self.t.build_mipmaps()
        self.t.filter = (moderngl.LINEAR_MIPMAP_LINEAR if mip else plain, plain)

    def write(self, array):
        array = np.ascontiguousarray(array)
        self.t.write((array if array.dtype == np.uint8 else array.astype(f4)).tobytes())
        if self.mip:
            self.t.build_mipmaps()


class Shader:
    """A full-frame fragment shader. Call it with uniforms by name; row 0 of the result is the top.

    `COMMON` is put in front of the source. A Texture or another Shader binds as a sampler.
    dtype 'f1' returns uint8, 'f4' returns float32. keep=True leaves the result on the GPU.
    The frame is drawn in tiles so that the desktop stays responsive on slow graphics chips.
    """

    def __init__(self, source, size=DEFAULT_SIZE, tile=240, dtype="f4", keep=False):
        import moderngl

        ctx = gpu()
        self.p = ctx.program(vertex_shader=VERTEX, fragment_shader=COMMON + source)
        self.v = ctx.vertex_array(self.p, [(_quad, "2f", "p")])
        self.size, self.tile, self.dtype, self.keep = tuple(size), tile, dtype, keep
        self.tex = self.t = ctx.texture(self.size, 4, dtype=dtype)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fb = ctx.framebuffer([self.tex])
        if "RES" in self.p:
            self.p["RES"].value = tuple(map(float, self.size))

    def __call__(self, /, **uniforms):
        unit = 0
        for name, value in uniforms.items():
            if name not in self.p:
                continue  # the compiler drops uniforms the shader never uses
            if hasattr(value, "t"):
                value.t.use(unit)
                self.p[name].value = unit
                unit += 1
            elif isinstance(value, np.ndarray):
                self.p[name].write(value.astype(f4).tobytes())
            else:
                self.p[name].value = value
        self.fb.use()
        width, height = self.size
        for y in range(0, height, self.tile):
            for x in range(0, width, self.tile * 2):
                self.fb.scissor = (x, y, min(self.tile * 2, width - x), min(self.tile, height - y))
                self.v.render()
                _context.finish()
        self.fb.scissor = None
        if self.keep:
            return self
        raw = self.fb.read(components=4, dtype=self.dtype, alignment=1)
        return np.frombuffer(raw, f4 if self.dtype == "f4" else np.uint8).reshape(height, width, 4)[::-1]


# ---------------------------------------------------------------- letters


def auto_cell(size) -> tuple[int, int]:
    """Letter size that keeps about 320 letters across the screen: 6x12 at 1920 wide, 12x24 at 3840."""
    width = max(5, round(size[0] / 320))
    return width, width * 2


def _draw_glyphs(font, cell):
    """Every character as coverage 0..1, drawn large and averaged down to the cell."""
    cw, ch = cell
    over = 6
    try:
        probe = ImageFont.truetype(str(font), 100)
        face = ImageFont.truetype(str(font), round(cw * over / (probe.getlength("M") / 100)))
    except OSError as error:
        raise GlyphflightError(f"Could not open the font {font}: {error}") from error
    if abs(probe.getlength("i") - probe.getlength("M")) > 1:
        raise GlyphflightError(f"{Path(font).name} is not a fixed-width font. Pick a monospaced one.")
    ascent, descent = face.getmetrics()
    glyphs = []
    for char in CHARS:
        image = Image.new("L", (cw * over, ch * over))
        ImageDraw.Draw(image).text((0, (ch * over - ascent - descent) / 2), char, 255, font=face)
        glyphs.append(np.asarray(image.resize((cw, ch), Image.BOX), f4) / 255)
    return np.array(glyphs)


_INK = """uniform sampler2D at,ti,tb;uniform vec3 gnd;uniform ivec2 cell,grid,origin;
void main(){ivec2 q=ivec2(gl_FragCoord.x,RES.y-gl_FragCoord.y)-origin;ivec2 c=q/cell,r=q%cell;
 if(q.x<0||q.y<0||c.x>=grid.x||c.y>=grid.y){o=vec4(gnd,1);return;}
 vec4 a=texelFetch(ti,c,0);float k=texelFetch(at,ivec2(int(a.a+.5)*cell.x+r.x,r.y),0).r;
 o=vec4(mix(gnd+texelFetch(tb,c,0).rgb,a.rgb,k),1);}"""

_SHRINK = """uniform sampler2D s;uniform vec2 px;uniform int taps;
void main(){vec2 p=gl_FragCoord.xy/RES;vec4 c=vec4(0);
 for(int j=0;j<taps;j++)for(int i=0;i<taps;i++)c+=texture(s,p+px*(vec2(i,j)*2.-float(taps-1)));
 o=c/float(taps*taps);}"""

_BLUR = """uniform sampler2D s;uniform vec2 d;
void main(){vec2 p=gl_FragCoord.xy/RES;vec4 c=vec4(0);float w=0.;
 for(int i=-6;i<=6;i++){float k=exp(-float(i*i)/9.);c+=k*texture(s,p+d*float(i)/RES);w+=k;}o=c/w;}"""

_FINISH = """uniform sampler2D a,b;uniform float g;
void main(){vec2 p=gl_FragCoord.xy/RES;vec3 x=texture(a,p).rgb,y=texture(b,p).rgb;o=vec4(1.-(1.-x)*(1.-y*g),1);}"""


class Lettering:
    """Turns frames into letters. It remembers the previous frame so that letters stay calm.

    size: output size, any. cell: letter size in pixels, None picks one that suits the screen.
    When cells do not divide the screen evenly the grid is centred.
    """

    def __init__(self, size=DEFAULT_SIZE, cell=None, font=None):
        self.size = width, height = tuple(int(v) for v in size)
        self.cell = cw, ch = tuple(int(v) for v in (cell or auto_cell(size)))
        if width % 2 or height % 2:
            raise GlyphflightError(f"The size {width}x{height} must be even in both directions (video needs it).")
        if cw < 4 or ch < 6:
            raise GlyphflightError(f"Letters of {cw}x{ch} pixels are too small to read. Use at least 4x6.")
        self.cols, self.rows = width // cw, height // ch
        if self.cols < 8 or self.rows < 8:
            raise GlyphflightError(f"{width}x{height} is too small for letters of {cw}x{ch} pixels.")
        self.origin = (width - self.cols * cw) // 2, (height - self.rows * ch) // 2
        self.font = Path(font) if font else DEFAULT_FONT
        self.chars = CHARS
        count = self.cols * self.rows

        # Shapes are compared on a grid of half the pixels.
        self.sub = sx, sy = max(3, round(cw / 2)), max(4, round(ch / 2))
        glyphs = _draw_glyphs(self.font, self.cell)
        self.weight = glyphs.mean((1, 2))
        # Full tone means this much ink. A font whose heaviest letter is lighter still aims for it.
        self.full = max(self.weight.max(), FULL_INK)
        small = [cv2.resize(g, (sx, sy), interpolation=cv2.INTER_AREA) for g in glyphs]
        soft = [cv2.GaussianBlur(g, (0, 0), 0.55 * sx / 3, borderType=cv2.BORDER_CONSTANT) for g in small]
        self.shapes = np.array(soft).reshape(len(glyphs), -1)
        self.shape_power = (self.shapes**2).sum(1)

        # Tone ramp: letters by weight, without the ones that hang below the line or look like brackets.
        ramp = [k for k in np.argsort(self.weight) if CHARS[k] not in "gjqpy@Q[]|"]
        self.ramp = np.array(ramp)
        self.ramp_tone = self.weight[self.ramp] / self.full

        self.grain = np.random.default_rng(5).uniform(-1, 1, count).astype(f4)
        self.turn = np.random.default_rng(9).integers(0, FORGET, count)
        self.previous = None

        atlas = (glyphs.transpose(1, 0, 2).reshape(ch, -1) * 255 + 0.5).astype("u1")
        empty = np.zeros((self.rows, self.cols, 4), f4)
        self._atlas = Texture(atlas, (False, False), linear=False)
        self._front = Texture(empty, (False, False), linear=False)
        self._back = Texture(empty, (False, False), linear=False)
        zoom = max(1, round(cw / 6))
        small_size = max(1, width // (4 * zoom)), max(1, height // (4 * zoom))
        self._taps = 2 * zoom
        self._ink = Shader(_INK, self.size, height, "f1", keep=True)
        self._shrink = Shader(_SHRINK, small_size, height, "f4", keep=True)
        self._blur_x = Shader(_BLUR, small_size, height, "f4", keep=True)
        self._blur_y = Shader(_BLUR, small_size, height, "f4", keep=True)
        self._finish = Shader(_FINISH, self.size, height, "f1")
        for shader in (self._ink, self._shrink, self._blur_x, self._blur_y):
            shader.tex.repeat_x = shader.tex.repeat_y = False

    def reset(self):
        """Forget the previous frame. Call before jumping to another moment."""
        self.previous = None

    @property
    def letters(self):
        """The letters of the last frame, rows x cols of indexes into `chars`."""
        return None if self.previous is None else self.previous.reshape(self.rows, self.cols)

    def glyph(self, char: str) -> int:
        """Index of a character, for use in `over`."""
        return CHARS.index(char)

    def _fit(self, rgb):
        """Whatever a scene returns, as float 0..1 covering exactly the letter grid."""
        rgb = np.asarray(rgb)[..., :3]
        width, height = self.size
        if rgb.shape[:2] != (height, width):
            rgb = cover(rgb, self.size)
        x, y = self.origin
        rgb = rgb[y : y + self.rows * self.cell[1], x : x + self.cols * self.cell[0]]
        if rgb.dtype == np.uint8:
            return rgb.astype(f4) / 255
        return np.clip(np.nan_to_num(rgb), 0, 1).astype(f4)

    def draw(self, rgb, n, look=None, over=None):
        """One frame of letters, uint8 height x width x 3.

        rgb: the picture, uint8 or float 0..1. n: frame number (drives the turn-taking above).
        over: optional (mask, glyph index, colour) per letter, for text that has to stay readable.
        Tone decides how heavy a letter is; LOCAL contrast, taken relative to its surroundings so that
        it survives in bright areas, decides its shape and its colour.
        """
        look = look or Look()
        letters, half, detail = self._choose(rgb, n, look)
        return self._paint(letters, half, detail, look, over)

    def follow(self, rgb, n, look=None):
        """Like `draw`, but only remember the letters. Much cheaper; used to run up to a frame."""
        self._choose(rgb, n, look or Look())

    def _choose(self, rgb, n, look):
        cols, rows = self.cols, self.rows
        sx, sy = self.sub
        rgb = self._fit(rgb)

        # Light, and detail relative to the neighbourhood, at two scales.
        half = cv2.resize(rgb, (cols * sx, rows * sy), interpolation=cv2.INTER_AREA)
        light = half @ LUMA
        step = sx * 4 / 3
        coarse = cv2.resize(light, (round(cols * sx / step), round(rows * sy / step)), interpolation=cv2.INTER_AREA)

        def surround(sigma):
            return cv2.resize(cv2.GaussianBlur(coarse, (0, 0), sigma), (cols * sx, rows * sy))

        near, wide = surround(1.0), surround(4.0)
        detail = (light - near) / (near + 0.10) + 0.8 * (near - wide) / (wide + 0.12)
        detail = np.clip(detail, -1.2, 1.2)
        tone = np.clip(near - look.black, 0, 1) ** look.gamma
        tone = tone * 1.55 / (1 + 1.25 * tone)
        tone = np.clip(tone * look.ink * (1 + look.sharp * detail), 0, 1)

        # Best letter by shape.
        cells = tone.reshape(rows, sy, cols, sx).transpose(0, 2, 1, 3).reshape(-1, sx * sy)
        mean, spread = cells.mean(1), cells.std(1)
        error = self.shape_power[None] - 2 * (cells * self.full * 1.25) @ self.shapes.T
        error = error / (sx * sy) * 6
        best = error.argmin(1)
        # Best letter by weight, for smooth areas.
        want = np.clip(mean * (1 + 0.10 * self.grain), 0, 1)
        toned = self.ramp[np.clip(np.searchsorted(self.ramp_tone, want), 0, len(self.ramp) - 1)]
        smooth = spread < look.flat * (0.25 + mean)
        vacant = mean < 0.012

        chosen_shape, chosen_tone = best, toned
        old = self.previous
        if old is not None:  # stay with the old letter while it is nearly as good
            each = np.arange(len(cells))
            chosen_shape = np.where(error[each, old] - error[each, best] < look.keep, old, best)
            chosen_tone = np.where(np.abs(self.weight[old] / self.full - want) < 0.055, old, toned)
        letters = np.where(vacant, 0, np.where(smooth, chosen_tone, chosen_shape))
        if old is not None:
            fresh = np.where(vacant, 0, np.where(smooth, toned, best))
            letters = np.where((self.turn + n) % FORGET == 0, fresh, letters)
        self.previous = letters
        return letters, half, detail

    def _paint(self, letters, half, detail, look, over):
        cols, rows = self.cols, self.rows
        sx, sy = self.sub

        # Colour: between the average and the brightest spot of each cell.
        average = cv2.resize(half, (cols, rows), interpolation=cv2.INTER_AREA)
        peak = cv2.dilate(half, np.ones((sy, sx), "u1"), anchor=(0, 0))[::sy, ::sx]
        colour = average * 0.6 + peak * 0.4
        grey = (colour @ LUMA)[..., None]
        colour = np.clip(grey + (colour - grey) * look.sat, 0, None)
        top = np.maximum(colour.max(2, keepdims=True), 1e-3)
        local = cv2.resize(detail, (cols, rows), interpolation=cv2.INTER_AREA)[..., None]
        bright = np.clip(look.lift * top**look.cg * (1 + look.pop * local), 0, 1.15)
        colour = np.clip(colour / top * bright, 0, 1)

        letters = letters.reshape(rows, cols)
        if over is not None:
            mask, index, ink = over
            letters = np.where(mask, index, letters)
            colour = np.where(np.asarray(mask)[..., None], ink, colour)

        self._front.write(np.dstack([colour, letters]).astype(f4))
        behind = average * look.tint
        self._back.write(np.dstack([behind, behind[..., :1]]).astype(f4))
        self._ink(
            at=self._atlas, ti=self._front, tb=self._back, gnd=tuple(v / 255 for v in look.ground),
            cell=self.cell, grid=(cols, rows), origin=self.origin,
        )  # fmt: skip
        self._shrink(s=self._ink, px=(1 / self.size[0], 1 / self.size[1]), taps=self._taps)
        self._blur_x(s=self._shrink, d=(1.0, 0.0))
        self._blur_y(s=self._blur_x, d=(0.0, 1.0))
        return self._finish(a=self._ink, b=self._blur_y, g=look.glow)[..., :3].copy()


def cover(rgb, size):
    """Scale and centre-crop a picture so that it fills `size` completely."""
    width, height = size
    h, w = rgb.shape[:2]
    scale = max(width / w, height / h)
    tw, th = min(w, round(width / scale)), min(h, round(height / scale))
    x, y = (w - tw) // 2, (h - th) // 2
    way = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    out = cv2.resize(np.ascontiguousarray(rgb[y : y + th, x : x + tw]), (width, height), interpolation=way)
    return out
