"""Scenes: anything that can say what the picture looks like at frame n.

A scene has `name`, `loop` (seconds), `fps`, `look` (a Look), `credit`, and `frame(n)` returning an
HxWx3 picture, uint8 or float 0..1, at the output size. Two rules make the loop exact:
  * every motion completes a whole number of cycles per loop;
  * frame(n) depends on n and nothing else, so any frame can be drawn first.

`load()` accepts a recipe (.toml, or the same thing as a dict), footage, or a scene written in Python.
Python scenes are programs. Loading one runs it, so only load files you trust.
"""

from __future__ import annotations

import contextlib
import unicodedata
import difflib
import math
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from .engine import DEFAULT_SIZE, FORGET, GlyphflightError, Look

VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mpg", ".mpeg", ".ogv"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


@runtime_checkable
class Scene(Protocol):
    name: str
    loop: float
    fps: int
    look: Look
    credit: str

    def frame(self, n: int) -> np.ndarray: ...


def frame_count(scene) -> int:
    return int(round(scene.loop * scene.fps))


def check_motion(motion: dict) -> int:
    """Refuse misspelt or impossible [motion] settings; returns the frame rate."""
    known = ("seconds", "fps", "mood", "start", "fade")
    for key, value in motion.items():
        if key not in known:
            near = difflib.get_close_matches(key, known, 1)
            raise GlyphflightError(f"Unknown setting '{key}' in [motion]." + (f" Did you mean '{near[0]}'?" if near else f" Known: {', '.join(known)}."))
        if key != "mood" and (isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 3600):
            raise GlyphflightError(f"[motion] {key} should be a number from 0 to 3600, not {value!r}.")
    fps = int(motion.get("fps", 30))
    if not 5 <= fps <= 120:
        raise GlyphflightError(f"[motion] fps should be between 5 and 120, not {fps}.")
    return fps


def tidy_loop(seconds, fps=30) -> float:
    """The nearest loop length of whole letter cycles (2.5 s at 30 fps), at least one."""
    cycle = FORGET / fps
    return max(1, round(seconds / cycle)) * cycle


_RESERVED = {"con", "prn", "aux", "nul", *(f"{port}{n}" for port in ("com", "lpt") for n in range(10))}  # not allowed on Windows


def slug(text: str) -> str:
    """A name that is safe as a file or folder everywhere. It can never lead out of its folder."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    name = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:60].strip("-") or "scene"
    return name + "-scene" if name in _RESERVED else name


# ---------------------------------------------------------------- finding and loading


def recipe_folders() -> list[Path]:
    """Where recipes are looked up by name: the current folder, your own, the bundled ones."""
    return [
        Path.cwd(),
        Path(os.environ.get("GLYPHFLIGHT_HOME") or Path.home() / "Glyphflight"),
        Path(__file__).parent / "recipes",
    ]


def find(name) -> Path:
    path = Path(name).expanduser()
    if path.is_dir() and (path / "recipe.toml").exists():
        return path / "recipe.toml"
    if path.exists():
        return path
    if not path.suffix and path.name == str(name):
        for folder in recipe_folders():
            for candidate in (folder / f"{name}.toml", folder / str(name) / "recipe.toml"):
                if candidate.exists():
                    return candidate
    raise GlyphflightError(f"There is no file or recipe called '{name}'. `glyphflight list` shows what is available.")


def read_recipe(path) -> dict:
    path = Path(path)
    try:
        # utf-8-sig: Notepad likes to put a byte order mark at the front
        recipe = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise GlyphflightError(f"{path.name} is not a valid recipe: {error}") from error
    # Results are written under this name, and recipes come from strangers: "/home/you/holiday" must not get through.
    recipe["name"] = slug(recipe.get("name") or (path.parent.name if path.stem == "recipe" else path.stem))
    return _resolve(recipe, path.resolve().parent, guarded=True)


_TEXTS = ("file", "url", "title", "artist", "year", "license", "license_url", "page", "source", "credit", "ground")
_SECTIONS = {"name": str, "title": str, "credit": str, "art": dict, "look": dict, "masks": dict, "motion": dict, "layer": list, "camera": list}
_RANGES = {"x": (-1, 2), "y": (-1, 2), "zoom": (0.1, 20), "strength": (0, 10), "at": (0, 1000)}


def check_recipe(recipe: dict):
    """Name whatever is misspelt, of the wrong kind or out of range, before anything is drawn."""
    for name, value in recipe.items():
        if name.startswith("_"):
            continue
        if name not in _SECTIONS:
            near = difflib.get_close_matches(name, _SECTIONS, 1)
            raise GlyphflightError(f"Unknown part '{name}' in the recipe." + (f" Did you mean '{near[0]}'?" if near else f" Known: {', '.join(_SECTIONS)}."))
        kind = _SECTIONS[name]
        if name in ("layer", "camera") and (not isinstance(value, list) or not all(isinstance(v, dict) for v in value)):
            raise GlyphflightError(f"Every {name} needs its own [[{name}]] line, with two brackets on each side.")
        if not isinstance(value, kind):
            raise GlyphflightError(f"'{name}' should be {'a [' + name + '] section' if kind is dict else 'text in quotes'}, not {value!r}.")
    _check_values(recipe)
    art = recipe.get("art", {})
    for key in _TEXTS:
        if key == "year" and isinstance(art.get(key), int):
            art[key] = str(art[key])
        if not isinstance(art.get(key, ""), str):
            raise GlyphflightError(f"[art] {key} should be text in quotes, not {art[key]!r}.")
    crop = art.get("crop", "auto")
    if crop != "auto" and not (isinstance(crop, (list, tuple)) and len(crop) == 4 and all(_number(v) for v in crop)):
        raise GlyphflightError("[art] crop should be [left, top, right, bottom] between 0 and 1, for example [0, 0, 1, 0.9].")
    for part in ("layer", "camera"):
        for item in recipe.get(part, []):
            for key, value in item.items():
                low, high = _RANGES.get(key, (None, None))
                if low is not None and not (_number(value) and low <= value <= high):
                    raise GlyphflightError(f"[[{part}]] {key} should be a number from {low} to {high}, not {value!r}.")
    motion = recipe.get("motion", {})
    check_motion(motion)
    mood = motion.get("mood")
    if mood is not None and not isinstance(mood, str) and not (isinstance(mood, (list, tuple)) and all(isinstance(m, str) for m in mood)):
        raise GlyphflightError(f"[motion] mood should be a word in quotes, not {mood!r}.")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_values(value, where="the recipe"):
    if isinstance(value, dict):
        for key, part in value.items():
            _check_values(part, f"'{key}'")
    elif isinstance(value, (list, tuple)):
        for part in value:
            _check_values(part, where)
    elif isinstance(value, float) and not math.isfinite(value):
        raise GlyphflightError(f"{where} is {value}, which is not a usable number.")
    elif isinstance(value, str) and "\0" in value:
        raise GlyphflightError(f"{where} contains a character that cannot be used.")


def _resolve(recipe: dict, folder: Path, guarded=False) -> dict:
    """Make the picture's path absolute, so that a recipe works from anywhere."""
    art = recipe.get("art")
    if not isinstance(art, dict) or not (art.get("file") or art.get("url")):
        raise GlyphflightError("The recipe needs an [art] section with a `file` or a `url`.")
    check_recipe(recipe)
    if art.get("file"):
        if str(art["file"]).startswith(("\\\\", "//")) and guarded:
            # Merely looking at \\server\share makes Windows log in there, and recipes come from strangers.
            raise GlyphflightError("The recipe's picture is on a network path. Copy the picture to this computer, or map the drive to a letter.")
        file = Path(art["file"]).expanduser()
        file = file if file.is_absolute() else folder / file
        if not file.is_file() and not art.get("url"):
            raise GlyphflightError(f"The recipe's picture is missing: {file}")
        if file.is_file():
            art["file"] = str(file)
        else:
            del art["file"]
    return recipe


def write_recipe(recipe: dict, path) -> Path:
    """Save a recipe as TOML (plain values, tables and lists of tables, which is all a recipe has)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(_readable(recipe), encoding="utf-8")
    os.replace(draft, path)
    return path


def _readable(recipe: dict) -> str:
    """The recipe with a comment on each choice; plain TOML if commenting would change what it says."""
    plain = to_toml(recipe)
    try:
        from .animate import explain

        text = explain(recipe)
        return text if tomllib.loads(text) == tomllib.loads(plain) else plain
    except Exception:  # a comment is never worth losing the recipe for
        return plain


def settle(recipe: dict) -> dict:
    """The recipe exactly as it will read once saved, so that a later run finds the same thing."""
    return tomllib.loads(to_toml(recipe))


def to_toml(recipe: dict) -> str:
    def value(v):
        if isinstance(v, (bool, np.bool_)):
            return "true" if v else "false"
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return repr(round(float(v), 6))
        if isinstance(v, (list, tuple, np.ndarray)):
            return "[" + ", ".join(value(x) for x in v) + "]"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{key(k)} = {value(x)}" for k, x in v.items() if x is not None) + "}"
        text = str(v).replace("\\", "\\\\").replace('"', '\\"')
        return '"' + re.sub(r"[\x00-\x1f\x7f]", lambda m: f"\\u{ord(m[0]):04x}", text) + '"'

    def key(k):
        return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else value(k)

    def table(values):
        return [f"{key(k)} = {value(v)}" for k, v in values.items() if v is not None]

    def is_tables(v):
        return isinstance(v, (list, tuple)) and len(v) > 0 and all(isinstance(x, dict) for x in v)

    lines = table({k: v for k, v in recipe.items() if not isinstance(v, dict) and not is_tables(v)})
    for name, part in recipe.items():
        if isinstance(part, dict):
            lines += ["", f"[{key(name)}]", *table(part)]
        elif is_tables(part):
            for item in part:
                lines += ["", f"[[{key(name)}]]", *table(item)]
    return "\n".join(lines).strip() + "\n"


def load(source, size=DEFAULT_SIZE):
    """Load a scene from a recipe path, a recipe name, a recipe dict, a video, or a .py file.

    The result carries `source` and `size`, from which a render can load it again in other processes.
    """
    size = tuple(int(v) for v in size)
    if isinstance(source, dict):
        recipe, origin = _resolve(source, Path.cwd()), source
    else:
        path = find(source).resolve()
        origin = str(path)
        if path.suffix == ".py":
            scene = load_python(path, size)
            scene.source, scene.size = origin, size
            return scene
        if path.suffix.lower() in VIDEO_TYPES:
            recipe = {"name": slug(path.stem), "art": {"file": str(path)}}
        elif path.suffix.lower() == ".toml":
            recipe = read_recipe(path)
        elif path.suffix.lower() in IMAGE_TYPES:
            raise GlyphflightError(f"{path.name} is a picture, not a recipe. Try: glyphflight make {path.name}")
        else:
            raise GlyphflightError(f"Do not know what to do with {path.name}. Give a .toml, .py or video file.")

    art = recipe["art"]
    if art.get("file") and Path(art["file"]).suffix.lower() in VIDEO_TYPES:
        scene = VideoScene(recipe, size)
    else:
        from .animate import ArtScene

        scene = ArtScene(recipe, size)
    scene.source, scene.size = origin, size
    return scene


# ---------------------------------------------------------------- footage


class VideoScene:
    """Footage as a scene. The recipe's [motion] takes seconds, fps, start and fade (seconds)."""

    def __init__(self, recipe, size=DEFAULT_SIZE):
        from . import video

        art, motion = recipe["art"], recipe.get("motion", {})
        self.name = recipe.get("name") or slug(Path(art["file"]).stem)
        self.credit = art.get("credit", "")
        self.look = Look.from_dict(recipe.get("look", {}))
        self.fps = check_motion(motion)
        start = float(motion.get("start", 0))
        info = video.probe(art["file"])
        available = info["seconds"] - start
        fade = min(float(motion.get("fade", 2.0)), available / 4)
        cycle = FORGET / self.fps
        longest = int((available - fade) / cycle + 1e-6) * cycle
        if longest <= 0:
            raise GlyphflightError(f"The clip is too short: {available:.1f} s, and a loop needs {cycle + fade:.1f} s.")
        self.loop = min(tidy_loop(float(motion.get("seconds", min(longest, 60))), self.fps), longest)
        width, height = size
        fill = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height}"
        readers = [video.Clip(art["file"], f"fps={self.fps},{fill}", self.fps, start, width, height) for _ in range(2)]
        self._frame = video.looped(*readers, frame_count(self), max(1, round(fade * self.fps)))

    def frame(self, n):
        return self._frame(n)


# ---------------------------------------------------------------- scenes written in Python


class PythonScene:
    """Wraps a prototype-style module with `S` (settings) and `frame(n)`."""

    def __init__(self, module, folder):
        settings = module.S
        self.name, self.loop, self.fps = settings.name, settings.loop, settings.fps
        self.look = settings.look
        self.credit = getattr(module, "CREDIT", "")
        self.module, self.folder = module, folder

    def frame(self, n):
        with _inside(self.folder):
            return self.module.frame(n)

    @property
    def over(self):
        """Letters the scene wants to place itself, or None."""
        from . import compat

        return compat.OVER[0]


@contextlib.contextmanager
def _inside(folder):
    """Scenes open their files relative to their own folder."""
    before = os.getcwd()
    os.chdir(folder)
    try:
        yield
    finally:
        os.chdir(before)


def load_python(path, size=DEFAULT_SIZE):
    """RUNS the file. It may define `make(size)`, a ready `scene`, or `S` and `frame(n)`."""
    from . import compat

    path = Path(path).resolve()
    compat.prepare()
    spec = importlib.util.spec_from_file_location("glyphflight_scene_" + slug(path.stem).replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        with _inside(path.parent):
            spec.loader.exec_module(module)
            if hasattr(module, "make"):
                return module.make(size)
    finally:
        sys.path.remove(str(path.parent))
    if hasattr(module, "scene"):
        return module.scene
    if hasattr(module, "S") and hasattr(module, "frame"):
        return PythonScene(module, path.parent)
    raise GlyphflightError(f"{path.name} is not a scene: it needs `make(size)`, `scene`, or `S` and `frame(n)`.")
