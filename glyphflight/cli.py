"""The `glyphflight` command."""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

from . import __version__
from .engine import GlyphflightError

TRIES = 4  # pictures tried before giving up
QUICK_SECONDS = 15
TRUST = "A .py scene is a program: rendering it runs its code. Only use scene files you trust."


def home() -> Path:
    """Where wallpapers are made: one folder each. $GLYPHFLIGHT_HOME overrides it."""
    return Path(os.environ.get("GLYPHFLIGHT_HOME") or Path.home() / "Glyphflight")


# ---------------------------------------------------------------- talking


def say(text=""):
    print(text, flush=True)


def clock(seconds) -> str:
    seconds = int(round(seconds))
    if seconds >= 3600:
        return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


class Bar:
    """A progress line in a terminal, or a line now and then in a log file."""

    def __init__(self):
        self.live, self.last, self.ended = sys.stdout.isatty(), 0.0, False

    def __call__(self, done, total, left):
        ended = done >= total
        if ended and self.ended:
            return
        self.ended = ended
        if not self.live and not ended and time.monotonic() - self.last < 15:
            return
        self.last = time.monotonic()
        share = done / total
        left_text = f"about {clock(left)} left" if left is not None and not ended else ("putting it together" if ended else "starting")
        text = f"{share:5.0%}  {done}/{total} frames  {left_text}"
        if self.live:
            bar = "#" * int(share * 24)
            print(f"\r[{bar:<24}] {text:<50}", end="\n" if ended else "", flush=True)
        else:
            say(text)


# ---------------------------------------------------------------- pieces shared by commands


def _settings(args):
    """Font and cell from the command line."""
    cell = None
    if args.cell:
        try:
            parts = [int(v) for v in args.cell.lower().split("x")]
            if len(parts) > 2 or not all(3 <= v <= 64 for v in parts):
                raise ValueError
            cell = (parts[0], parts[1] if len(parts) > 1 else parts[0] * 2)
        except ValueError:
            raise GlyphflightError(f"'{args.cell}' is not a letter size. Write for example 6x12.") from None
    return {"font": str(Path(args.font).expanduser().resolve()) if args.font else None, "cell": cell}


def _size(args):
    from .screen import parse_size

    return parse_size(args.size)


def _load(args, source=None):
    """Load a scene with the size and length asked for on the command line."""
    from . import scene as scenes

    source = args.scene if source is None else source
    seconds = getattr(args, "seconds", None) or (QUICK_SECONDS if getattr(args, "quick", False) else None)
    if seconds and not isinstance(source, dict):
        path = scenes.find(source)
        if path.suffix.lower() == ".toml":
            source = scenes.read_recipe(path)
        elif path.suffix.lower() in scenes.VIDEO_TYPES:
            source = {"name": scenes.slug(path.stem), "art": {"file": str(path.resolve())}}
        else:
            raise GlyphflightError("--seconds works with recipes and videos. A .py scene sets its own length.")
    if seconds:
        motion = source.setdefault("motion", {})
        motion["seconds"] = scenes.tidy_loop(seconds, int(motion.get("fps", 30)))
        if abs(motion["seconds"] - seconds) > 0.01:
            say(f"Loop length set to {motion['seconds']:g} s so that it joins up.")
    if not isinstance(source, dict) and scenes.find(source).suffix == ".py":
        say("Note: running a Python scene.")
    return scenes.load(source, _size(args))


def _render(scene, out, args, title=None):
    from .render import check, default_jobs, estimate, frame_count, render

    jobs = max(1, args.jobs or default_jobs())
    say(f"Rendering {scene.loop:g} s at {scene.size[0]}x{scene.size[1]} ({frame_count(scene)} frames, {jobs} at once).")
    guess = estimate(scene, jobs, frame_count(scene), **_settings(args))
    hint = "" if args.quick or guess < 180 else f" For a {QUICK_SECONDS}-second version first, add --quick."
    say(f"This will take roughly {clock(guess)}.{hint}")
    say("You can stop with Ctrl+C and run the same command again to continue.")
    start = time.monotonic()
    render(scene, out, args.parts, jobs, Bar(), preset="veryfast" if args.quick else "faster", **_settings(args))
    report = check(out, frame_count(scene))
    say(str(report))
    if not report.ok:
        raise GlyphflightError(f"The video was made but did not pass its checks: {out}")
    size = out.stat().st_size / 1e6
    say(f"Done in {clock(time.monotonic() - start)}: {out} ({size:.0f} MB)")
    note = out.with_suffix(".credit.txt")
    if not scene.credit:
        note.unlink(missing_ok=True)  # it would credit somebody for a video that is no longer there
    else:
        note.write_text(f"{title or scene.name}\n{scene.credit}\n", encoding="utf-8")


def _install(mp4, title, credit, activate=True):
    from .install import install

    done = install(mp4, title, credit, activate=activate)
    say(done.message)


# ---------------------------------------------------------------- commands


def cmd_make(args):
    from . import scene as scenes

    what = " ".join(args.what).strip()
    if not what:
        raise GlyphflightError('Say what you want to see, for example: glyphflight "a dragon in a storm"')
    path = Path(what).expanduser()
    try:
        kind = path.suffix.lower() if path.is_file() else ""
        ours = path.is_dir() and (path / "recipe.toml").exists()
    except (OSError, ValueError):  # far too long, or with characters no file can have
        kind, ours = "", False
    chosen = [f"--{name}" for name in ("mood", "pick", "title") if getattr(args, name)]
    if ours and (chosen or args.fresh) and not re.search(r"[/\\]", what):
        ours = False  # `make cat --fresh` means the animal, not the folder made for it earlier
    if kind == ".py":
        raise GlyphflightError(f"To render a Python scene use: glyphflight render {what}")
    if kind == ".toml" or ours:
        if chosen:
            raise GlyphflightError(f"{' and '.join(chosen)} cannot be combined with a recipe. Change it inside {path.name} instead.")
        recipe = scenes.read_recipe(scenes.find(path))
        source = scenes.find(path).resolve()
        folder = _claim(recipe["name"], source, args)
        return _finish(_studied(recipe, folder, args), folder, args)
    if not kind and path.suffix.lower() in scenes.IMAGE_TYPES | scenes.VIDEO_TYPES | {".toml", ".py"}:
        raise GlyphflightError(f"There is no file {path}. Check the name, or drag the file into this window to get its path.")
    if kind and kind not in scenes.IMAGE_TYPES | scenes.VIDEO_TYPES:
        kinds = " ".join(sorted(t[1:] for t in scenes.IMAGE_TYPES | scenes.VIDEO_TYPES))
        raise GlyphflightError(f"Cannot use {path.name}. Give a picture or video ({kinds}), a recipe, or some words to search for.")

    from .animate import check_moods

    check_moods(args.mood)
    if kind and args.pick:
        raise GlyphflightError("--pick chooses between search results. It has no use with your own file.")
    if kind in scenes.VIDEO_TYPES and args.mood:
        raise GlyphflightError("--mood adds weather to pictures. A video already moves by itself.")
    request = {"what": str(path.resolve()) if kind else what, "pick": args.pick or 1, "mood": args.mood}
    folder, again = _folder_for(scenes.slug(path.stem if kind else what), request, args)
    if again:
        say(f"Using the recipe made earlier: {folder / 'recipe.toml'}  (add --fresh to start over)")
        return _finish(_studied(scenes.read_recipe(folder / "recipe.toml"), folder, args), folder, args)

    _ready(folder, args)
    title = args.title or path.stem.replace("_", " ").replace("-", " ")
    if kind in scenes.VIDEO_TYPES:
        recipe = {"name": folder.name, "art": {"file": str(path.resolve()), "title": title}}
        scene = _studied(recipe, folder, args)
    elif kind:
        recipe = _recipe(path, {"title": title, "file": str(path.resolve())}, args.mood, folder.name)
        scene = _studied(recipe, folder, args)
    else:
        recipe, scene = _from_words(what, folder, args)
    if (folder / "recipe.toml").exists():  # --fresh: keep what may have been edited by hand
        old = next(p for n in range(1, 10000) if not (p := folder / f"recipe.old{'' if n == 1 else f'-{n}'}.toml").exists())
        os.replace(folder / "recipe.toml", old)
        say(f"The earlier recipe is now {old}")
    saved = scenes.write_recipe(recipe, folder / "recipe.toml")
    (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
    say(f"Recipe: {saved}  (edit it to change the look and the motion)")
    return _finish(scene, folder, args)


def _claim(name, source, args):
    """A folder for the results of somebody's recipe: the one it had before, or one that nothing else uses."""
    if source.name == "recipe.toml" and (source.parent / "request.json").exists() and not args.out:
        return source.parent  # made here earlier: its video belongs beside it
    request = {"recipe": str(source)}
    folder, _again = _folder_for(name, request, args)
    _ready(folder, args)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "recipe.toml").exists():
        (folder / "request.json").write_text(json.dumps(request), encoding="utf-8")
    return folder


def _taken(folder) -> bool:
    return any((folder / name).exists() for name in ("recipe.toml", "request.json", f"{folder.name}.mp4", f"{folder.name}-quick.mp4"))


def _folder_for(name, request, args):
    """The folder of this request, and whether its recipe is already there. Never reuses another's folder."""
    base = Path(args.out).expanduser().resolve() if args.out else home() / name
    for number in range(1, 1000):
        folder = base if number == 1 or args.out else base.with_name(f"{name}-{number}")
        try:
            same = json.loads((folder / "request.json").read_text(encoding="utf-8")) == request
        except (OSError, ValueError):
            same = False
        if same:
            return folder, (folder / "recipe.toml").exists() and not getattr(args, "fresh", False)
        if args.out and _taken(folder) and not getattr(args, "fresh", False):
            raise GlyphflightError(f"{folder} already holds something else. Choose another --out folder, or add --fresh to replace it.")
        if args.out or not _taken(folder):
            return folder, False
    raise GlyphflightError(f"There are too many folders called {name}. Delete some of them in {home()}.")


def _ready(folder, args):
    """Find out about a wrong option or an unwritable folder now, not after searching and downloading."""
    from .engine import Lettering

    settings = _settings(args)
    Lettering(_size(args), settings["cell"], settings["font"])
    _writable(folder)


def _writable(folder):
    """Raise unless files can be made in `folder`, which need not exist yet. Leaves nothing behind."""
    import tempfile

    near = folder
    while not near.exists() and near != near.parent:
        near = near.parent
    try:
        with tempfile.TemporaryFile(dir=near):
            pass
    except OSError as error:
        raise GlyphflightError(f"Cannot write in {folder}: {error.strerror or error}. Choose another folder with --out.") from error


def _recipe(file, art, mood, name, hints=None) -> dict:
    """Study a picture and write a recipe for it."""
    from . import scene as scenes
    from .animate import read_picture, suggest

    recipe = suggest(read_picture({"file": str(file)}), {**art, **(hints or {})}, mood=mood)
    recipe["name"] = name
    recipe["art"] = {**{k: v for k, v in recipe.get("art", {}).items() if v}, **{k: v for k, v in art.items() if v}}
    return scenes.settle(recipe)


def _own_colours(recipe):
    """A well-known painting is known by its colours too: keep them, and let the mood only tint the weather."""
    if recipe["art"].get("ground") == "dark":
        recipe["look"].update(palette="natural", own_colour=1.0, ground_light=max(0.85, recipe["look"]["ground_light"]))


def _studied(recipe, folder, args):
    """Load the scene and save one picture of it, which also proves that the recipe works."""
    from .render import sheet, still

    scene = _load(args, copy.deepcopy(recipe))
    say("Drawing a first look...")
    if args.preview:
        moments = [scene.loop * share for share in (0.05, 0.3, 0.55, 0.8)]
        picture = sheet(scene, moments, folder / "preview.png", **_settings(args))
    else:
        picture = still(scene, scene.loop * 0.3, folder / "still.png", **_settings(args))
    say(f"First look: {picture}")
    return scene


def _from_words(words, folder, args):
    """Search, take the best picture, and move on to the next one if it turns out to be unusable."""
    from . import find

    prompt = find.parse_prompt(words)
    say(f"Looking for '{prompt.subject}' in free art collections...")
    arts = find.search(words, max(12, args.pick or 0))
    if not arts:
        raise GlyphflightError(_nothing_found(prompt))
    first = args.pick or 1
    if first > len(arts):
        raise GlyphflightError(f"--pick {first}: there are only {len(arts)} results. Choose a lower number.")
    mood = args.mood or list(prompt.moods) or None
    attempts = arts[first - 1 :][: 1 if args.pick else TRIES]
    if not args.pick:  # a wrong picture costs minutes of rendering: better to say so now
        attempts = [art for art in arts if find.shows(art, prompt)][:TRIES]
        if not attempts:
            raise GlyphflightError(
                f"Nothing free was found that really shows '{prompt.subject}'. The nearest is: {_describe(arts[0])}\n"
                f'To use it anyway: glyphflight "{words}" --pick 1. Or use your own picture: glyphflight my-picture.jpg'
            )
    for art in attempts:
        number = arts.index(art) + 1
        say(f"Picture {number} of {len(arts)}: {_describe(art)}")
        try:
            file = find.fetch(art)
            facts = {
                "file": str(file), "url": art.image_url, "title": art.title, "artist": art.artist,
                "year": str(art.year), "license": art.license, "license_url": art.license_url,
                "page": art.page, "credit": art.credit,
            }  # fmt: skip
            recipe = _recipe(file, facts, mood, folder.name, find.hints(art))
            if find.on_shelf(art):
                _own_colours(recipe)
            scene = _studied(recipe, folder, args)
        except Exception as error:  # downloads, odd files, pictures with nothing to work with
            if args.debug:
                raise
            reason = " ".join(str(error).split())[:200] or type(error).__name__
            say(f"That one did not work ({reason})." + ("" if art is attempts[-1] else " Trying the next."))
            continue
        if len(arts) > 1:
            say(f"For another picture: --pick 1 to {len(arts)}. To see them all: glyphflight search \"{words}\" --sheet results.jpg")
        return recipe, scene
    if offline := _offline():
        raise GlyphflightError(offline)
    raise GlyphflightError(
        f"None of the pictures for '{prompt.subject}' could be used. Try again in a minute, use other words, "
        "or give your own picture: glyphflight my-picture.jpg"
    )


def _offline() -> str:
    """What to say when no collection answered at all, else nothing."""
    from . import find

    notes = [note for note in find.notes() if note]
    if len(notes) < 5 or not all("skipped" in note for note in notes):
        return ""
    return "None of the art collections could be reached. Is this computer online?\n" + "\n".join(notes)


def _nothing_found(prompt) -> str:
    from . import find

    notes = [note for note in find.notes() if note]
    if offline := _offline():
        return offline
    if not re.search(r"[a-z]{2}", prompt.subject.lower()):
        return "The collections are searched in English. Use a word or two, for example: glyphflight dragon"
    skip = {"with", "from", "over", "under", "into", "that", "this", "very", "the", "and"}
    near = [w for w in re.findall(r"\w+", prompt.subject.lower()) if len(w) > 2 and w not in skip]
    near = [w for w in dict.fromkeys(near) if w != prompt.subject.lower()][:3] or ["dragon", "stormy sea", "volcano"]
    options = ", ".join(f'glyphflight "{w}"' for w in near)
    text = f"No free picture of '{prompt.subject}' was found. Try: {options}. Or use your own: glyphflight my-picture.jpg"
    return text + ("\n" + "\n".join(notes) if notes else "")


def _describe(art) -> str:
    by = ", ".join(str(v) for v in (art.artist, art.year) if v)
    size = f"{art.width}x{art.height}" if art.width else "size unknown"
    return f"{art.title[:70]}" + (f" ({by})" if by else "") + f"  [{art.license}, {art.source}, {size}]"


def _finish(scene, folder, args):
    from . import render as rendering

    art = getattr(scene, "recipe", {}).get("art", {})
    title = args.title or art.get("title") or scene.name
    if args.preview:
        clip = folder / "preview.mp4"
        start = scene.loop * 0.3
        span = (start, min(start + 6, scene.loop))
        rendering.render(scene, clip, None, args.jobs, Bar(), span=span, preset="veryfast", **_settings(args))
        say(f"A few seconds of it moving: {clip}")
        say("Happy with it? Run the same command without --preview.")
        return
    out = folder / f"{folder.name}{'-quick' if args.quick else ''}.mp4"
    _render(scene, out, args, title)
    if args.install or _agrees("Use it as your wallpaper now?"):
        _install(out, title, scene.credit)
    else:
        say(f'To use it as wallpaper later: glyphflight install "{out}"')


def _agrees(question) -> bool:
    """Ask, but only when somebody is there to answer."""
    if not (sys.stdin and sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def cmd_search(args):
    from . import find

    words = " ".join(args.words)
    arts = find.search(words, args.number)
    if not arts:
        raise GlyphflightError(_nothing_found(find.parse_prompt(words)))
    for number, art in enumerate(arts, 1):
        say(f"{number:3d}. {_describe(art)}\n     {art.page}")
    if args.sheet:
        find.contact_sheet(arts, args.sheet)
        say(f"Pictures: {args.sheet}")
    say(f'\nMake one: glyphflight make "{words}" --pick 1')


def cmd_still(args):
    from .render import still

    scene = _load(args)
    for second in args.second or [scene.loop * 0.3]:
        out = Path(args.out) if args.out and len(args.second or [0]) == 1 else Path(f"{scene.name}_{second:g}.png")
        raw = out.with_name(f"{out.stem}_raw.png") if args.raw else None
        say(str(still(scene, second, out, raw=raw, **_settings(args))))


def cmd_render(args):
    from . import scene as scenes

    scene = _load(args)
    if args.out:
        out = Path(args.out).expanduser()
    else:
        folder = _claim(scene.name, scenes.find(args.scene).resolve(), args)
        out = folder / f"{folder.name}.mp4"
    _render(scene, out, args)
    if args.install:
        _install(out, scene.name, scene.credit)


def cmd_install(args):
    mp4 = Path(args.video).expanduser()
    credit, title = args.credit, args.title
    note = mp4.with_suffix(".credit.txt")
    if note.exists():
        lines = note.read_text(encoding="utf-8").splitlines()
        title, credit = title or lines[0], credit or " ".join(lines[1:])
    _install(mp4, title or mp4.stem.replace("-", " ").capitalize(), credit or "", not args.no_show)


def cmd_uninstall(args):
    from .install import uninstall

    for path in uninstall(args.title):
        say(f"Removed {path}")


def cmd_list(args):
    from .install import installed
    from .scene import recipe_folders

    seen = {}
    for folder in dict.fromkeys([home(), *recipe_folders()]):
        for path in sorted([*folder.glob("*/recipe.toml"), *folder.glob("*.toml")]) if folder.is_dir() else []:
            if path.name != "pyproject.toml":
                seen.setdefault(path.parent.name if path.name == "recipe.toml" else path.stem, path)
    say("Recipes (glyphflight render NAME):")
    for name, path in seen.items():
        ready = "  rendered" if (path.parent / f"{name}.mp4").exists() or (home() / name / f"{name}.mp4").exists() else ""
        say(f"  {name:<32} {path}{ready}")
    if not seen:
        say('  none yet. Try: glyphflight make "dragon"')
    say("Installed wallpapers:")
    names = [json.loads((p / "LivelyInfo.json").read_text(encoding="utf-8"))["Title"] if p.is_dir() else p.stem for p in installed()]
    say("\n".join(f"  {name}" for name in names) or "  none")


def cmd_check(args):
    from . import scene as scenes
    from .render import check

    path = scenes.find(args.what)
    report = check(path) if path.suffix.lower() in scenes.VIDEO_TYPES else check(scenes.load(path, _size(args)))
    say(str(report))
    return 0 if report.ok else 1


def cmd_doctor(args):
    """Every line says what was found and, if something is wrong, what to do about it."""
    import subprocess

    good = True

    def line(ok, name, text):
        nonlocal good
        good &= ok is not False
        say(f"{'ok  ' if ok else 'note' if ok is None else 'FAIL'}  {name:<10} {text}")

    line(True, "version", f"glyphflight {__version__}, Python {platform.python_version()}, {platform.system()} {platform.release()}")
    try:
        import numpy as np

        from .engine import Lettering, gpu

        info = gpu().info
        renderer = info["GL_RENDERER"]
        slow = any(word in renderer.lower() for word in ("llvmpipe", "softpipe", "swiftshader", "gdi generic"))
        line(None if slow else True, "graphics", f"{renderer}, OpenGL {info['GL_VERSION']}" + (" (no graphics card in use: this will be slow)" if slow else ""))
        letters = Lettering((1920, 1200))
        picture = np.random.default_rng(1).random((1200, 1920, 3), np.float32)
        letters.draw(picture, 0)
        start = time.perf_counter()
        for n in range(1, 4):
            letters.draw(picture, n)
        line(True, "speed", f"{(time.perf_counter() - start) / 3:.2f} s per frame of letters at 1920x1200, before encoding")
    except Exception as error:
        line(False, "graphics", str(error))
    try:
        from . import ffmpeg

        path = ffmpeg.find()
        out = subprocess.run([path, "-hide_banner", "-encoders"], capture_output=True, **ffmpeg.QUIET).stdout
        if b"libx264" in out:
            line(True, "ffmpeg", path)
        else:
            line(False, "ffmpeg", f"{path} cannot write H.264 (libx264). Install a full build from https://ffmpeg.org")
    except Exception as error:
        line(False, "ffmpeg", str(error))
    from .install import LIVELY_PAGE, find_host
    from .screen import detect

    size = detect()
    line(True if size else None, "screen", f"{size[0]}x{size[1]}" if size else "size unknown; 1920x1080 is used unless you give --size")
    host = find_host()
    if host:
        line(True, "wallpaper", f"{host.name}, library {host.library}, program {host.command}" if host.library else f"{host.name} ({host.command})")
    else:
        hint = f"Install Lively Wallpaper: {LIVELY_PAGE}" if sys.platform == "win32" else "`glyphflight install` will explain the options."
        line(None, "wallpaper", f"no wallpaper program found. {hint}")
    try:
        _writable(home())
        line(True, "folder", str(home()))
    except GlyphflightError as error:
        line(False, "folder", str(error))
    return 0 if good else 1


# ---------------------------------------------------------------- the command line


def _counting(text) -> int:
    if not re.fullmatch(r"0*[1-9]\d{0,5}", text):
        raise argparse.ArgumentTypeError(f"'{text}' should be a whole number from 1 up")
    return int(text)


def _length(text) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not 2 <= value <= 3600:
        raise argparse.ArgumentTypeError(f"'{text}' should be a number of seconds from 2 to 3600")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="glyphflight",
        usage='glyphflight "what you want to see"  |  glyphflight COMMAND ...',
        description="Turn public-domain art, photos and footage into living ASCII wallpapers.",
        epilog=f'Start here: glyphflight "a dragon in a storm at night"  {TRUST}',
    )
    parser.add_argument("--version", action="version", version=f"glyphflight {__version__}")
    parser.add_argument("--debug", action="store_true", help="show the full error when something goes wrong")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    look = argparse.ArgumentParser(add_help=False)
    look.add_argument("--size", default="screen", help="1920x1080, 1440p, 4k ... (default: your screen)")
    look.add_argument("--font", help="a fixed-width .ttf or .otf file (default: DejaVu Sans Mono Bold)")
    look.add_argument("--cell", help="letter size in pixels, for example 6x12 (default: fits the screen)")
    work = argparse.ArgumentParser(add_help=False)
    work.add_argument("--jobs", type=_counting, help="parts rendered at the same time; fewer needs less memory")
    work.add_argument("--parts", type=_counting, help="pieces the loop is cut into (default: one per 10 s)")
    work.add_argument("--quick", action="store_true", help=f"a {QUICK_SECONDS}-second loop, encoded fast")
    length = argparse.ArgumentParser(add_help=False)
    length.add_argument("--seconds", type=_length, help="length of the loop")

    make = commands.add_parser("make", parents=[look, work, length], help="make a wallpaper from words, a picture, a video or a recipe")
    make.add_argument("what", nargs="+", help='"dragon", picture.jpg, video.mp4 or recipe.toml')
    make.add_argument("--pick", type=_counting, metavar="N", help="use the Nth search result (default: the best that works)")
    make.add_argument("--mood", help="storm, fire, mist, sea, night, gold ... (default: from your words and the picture)")
    make.add_argument("--fresh", action="store_true", help="ignore a recipe made earlier for the same words")
    make.add_argument("--title", help="title for your own picture or video")
    make.add_argument("--out", help="folder for the results (default: Glyphflight in your home folder)")
    make.add_argument("--preview", action="store_true", help="only a picture and a few seconds of video")
    make.add_argument("--install", action="store_true", help="set it as wallpaper when done")
    make.set_defaults(run=cmd_make)

    search = commands.add_parser("search", help="look for art that is free to use")
    search.add_argument("words", nargs="+")
    search.add_argument("-n", "--number", type=_counting, default=12)
    search.add_argument("--sheet", metavar="FILE", help="save the results as one picture, for example results.jpg")
    search.set_defaults(run=cmd_search)

    still = commands.add_parser("still", parents=[look, length], help="save single moments of a scene as pictures", epilog=TRUST)
    still.add_argument("scene", help="recipe, recipe name, video or .py scene")
    still.add_argument("second", nargs="*", type=float, help="moments, in seconds")
    still.add_argument("--out", help="file name (for a single moment)")
    still.add_argument("--raw", action="store_true", help="also save the picture without letters")
    still.set_defaults(run=cmd_still)

    render = commands.add_parser("render", parents=[look, work, length], help="render a scene to a looping video", epilog=TRUST)
    render.add_argument("scene", help="recipe, recipe name, video or .py scene")
    render.add_argument("--out", help="the .mp4 to write")
    render.add_argument("--install", action="store_true", help="set it as wallpaper when done")
    render.set_defaults(run=cmd_render)

    install = commands.add_parser("install", help="use a finished video as wallpaper")
    install.add_argument("video")
    install.add_argument("--title")
    install.add_argument("--credit")
    install.add_argument("--no-show", action="store_true", help="add it to the library without switching to it")
    install.set_defaults(run=cmd_install)

    uninstall = commands.add_parser("uninstall", help="remove a wallpaper this tool installed")
    uninstall.add_argument("title")
    uninstall.set_defaults(run=cmd_uninstall)

    commands.add_parser("list", help="show recipes and installed wallpapers").set_defaults(run=cmd_list)

    check = commands.add_parser("check", parents=[look], help="check a video or a scene: loop point, frames, errors", epilog=TRUST)
    check.add_argument("what")
    check.set_defaults(run=cmd_check)

    commands.add_parser("doctor", help="check this computer").set_defaults(run=cmd_doctor)
    return parser


COMMANDS = {"make", "search", "still", "render", "install", "uninstall", "list", "check", "doctor"}


def plain_words(argv) -> list[str]:
    """Lets people leave out the command: glyphflight "a dragon in a storm" means `make`."""
    lead = [a for a in argv[:1] if a == "--debug"]
    rest = argv[len(lead) :]
    if not rest or rest[0] in ("-h", "--help", "--version"):
        return argv
    words = [a for a in rest[1:] if not a.startswith("-")]
    phrase = (rest[0] in ("list", "doctor") and words) or (rest[0] == "still" and words[:1] == ["life"])
    if rest[0] in COMMANDS and not phrase:
        return argv
    return [*lead, "make", *rest]


def ask() -> list[str]:
    """`glyphflight` alone asks what to make."""
    if not (sys.stdin and sys.stdin.isatty()):
        return ["--help"]
    try:
        words = input("What do you want to see? ").strip().strip('"')
    except (EOFError, KeyboardInterrupt):
        words = ""
    return ["make", words] if words else ["--help"]


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # titles have accents that old consoles cannot show
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(plain_words(argv or ask()))
    try:
        return args.run(args) or 0
    except KeyboardInterrupt:
        say("\nStopped. Finished parts are kept: run the same command again to continue.")
        return 130
    except GlyphflightError as error:
        if args.debug:
            raise
        print(f"glyphflight: {error}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as error:
        if args.debug:
            raise
        print(f"glyphflight: a part of the program is missing ({error.name}). Reinstall it with pip.", file=sys.stderr)
        return 1
    except Exception as error:
        if args.debug:
            raise
        print(f"glyphflight: {type(error).__name__}: {error}\nRun it again with --debug right after 'glyphflight' for details.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
