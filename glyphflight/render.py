"""Rendering scenes to pictures and to looping video, and checking the result.

A loop is cut into parts of about ten seconds. Several worker processes render parts side by side
and every finished part stays on disk, so a render that was stopped carries on where it left off.
Files get their real name only when they are complete.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import __version__, ffmpeg
from .engine import FORGET, RUN_UP, GlyphflightError, Lettering, Look
from .scene import frame_count, load
from .video import describe

PART_FRAMES = 300


# ---------------------------------------------------------------- drawing frames


def scene_size(scene) -> tuple[int, int]:
    size = getattr(scene, "size", None)
    if size:
        return tuple(size)
    height, width = np.asarray(scene.frame(0)).shape[:2]
    return width, height


def draw(letters: Lettering, scene, n: int, look: Look | None = None):
    """Frame n of the scene in letters."""
    n %= frame_count(scene)
    picture = scene.frame(n)
    return letters.draw(picture, n, look or scene.look, getattr(scene, "over", None))


def follow(letters: Lettering, scene, n: int, look: Look | None = None):
    """Take note of frame n without drawing it."""
    n %= frame_count(scene)
    letters.follow(scene.frame(n), n, look or scene.look)


def warm_up(letters, scene, n, frames=RUN_UP):
    """Bring the letters to the state they would have at frame n had the film run from the start."""
    letters.reset()
    for k in range(n - frames, n):
        follow(letters, scene, k)


def still(scene, sec, out, font=None, cell=None, raw=None) -> Path:
    """Save the moment `sec` seconds into the loop as a picture. raw: also save the picture without letters."""
    letters = Lettering(scene_size(scene), cell, font)
    n = int(round(float(sec) * scene.fps))
    warm_up(letters, scene, n, 2)
    image = draw(letters, scene, n)
    if raw:
        picture = np.asarray(scene.frame(n % frame_count(scene)))[..., :3]
        if picture.dtype != np.uint8:
            picture = (np.clip(picture, 0, 1) * 255).astype(np.uint8)
        _save(picture, raw)
    return _save(image, out)


def sheet(scene, seconds, out, font=None, cell=None) -> Path:
    """Several moments on one picture, at half size, for a quick look."""
    letters = Lettering(scene_size(scene), cell, font)
    images = []
    for sec in seconds:
        n = int(round(sec * scene.fps))
        warm_up(letters, scene, n, 2)
        width, height = letters.size
        images.append(cv2.resize(draw(letters, scene, n), (width // 2, height // 2), interpolation=cv2.INTER_AREA))
    if len(images) % 2:
        images.append(np.zeros_like(images[0]))
    return _save(np.vstack([np.hstack(images[i : i + 2]) for i in range(0, len(images), 2)]), out)


def _save(image, out) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = out.with_name(f"{out.stem}.partial{out.suffix or '.png'}")
    Image.fromarray(np.ascontiguousarray(image)).save(draft)
    os.replace(draft, out)
    return out


# ---------------------------------------------------------------- encoding


def _encoder(path, size, fps, crf, preset, threads):
    width, height = size
    megabits = max(6, round(22 * width * height / (1920 * 1200)))
    command = [ffmpeg.find(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    command += ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"]
    command += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-g", str(fps * 10), "-threads", str(threads)]
    command += ["-maxrate", f"{megabits}M", "-bufsize", f"{megabits * 2}M", "-video_track_timescale", "90000"]
    command += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-f", "mp4", str(path)]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE, **ffmpeg.QUIET)


def _encode_part(letters, scene, look, plan, index, path, warm, report):
    """Render frames of one part into `path`. `warm`: the letters are already in the right state."""
    first, last = plan["bounds"][index]
    if not warm:
        letters.reset()
        for k in range(first - RUN_UP, first):
            follow(letters, scene, k, look)
            report(0, 1)
    draft = path.with_name(path.stem + ".partial.mp4")
    encoder = _encoder(draft, plan["size"], plan["fps"], look.crf, plan["preset"], plan["threads"])
    try:
        for n in range(first, last):
            encoder.stdin.write(draw(letters, scene, n, look).tobytes())
            report(1, 1)
        _, problem = encoder.communicate()
    except (BrokenPipeError, OSError) as error:
        encoder.stdin = None
        _, problem = encoder.communicate()
        raise GlyphflightError(f"ffmpeg stopped: {problem.decode(errors='replace').strip() or error}") from error
    except BaseException:
        encoder.kill()
        encoder.wait()
        raise
    if encoder.returncode:
        raise GlyphflightError(f"ffmpeg failed: {problem.decode(errors='replace').strip()[-600:]}")
    os.replace(draft, path)


def count_frames(path) -> int:
    """Number of video frames in a file, without decoding them."""
    text = ffmpeg.run(["-i", path, "-map", "0:v:0", "-c", "copy", "-progress", "pipe:1", "-f", "null", "-"], "Counting")
    counts = re.findall(rb"^frame=\s*(\d+)", text, re.M)
    return int(counts[-1]) if counts else 0


# ---------------------------------------------------------------- the render


def estimate(scene, jobs, frames, font=None, cell=None) -> float:
    """Seconds a render of `frames` frames will roughly take, from timing a few frames here and now."""
    letters = Lettering(scene_size(scene), cell, font)
    warm_up(letters, scene, 3, 2)
    start = time.perf_counter()
    for n in range(3, 7):
        draw(letters, scene, n)
    each = (time.perf_counter() - start) / 4
    each += 0.06 * letters.size[0] * letters.size[1] / (1920 * 1200)  # encoding
    return each * (frames + RUN_UP * jobs) / (1 + 0.4 * (jobs - 1))  # workers share one graphics card


def default_jobs() -> int:
    return max(1, min(3, (os.cpu_count() or 2) // 2))


def _fingerprint(scene, plan) -> str:
    """Changes whenever finished parts would no longer match."""
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode())
    source = getattr(scene, "source", None)
    files = [source] if isinstance(source, str) else []
    recipe = getattr(scene, "recipe", None)
    if isinstance(recipe, dict):
        digest.update(json.dumps(recipe, sort_keys=True, default=str).encode())
        files.append((recipe.get("art") or {}).get("file"))
    for file in files + [plan["font"]]:
        if file and Path(file).is_file():
            with open(file, "rb") as data:  # in pieces: footage can be larger than memory
                while piece := data.read(1 << 22):
                    digest.update(piece)
    return digest.hexdigest()


def render(
    scene, out, parts=None, jobs=None, progress=None, *,
    font=None, cell=None, span=None, preset="medium", keep_parts=False,
) -> Path:  # fmt: skip
    """Render the whole loop to an mp4 and return its path.

    parts: pieces to cut the loop into. jobs: how many to render at once.
    progress: called as progress(frames_done, frames_total, seconds_left or None).
    span: (from, to) seconds, for a short excerpt instead of the loop.
    Run it again with the same arguments to continue after an interruption. A finished video that
    came from exactly the same scene and settings is left as it is.
    """
    out = Path(out).absolute()
    if out.suffix.lower() != ".mp4":
        raise GlyphflightError(f"The output must be an .mp4 file, not {out.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    total = frame_count(scene)
    if not span and total % FORGET:
        better = max(1, round(total / FORGET)) * FORGET / scene.fps
        raise GlyphflightError(
            f"A loop must be a multiple of {FORGET / scene.fps:g} s at {scene.fps} fps to join up. Try {better:g} s."
        )
    first, last = (0, total) if not span else (int(round(span[0] * scene.fps)), int(round(span[1] * scene.fps)))
    if last <= first:
        raise GlyphflightError("Nothing to render: the excerpt is empty.")
    parts = max(1, min(last - first, int(parts or math.ceil((last - first) / PART_FRAMES))))
    edges = [first + (last - first) * i // parts for i in range(parts + 1)]
    source = getattr(scene, "source", None)
    jobs = min(max(1, int(jobs or default_jobs())), parts) if source is not None else 1

    plan = {
        "version": __version__, "source": source, "name": scene.name, "size": list(scene_size(scene)),
        "fps": scene.fps, "frames": total, "look": scene.look.to_dict(), "font": str(font) if font else None,
        "cell": list(cell) if cell else None, "preset": preset, "threads": 2, "bounds": list(zip(edges[:-1], edges[1:])),
    }  # fmt: skip
    plan["key"] = _fingerprint(scene, plan)

    if _finished_key(out) == plan["key"]:
        if progress:
            progress(last - first, last - first, 0.0)
        return out  # this very video is already there

    folder = out.with_name(out.stem + ".parts")
    folder.mkdir(exist_ok=True)
    with _only_one(folder):
        _render_parts(scene, out, folder, plan, parts, jobs, last - first, font, cell, progress)
        if not keep_parts:
            _clear(folder)
    if not keep_parts:
        with _ignore_os_errors():
            (folder / "lock").unlink()
        with _ignore_os_errors():
            folder.rmdir()
    if progress:
        progress(last - first, last - first, 0.0)
    return out


@contextlib.contextmanager
def _only_one(folder):
    """Two renders of the same video at once would spoil each other's parts."""
    with open(folder / "lock", "a+b") as file:
        try:
            if sys.platform == "win32":
                import msvcrt

                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise GlyphflightError(f"This video is already being rendered by another glyphflight ({folder}).") from None
        yield


def _render_parts(scene, out, folder, plan, parts, jobs, frames, font, cell, progress):
    plan_file = folder / "plan.json"
    if _read_key(plan_file) != plan["key"]:
        _clear(folder)
        plan_file.write_text(json.dumps(plan, default=str), encoding="utf-8")
    names = [folder / f"part-{i:03d}.mp4" for i in range(parts)]
    todo = [i for i, name in enumerate(names) if not name.exists()]

    lengths = [b - a for a, b in plan["bounds"]]
    meter = _Meter(sum(lengths), sum(lengths) - sum(lengths[i] for i in todo), RUN_UP * min(jobs, len(todo)), progress)
    if todo and jobs == 1:
        letters, before = Lettering(plan["size"], cell, font), None
        for i in todo:
            _encode_part(letters, scene, scene.look, plan, i, names[i], before == i - 1, meter.frame)
            before = i
    elif todo:
        _run_workers(folder, plan, todo, jobs, meter)
    _join(names, out, frames, scene, plan["key"])


class _ignore_os_errors:
    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        return kind is not None and issubclass(kind, OSError)


def _read_key(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("key")
    except (OSError, ValueError):
        return None


def _clear(folder):
    """Remove only the files a render puts there."""
    for pattern in ("part-*.mp4", "plan.json", "parts.txt", "worker-*.log"):
        for file in folder.glob(pattern):
            with _ignore_os_errors():
                file.unlink()


def _finished_key(path):
    """The fingerprint a finished video carries in its comment, or None."""
    if not path.is_file():
        return None
    match = re.search(r"glyphflight:([0-9a-f]{64})", describe(path))
    return match and match[1]


def _join(names, out, frames, scene, key):
    listing = names[0].parent / "parts.txt"
    listing.write_text("".join(f"file '{name.name}'\n" for name in names), encoding="utf-8")
    draft = out.with_name(out.stem + ".partial.mp4")
    notes = ["-metadata", f"title={scene.name}", "-metadata", f"copyright={scene.credit}"]
    notes += ["-metadata", f"comment=glyphflight:{key}"]
    ffmpeg.run(["-y", "-f", "concat", "-i", listing, "-c", "copy", *notes, "-movflags", "+faststart", draft], "Joining parts")
    found = count_frames(draft)
    if found != frames:
        draft.unlink()
        raise GlyphflightError(f"The joined video has {found} frames instead of {frames}. Delete {listing.parent} and retry.")
    try:
        os.replace(draft, out)
    except PermissionError as error:
        raise GlyphflightError(f"{out} is in use (is it playing as your wallpaper?). The new video is {draft}.") from error


class _Meter:
    """Counts frames and estimates the time left. Run-up frames are work too, though nobody sees them."""

    def __init__(self, total, done, run_up, callback):
        self.total, self.done, self.callback = total, done, callback
        self.work, self.worked = total - done + run_up, 0
        self.start, self.last = time.monotonic(), 0.0
        self.show()

    def frame(self, count=1, work=1):
        self.done += count
        self.worked += work
        self.show()

    def show(self, force=False):
        now = time.monotonic()
        if not self.callback or (not force and now - self.last < 0.5):
            return
        self.last = now
        ahead = max(self.work - self.worked, self.total - self.done)
        left = (now - self.start) / self.worked * ahead if self.worked > 20 else None
        self.callback(self.done, self.total, left)



# ---------------------------------------------------------------- worker processes


def _run_workers(folder, plan, todo, jobs, meter):
    """Hand out parts. Each worker walks through neighbouring parts, which saves it the run-up."""
    jobs = min(jobs, len(todo))
    lanes = [collections.deque(todo[len(todo) * i // jobs : len(todo) * (i + 1) // jobs]) for i in range(jobs)]
    events: queue.Queue = queue.Queue()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(Path(__file__).parents[1]), os.environ.get("PYTHONPATH")])))
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    options = dict(ffmpeg.QUIET)
    # Normal priority on purpose: Windows hardly runs a below-normal process at all while anything else is busy.
    workers, logs = [], []

    def listen(index, stream):
        for line in stream:
            if line.startswith("@"):  # anything else is chatter from drivers or from the scene
                events.put((index, json.loads(line[1:])))
        events.put((index, {"gone": True}))

    def next_part(index):
        if lanes[index]:
            return lanes[index].popleft()
        longest = max(lanes, key=len)
        return longest.pop() if longest else None

    def assign(index):
        part = next_part(index)
        text = "" if part is None else f"{part}\n"
        try:
            if text:
                workers[index].stdin.write(text)
                workers[index].stdin.flush()
            else:
                workers[index].stdin.close()
        except OSError:
            pass  # the worker has died; its "gone" event says so
        return part

    try:
        for index in range(jobs):
            log = open(folder / f"worker-{index}.log", "w", encoding="utf-8", errors="replace")
            logs.append(log)
            worker = subprocess.Popen(
                [sys.executable, "-m", "glyphflight.render", str(folder)], env=env, text=True, encoding="utf-8",
                errors="replace", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, **options,
            )  # fmt: skip
            workers.append(worker)
            threading.Thread(target=listen, args=(index, worker.stdout), daemon=True).start()
        busy = {index: assign(index) for index in range(jobs)}
        while any(part is not None for part in busy.values()):
            try:
                index, event = events.get(timeout=1)
            except queue.Empty:
                meter.show()
                continue
            if "frames" in event:
                meter.frame(event["frames"], event["work"])
            elif "finished" in event:
                busy[index] = assign(index)
            elif "error" in event:
                raise GlyphflightError(event["error"])
            elif event.get("gone") and busy[index] is not None:
                logs[index].flush()
                tail = (folder / f"worker-{index}.log").read_text(encoding="utf-8", errors="replace").strip()[-800:]
                raise GlyphflightError(f"A render process stopped unexpectedly (out of memory? try --jobs 1).\n{tail}")
        for worker in workers:
            worker.wait(timeout=30)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        for log in logs:
            log.close()


def _worker(folder):
    """Render the parts whose numbers arrive on stdin. Reports on stdout, one '@' + JSON per line."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent decides what Ctrl+C means
    if hasattr(os, "nice"):
        os.nice(5)
    cv2.setNumThreads(2)

    def say(**event):
        print("@" + json.dumps(event), flush=True)

    try:
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        scene = load(plan["source"], plan["size"])
        if frame_count(scene) != plan["frames"] or scene.fps != plan["fps"]:
            # The caller changed the loop after loading.
            scene.loop, scene.fps = plan["frames"] / plan["fps"], plan["fps"]
        look = Look.from_dict(plan["look"])
        letters = Lettering(plan["size"], plan["cell"], plan["font"])
        before, pending = None, [0, 0, time.monotonic()]

        def report(count, work):
            pending[0] += count
            pending[1] += work
            if time.monotonic() - pending[2] > 0.5:
                flush()

        def flush():
            say(frames=pending[0], work=pending[1])
            pending[:] = [0, 0, time.monotonic()]

        for line in sys.stdin:
            part = int(line)
            _encode_part(letters, scene, look, plan, part, folder / f"part-{part:03d}.mp4", before == part - 1, report)
            before = part
            flush()
            say(finished=part)
    except (GlyphflightError, MemoryError) as error:
        say(error=str(error) or "Out of memory. Try --jobs 1.")
        return 1
    return 0


# ---------------------------------------------------------------- checking


@dataclasses.dataclass
class Report:
    ok: bool
    lines: list
    values: dict

    def __str__(self):
        return "\n".join(self.lines)


def check(what, frames=None) -> Report:
    """Check a finished video (path) or a scene. frames: how many the video should have."""
    if hasattr(what, "frame"):
        return _check_scene(what)
    return _check_video(Path(what), frames)


def _verdict(tests, values) -> Report:
    lines = [f"{'ok  ' if good else 'FAIL'}  {text}" for good, text in tests]
    return Report(all(good for good, _ in tests), lines, values)


def _seam(loop, before, after):
    """The step over the loop point should look like its neighbours."""
    usual = max(before + after)
    return loop <= usual * 1.6 + 0.35, usual


def _check_video(path, frames):
    from .video import probe

    if not path.exists():
        raise GlyphflightError(f"There is no file {path}")
    info = probe(path)
    width, height = 240, 2 * max(1, round(120 * info["height"] / info["width"]))
    with tempfile.TemporaryFile() as problems:
        command = [ffmpeg.find(), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0"]
        command += ["-vf", f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=problems, stdin=subprocess.DEVNULL, **ffmpeg.QUIET
        )
        steps, light, first, previous = [], [], None, None
        while len(data := process.stdout.read(width * height)) == width * height:
            image = np.frombuffer(data, np.uint8).astype(np.float32)
            light.append(float(image.mean()))
            if previous is None:
                first = image
            else:
                steps.append(float(np.abs(image - previous).mean()))
            previous = image
        code = process.wait()
        problems.seek(0)
        errors = problems.read().decode(errors="replace").strip()
    count = len(light)
    if count < 10:
        return _verdict([(False, f"only {count} frames could be read. {errors[-300:]}")], {"frames": count})
    declared = count_frames(path)
    loop = float(np.abs(first - previous).mean())
    seam_ok, usual = _seam(loop, steps[-5:], steps[:5])
    # The loop point is also a key frame, and those always differ a little more from their neighbour.
    seam_ok = seam_ok or loop <= 1.15 * float(np.percentile(steps, 99.4))
    worst = int(np.argmax(steps))
    values = {
        "frames": count, "fps": info["fps"], "width": info["width"], "height": info["height"], "loop_step": loop,
        "usual_step": usual, "median_step": float(np.median(steps)), "largest_step": steps[worst],
        "largest_step_at": (worst + 1) / info["fps"], "brightness": (min(light), max(light)),
    }  # fmt: skip
    want = frames or declared
    tests = [
        (code == 0 and not errors, "decodes without errors" if not errors else f"decode errors: {errors[:300]}"),
        (count == want, f"{count} frames, {count / info['fps']:.1f} s, {info['width']}x{info['height']}"
         + ("" if count == want else f" (expected {want})")),
        (seam_ok, f"loop point: " + ("joins up" if seam_ok else "jumps") + f" (step {loop:.2f}, usual up to {usual:.2f})"),
        (max(light) > 3, f"brightness {min(light):.0f} to {max(light):.0f} of 255"),
        (_is_faststart(path), "starts playing at once (index at the front)"),
    ]  # fmt: skip
    report = _verdict(tests, values)
    report.lines.append(f"      largest change {steps[worst]:.2f} at {values['largest_step_at']:.1f} s, usual {values['median_step']:.2f}")
    return report


def _is_faststart(path) -> bool:
    """True when the mp4 index (moov) comes before the data (mdat)."""
    with open(path, "rb") as file:
        while len(head := file.read(8)) == 8:
            size, kind = int.from_bytes(head[:4], "big"), head[4:]
            if kind in (b"moov", b"mdat"):
                return kind == b"moov"
            if size == 1:
                size = int.from_bytes(file.read(8), "big") - 8
            if size < 8:
                return False
            file.seek(size - 8, 1)
    return False


def _check_scene(scene):
    total = frame_count(scene)

    def small(n):
        picture = np.asarray(scene.frame(n % total))[..., :3]
        scale = 1.0 if picture.dtype == np.uint8 else 255.0
        return picture[::3, ::3].astype(np.float32) * scale

    def step(n):
        return float(np.abs(small(n) - small(n + 1)).mean())

    probe_at = total // 3
    once = np.array(scene.frame(probe_at))
    scene.frame(0)
    repeatable = np.array_equal(once, np.asarray(scene.frame(probe_at)))
    before, loop, after = [step(total - 3), step(total - 2)], step(total - 1), [step(0), step(1)]
    seam_ok, usual = _seam(loop, before, after)

    letters = Lettering(scene_size(scene))
    warm_up(letters, scene, probe_at, 8)
    changes = []
    for n in range(probe_at, probe_at + 8):
        old = letters.previous
        draw(letters, scene, n)
        changes.append(float((letters.previous != old).mean()) * 100)
    calm = float(np.mean(changes))
    values = {"frames": total, "loop_step": loop, "usual_step": usual, "letters_changing": calm}
    return _verdict(
        [
            (total % FORGET == 0, f"{total} frames, {scene.loop:g} s (a multiple of {FORGET / scene.fps:g} s is needed)"),
            (repeatable, "the same frame comes out the same every time"),
            (seam_ok, f"loop point: " + ("joins up" if seam_ok else "jumps") + f" (step {loop:.2f}, usual up to {usual:.2f})"),
            (calm < 25, f"{calm:.0f}% of the letters change per frame (below 20% looks calm)"),
        ],
        values,
    )


if __name__ == "__main__":
    # `python -m` loads this file a second time under another name; use the real module.
    from glyphflight.render import _worker as worker

    raise SystemExit(worker(Path(sys.argv[1])))
