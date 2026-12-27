"""Finding and running ffmpeg."""

import functools
import os
import shutil
import subprocess
import sys

from .engine import GlyphflightError

# Keep console windows from flashing up on Windows.
QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


@functools.lru_cache(maxsize=1)
def find() -> str:
    """Path of ffmpeg: $GLYPHFLIGHT_FFMPEG, then PATH, then the copy that ships with imageio-ffmpeg."""
    path = os.environ.get("GLYPHFLIGHT_FFMPEG") or shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as error:
        raise GlyphflightError(
            "ffmpeg was not found. Install it from https://ffmpeg.org or run: pip install imageio-ffmpeg"
        ) from error


def run(args, what="ffmpeg"):
    """Run ffmpeg to the end and return its stdout; raise with its own words if it fails."""
    done = subprocess.run(
        [find(), "-nostdin", "-v", "error", *map(str, args)], capture_output=True, stdin=subprocess.DEVNULL, **QUIET
    )
    if done.returncode:
        raise GlyphflightError(f"{what} failed: {done.stderr.decode(errors='replace').strip()[-600:]}")
    return done.stdout
