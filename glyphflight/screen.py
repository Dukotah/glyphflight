"""Finding out how big the screen is."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

from .engine import GlyphflightError

NAMED = {
    "1080p": (1920, 1080), "1200p": (1920, 1200), "1440p": (2560, 1440), "1600p": (2560, 1600),
    "4k": (3840, 2160), "2160p": (3840, 2160), "ultrawide": (3440, 1440),
}  # fmt: skip


def parse_size(text) -> tuple[int, int]:
    """'2560x1440', '4k', '1440p' or 'screen'."""
    text = str(text).strip().lower()
    if text in ("screen", "auto"):
        return detect() or (1920, 1080)
    if text in NAMED:
        return NAMED[text]
    match = re.fullmatch(r"(\d{3,5})\s*[x*,]\s*(\d{3,5})", text)
    if not match:
        raise GlyphflightError(f"'{text}' is not a size. Write 1920x1080, or one of: screen, {', '.join(NAMED)}.")
    width, height = int(match[1]) // 2 * 2, int(match[2]) // 2 * 2
    if min(width, height) < 160 or max(width, height) > 8192:
        raise GlyphflightError(f"'{text}' is out of range. The short side needs at least 160 pixels, the long side at most 8192.")
    return width, height


def detect() -> tuple[int, int] | None:
    """Pixels of the main screen, or None when that cannot be found out."""
    try:
        if sys.platform == "win32":
            size = _windows()
        elif sys.platform == "darwin":
            size = _search(["system_profiler", "SPDisplaysDataType"], r"Resolution: (\d+) x (\d+)")
        else:
            size = _linux()
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None
    if not size or min(size) < 480:
        return None
    return size[0] // 2 * 2, size[1] // 2 * 2


def _windows():
    """The real mode of the main display, not the one shrunk by display scaling."""
    import ctypes

    HORIZONTAL, VERTICAL = 118, 117  # DESKTOPHORZRES, DESKTOPVERTRES
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    user32.GetDC.restype = ctypes.c_void_p
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.GetDeviceCaps.argtypes = [ctypes.c_void_p, ctypes.c_int]
    screen = user32.GetDC(None)
    try:
        return gdi32.GetDeviceCaps(screen, HORIZONTAL), gdi32.GetDeviceCaps(screen, VERTICAL)
    finally:
        user32.ReleaseDC(None, screen)


def _linux():
    if shutil.which("xrandr"):
        size = _search(["xrandr", "--current"], r"connected primary (\d+)x(\d+)")
        size = size or _search(["xrandr", "--current"], r"(\d+)x(\d+)\s+[\d.]+\*")
        if size:
            return size
    for modes in sorted(Path("/sys/class/drm").glob("*/modes")):
        match = re.match(r"(\d+)x(\d+)", modes.read_text())
        if match:
            return int(match[1]), int(match[2])
    return None


def _search(command, pattern):
    text = subprocess.run(command, capture_output=True, text=True, timeout=10).stdout
    match = re.search(pattern, text)
    return (int(match[1]), int(match[2])) if match else None
