"""Putting a finished video on the desktop.

Windows: Lively Wallpaper, a free program that plays videos as wallpaper. The video is added to its
library and Lively is asked to show it. Linux: mpvpaper (Wayland) or xwinwrap (X11), if installed.
Otherwise: plain instructions.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import ffmpeg
from .engine import GlyphflightError
from .scene import slug
from .video import probe

LIVELY_PAGE = "https://www.rocksdanister.com/lively/ (also in the Microsoft Store, free)"
PREFIX = "glyphflight-"
VIDEO = 7  # Lively's number for "this wallpaper is a video"


@dataclasses.dataclass
class Host:
    """Something that can show a video as wallpaper."""

    name: str
    library: Path | None = None
    command: str | None = None


@dataclasses.dataclass
class Installed:
    path: Path
    active: bool  # the host was asked to show it now
    message: str


# ---------------------------------------------------------------- finding a host


def _lively_library() -> Path | None:
    """Lively's wallpaper folder. $GLYPHFLIGHT_LIVELY overrides the search."""
    if os.environ.get("GLYPHFLIGHT_LIVELY"):
        return Path(os.environ["GLYPHFLIGHT_LIVELY"])
    local = os.environ.get("LOCALAPPDATA")
    if sys.platform != "win32" or not local:
        return None
    homes = [Path(local) / "Lively Wallpaper"]
    homes += sorted(Path(local, "Packages").glob("*LivelyWallpaper*/LocalCache/Local/Lively Wallpaper"))
    for home in homes:
        library = home / "Library"
        try:  # people can move the library
            settings = json.loads((home / "Settings.json").read_text(encoding="utf-8-sig"))
            library = Path(settings.get("WallpaperDir") or library)
        except (OSError, ValueError):
            pass
        if library.is_dir():
            return library / "wallpapers"
    return None


def _lively_program() -> str | None:
    if sys.platform != "win32":
        return None
    for name in ("livelycu", "Livelycu.exe"):
        if shutil.which(name):
            return shutil.which(name)
    import winreg

    key = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                programs = winreg.OpenKey(root, key, 0, winreg.KEY_READ | view)
            except OSError:
                continue
            for i in range(winreg.QueryInfoKey(programs)[0]):
                try:
                    entry = winreg.OpenKey(programs, winreg.EnumKey(programs, i))
                    if "Lively Wallpaper" in winreg.QueryValueEx(entry, "DisplayName")[0]:
                        program = Path(winreg.QueryValueEx(entry, "InstallLocation")[0]) / "Lively.exe"
                        if program.exists():
                            return str(program)
                except OSError:
                    continue
    return None


def find_host() -> Host | None:
    library = _lively_library()
    if library:
        return Host("Lively Wallpaper", library, _lively_program())
    if sys.platform.startswith("linux"):
        wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
        if wayland and shutil.which("mpvpaper"):
            return Host("mpvpaper", command=shutil.which("mpvpaper"))
        if not wayland and os.environ.get("DISPLAY") and shutil.which("xwinwrap") and shutil.which("mpv"):
            return Host("xwinwrap", command=shutil.which("xwinwrap"))
    return None


# ---------------------------------------------------------------- installing


def _start(command):
    """Start a program and leave it running."""
    options = dict(ffmpeg.QUIET) if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **options
    )


def _own_folder() -> Path:
    import platformdirs

    return Path(platformdirs.user_data_dir("glyphflight", False)) / "wallpapers"


def _copy(source, target):
    draft = target.with_name(target.stem + ".partial" + target.suffix)
    shutil.copyfile(source, draft)
    try:
        os.replace(draft, target)
    except PermissionError as error:
        draft.unlink(missing_ok=True)
        raise GlyphflightError(f"{target.name} is playing right now. Switch to another wallpaper and try again.") from error


def install(mp4, title, credit="", *, description="", activate=True, thumb_at=5.0) -> Installed:
    """Add a video to the wallpaper program found on this computer and show it (activate=False: only add)."""
    mp4 = Path(mp4)
    if not mp4.is_file():
        raise GlyphflightError(f"There is no video at {mp4}")
    if ".partial" in mp4.name:
        raise GlyphflightError(f"{mp4.name} is an unfinished render.")
    host, name = find_host(), slug(title)
    if host and host.library:
        return _install_lively(host, mp4, name, title, credit, description, activate, thumb_at)

    folder = _own_folder()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}.mp4"
    if mp4.resolve() != target.resolve():
        _copy(mp4, target)
    if credit:
        target.with_suffix(".txt").write_text(f"{title}\n{credit}\n", encoding="utf-8")
    if host:
        command = _linux_command(host, target)
        if activate:
            _start(command)
        text = " ".join(f"'{part}'" if " " in part or part == "*" else part for part in command)
        return Installed(target, activate, f"Playing with {host.name}. To start it at login, add this to autostart:\n  {text}")
    return Installed(target, False, _instructions(target))


def _install_lively(host, mp4, name, title, credit, description, activate, thumb_at):
    folder = host.library / (PREFIX + name)
    folder.mkdir(parents=True, exist_ok=True)
    _copy(mp4, folder / f"{name}.mp4")
    thumbnail = folder / "thumbnail.jpg"
    moment = min(thumb_at, probe(mp4)["seconds"] / 2)
    ffmpeg.run(["-y", "-ss", moment, "-i", mp4, "-frames:v", 1, "-vf", "scale=960:-2", thumbnail], "The thumbnail")
    info = {
        "AppVersion": "2.0.0.0", "Title": title, "Thumbnail": thumbnail.name, "Preview": thumbnail.name,
        "Desc": description or credit, "Author": "Glyphflight", "License": credit, "Contact": "", "Type": VIDEO,
        "FileName": f"{name}.mp4", "Arguments": "", "IsAbsolutePath": False,
    }  # fmt: skip
    (folder / "LivelyInfo.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    if activate and host.command:
        _start([host.command, "setwp", "--file", str(folder)])
        return Installed(folder, True, f"Added '{title}' to Lively Wallpaper and asked Lively to show it.")
    return Installed(folder, False, f"Added '{title}' to Lively's library. Restart Lively, then click it in the library.")


def _linux_command(host, target):
    if host.name == "mpvpaper":
        return [host.command, "-o", "no-audio loop", "*", str(target)]
    from .screen import detect

    width, height = detect() or (1920, 1080)
    player = ["mpv", "-wid", "WID", "--loop", "--no-audio", "--no-osc", "--hwdec=auto", str(target)]
    return [host.command, "-g", f"{width}x{height}", "-ov", "-ni", "-s", "-nf", "-b", "-un", "--", *player]


def _instructions(target) -> str:
    if sys.platform == "win32":
        return (
            f"The video is ready: {target}\nTo use it as wallpaper:\n"
            f"  1. Install Lively Wallpaper: {LIVELY_PAGE}\n"
            "  2. Open Lively, click '+', choose 'Open' and pick the video.\n"
            "Or run this install command again once Lively is installed."
        )
    if sys.platform == "darwin":
        return (
            f"The video is ready: {target}\nmacOS cannot play a video as wallpaper by itself (this route is untested):\n"
            "  1. Install a video wallpaper app, for example Plash (Mac App Store, free).\n"
            f"  2. Give it this address: file://{target}"
        )
    return (
        f"The video is ready: {target}\nTo use it as wallpaper, install one of these and run this command again:\n"
        "  Wayland (Sway, Hyprland and similar): mpvpaper, https://github.com/GhostNaN/mpvpaper\n"
        "  X11: xwinwrap and mpv, https://github.com/mmhobi7/xwinwrap\n"
        "  KDE Plasma: the 'Smart Video Wallpaper Reborn' plugin; pick the video in its settings."
    )


def installed() -> list[Path]:
    """Everything this tool has installed."""
    found = []
    library = _lively_library()
    if library and library.is_dir():
        found += sorted(p for p in library.glob(PREFIX + "*") if (p / "LivelyInfo.json").exists())
    if _own_folder().is_dir():
        found += sorted(_own_folder().glob("*.mp4"))
    return found


def uninstall(title) -> list[Path]:
    """Remove a wallpaper this tool installed. Touches nothing else in the library."""
    name, removed = slug(title).removeprefix(PREFIX), []
    for path in installed():
        if path.is_dir() and path.name == PREFIX + name:
            try:
                for file in path.iterdir():
                    if file.is_file():
                        file.unlink()
                    else:  # Lively keeps its own saved settings in here
                        shutil.rmtree(file)
                path.rmdir()
            except PermissionError as error:
                raise GlyphflightError(f"'{title}' is playing right now. Switch to another wallpaper first.") from error
            removed.append(path)
        elif path.is_file() and path.stem == name:
            path.unlink()
            path.with_suffix(".txt").unlink(missing_ok=True)
            removed.append(path)
    if not removed:
        raise GlyphflightError(f"No installed wallpaper is called '{title}'. `glyphflight list` shows them.")
    return removed
