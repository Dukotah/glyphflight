"""Footage as frames, with the end cross-faded into the beginning."""

import re
import subprocess

import numpy as np

from . import ffmpeg
from .engine import GlyphflightError


class Clip:
    """Random access to a video that is fast when frames are asked for in order.

    vf: ffmpeg filters; they must end in frames of W x H. start: seconds to skip.
    """

    def __init__(self, path, vf, fps, start=0, W=1920, H=1200):
        self.path, self.vf, self.fps, self.start, self.W, self.H = str(path), vf, fps, start, W, H
        self.process, self.at, self.last = None, -9, None

    def close(self):
        if self.process:
            self.process.kill()
            self.process.stdout.close()
            self.process.wait()
            self.process = None

    __del__ = close

    def _open(self, n):
        self.close()
        command = [ffmpeg.find(), "-nostdin", "-v", "error", "-threads", "2", "-ss", f"{self.start + n / self.fps:.4f}"]
        command += ["-i", self.path, "-vf", self.vf, "-r", str(self.fps), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, **ffmpeg.QUIET
        )
        self.at = n

    def get(self, n):
        """Frame n as uint8 HxWx3. Past the end of the file the last frame is repeated."""
        if n == self.at - 1 and self.last is not None:
            return self.last
        if self.process is None or n < self.at or n > self.at + 40:
            self._open(n)
        want = self.W * self.H * 3
        while self.at <= n:
            data = self.process.stdout.read(want)
            self.at += 1
            if len(data) == want:
                self.last = np.frombuffer(data, np.uint8).reshape(self.H, self.W, 3)
        if self.last is None:
            raise GlyphflightError(f"Could not read frame {n} of {self.path}")
        return self.last


def looped(a, b, N, X):
    """frame(n) for a loop of N frames. a, b: two readers of the same clip.

    The first X frames fade over from whatever follows frame N, so the clip needs N + X frames.
    """

    def frame(n):
        if n >= X:
            return a.get(n)
        k = n / X
        k = k * k * (3 - 2 * k)
        return (a.get(n) * np.float32(k) + b.get(N + n) * np.float32(1 - k)).astype(np.uint8)

    return frame


def describe(path) -> str:
    """What ffmpeg says about a file."""
    return subprocess.run(
        [ffmpeg.find(), "-hide_banner", "-nostdin", "-i", str(path)],
        capture_output=True, stdin=subprocess.DEVNULL, **ffmpeg.QUIET,
    ).stderr.decode(errors="replace")  # fmt: skip


def _walk(path) -> str:
    """ffmpeg's report after going through the whole file without decoding it."""
    return subprocess.run(
        [ffmpeg.find(), "-hide_banner", "-nostdin", "-stats", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        capture_output=True, stdin=subprocess.DEVNULL, **ffmpeg.QUIET,
    ).stderr.decode(errors="replace")  # fmt: skip


def probe(path) -> dict:
    """Width, height, fps and duration of a video."""
    text = describe(path)
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", text)
    if not size:
        raise GlyphflightError(f"{path} does not look like a video ffmpeg can read.")
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    if not length:  # some recorders leave the length out; then count it
        length = re.search(r"time=(\d+):(\d+):([\d.]+)(?!.*time=)", _walk(path), re.S)
    seconds = sum(float(v) * k for v, k in zip(length.groups(), (3600, 60, 1))) if length else 0.0
    rate = re.search(r"([\d.]+) fps", text)
    return {
        "width": int(size[1]), "height": int(size[2]),
        "fps": float(rate[1]) if rate else 30.0, "seconds": seconds,
    }  # fmt: skip
