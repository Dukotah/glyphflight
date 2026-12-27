import subprocess

import numpy as np
import pytest

from glyphflight import cli, ffmpeg, render, scene
from glyphflight.engine import GlyphflightError

pytestmark = pytest.mark.usefixtures("has_gpu")
SMALL = (320, 200)


def test_render_check_and_resume(rings, tmp_path):
    film, out, calls = scene.load(rings(), SMALL), tmp_path / "a b" / "it's rings.mp4", []
    render.render(film, out, parts=3, jobs=2, progress=lambda *a: calls.append(a), keep_parts=True)
    report = render.check(out, 150)
    assert report.ok, str(report)
    assert report.values["frames"] == 150 and calls[-1][:2] == (150, 150)
    assert not list(tmp_path.rglob("*.partial*"))

    # Lose one part: only that one is rendered again, and the video comes out the same.
    parts = sorted((out.parent / "it's rings.parts").glob("part-*.mp4"))
    kept, whole = parts[0].stat().st_mtime_ns, _pixels(out)
    parts[1].unlink()
    out.unlink()
    render.render(film, out, parts=3, jobs=1, keep_parts=True)
    assert parts[0].stat().st_mtime_ns == kept
    assert np.array_equal(whole, _pixels(out))

    # Nothing changed: the finished video is left alone.
    made = out.stat().st_mtime_ns
    render.render(film, out, parts=3, jobs=1)
    assert out.stat().st_mtime_ns == made

    # Another look: old parts are not reused, and the parts folder goes away at the end.
    film.look.sharp = 0.2
    render.render(film, out, parts=3, jobs=1)
    assert not parts[0].parent.exists() and not np.array_equal(whole, _pixels(out))


def _pixels(path):
    return np.frombuffer(ffmpeg.run(["-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"]), np.uint8)


def test_interruption_leaves_nothing_that_looks_finished(rings, tmp_path):
    film, out = scene.load(rings(), SMALL), tmp_path / "x.mp4"


    film_frame, count = film.frame, [0]

    def frame(n):
        count[0] += 1
        if count[0] > 200:
            raise KeyboardInterrupt
        return film_frame(n)

    film.frame = frame
    with pytest.raises(KeyboardInterrupt):
        render.render(film, out, parts=2, jobs=1)
    assert not out.exists()
    done = list((tmp_path / "x.parts").glob("part-???.mp4"))
    assert len(done) == 1 and render.count_frames(done[0]) == 75


def test_worker_errors_are_reported(rings, tmp_path):
    path = rings()
    film = scene.load(path, SMALL)
    path.write_text("raise RuntimeError('broken scene')")
    with pytest.raises(GlyphflightError, match="broken scene"):
        render.render(film, tmp_path / "x.mp4", parts=2, jobs=2)
    assert not (tmp_path / "x.mp4").exists()


def test_uneven_loops_are_refused(rings, tmp_path):
    with pytest.raises(GlyphflightError, match="Try 2.5 s"):
        render.render(scene.load(rings(3.0), SMALL), tmp_path / "x.mp4")


def test_check_finds_a_bad_loop_and_damage(tmp_path):
    bad = tmp_path / "bad.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "gradients=s=320x200:d=2:speed=.02:c0=black:c1=white", "-pix_fmt", "yuv420p", bad])
    report = render.check(bad, 75)
    assert not report.ok and "expected 75" in str(report)
    data = bytearray(bad.read_bytes())
    data[len(data) // 3 : len(data) // 2] = bytes(len(data) // 2 - len(data) // 3)
    bad.write_bytes(data)
    assert not render.check(bad).ok


def test_check_scene(rings):
    report = render.check(scene.load(rings(), SMALL))
    assert report.ok, str(report)


def test_video_as_a_scene(tmp_path):
    clip = tmp_path / "clip.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "testsrc2=s=400x300:d=5", "-pix_fmt", "yuv420p", clip])
    film = scene.load(clip, SMALL)
    assert film.loop == 2.5 and film.frame(0).shape == (200, 320, 3)
    assert np.array_equal(film.frame(40), film.frame(40))
    after, start = film.frame(74).astype(int), film.frame(0).astype(int)
    assert np.abs(after - start).mean() < 12  # the end runs into the beginning


def test_command_line(rings, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GLYPHFLIGHT_HOME", str(tmp_path / "home"))
    path = str(rings(2.5))
    assert cli.main(["render", path, "--size", "320x200", "--jobs", "1"]) == 0
    assert (tmp_path / "home/rings/rings.mp4").exists() and (tmp_path / "home/rings/rings.credit.txt").exists()
    assert cli.main(["still", path, "1", "--size", "320x200", "--out", str(tmp_path / "s.png"), "--raw"]) == 0
    assert (tmp_path / "s.png").exists() and (tmp_path / "s_raw.png").exists()
    assert cli.main(["render", "nothing-here"]) == 1
    assert "no file or recipe" in capsys.readouterr().err
    assert cli.main(["doctor"]) == 0


def test_help_runs_as_a_program():
    import sys

    done = subprocess.run([sys.executable, "-m", "glyphflight.cli", "render", "--help"], capture_output=True, text=True)
    assert done.returncode == 0 and "runs its code" in " ".join(done.stdout.split())
