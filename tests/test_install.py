import json

import pytest

from glyphflight import ffmpeg, install
from glyphflight.engine import GlyphflightError


@pytest.fixture
def mp4(tmp_path):
    path = tmp_path / "made" / "v.mp4"
    path.parent.mkdir()
    ffmpeg.run(["-f", "lavfi", "-i", "testsrc2=s=320x200:d=1", "-pix_fmt", "yuv420p", path])
    return path


@pytest.fixture
def started(monkeypatch, tmp_path):
    """No test may touch a real wallpaper program or a real library."""
    calls = []
    monkeypatch.setattr(install, "_start", calls.append)
    monkeypatch.setattr(install, "_own_folder", lambda: tmp_path / "own")
    monkeypatch.setattr(install, "_lively_program", lambda: "Lively.exe")
    monkeypatch.setenv("GLYPHFLIGHT_LIVELY", str(tmp_path / "library"))
    return calls


def test_lively(mp4, started, tmp_path):
    other = tmp_path / "library" / "someone-elses"
    other.mkdir(parents=True)
    done = install.install(mp4, "Größe Kraken!", "P. de Montfort, 1801, public domain")
    info = json.loads((done.path / "LivelyInfo.json").read_text(encoding="utf-8"))
    assert info["Title"] == "Größe Kraken!" and info["Type"] == 7 and "1801" in info["License"]
    assert (done.path / info["FileName"]).read_bytes() == mp4.read_bytes()
    assert (done.path / info["Thumbnail"]).stat().st_size > 0
    assert started == [["Lively.exe", "setwp", "--file", str(done.path)]] and done.active

    install.install(mp4, "Quiet one", activate=False)
    assert len(started) == 1
    assert len(install.installed()) == 2
    (done.path / "SaveData").mkdir()
    assert install.uninstall("Größe Kraken!") == [done.path]
    assert not done.path.exists() and other.exists() and len(install.installed()) == 1
    with pytest.raises(GlyphflightError, match="No installed wallpaper"):
        install.uninstall("someone-elses")


def test_without_a_host(mp4, started, monkeypatch):
    monkeypatch.setattr(install, "find_host", lambda: None)
    done = install.install(mp4, "Kraken", "credit")
    assert not done.active and done.path.exists() and str(done.path) in done.message and not started


@pytest.mark.parametrize("name", ["mpvpaper", "xwinwrap"])
def test_linux_players(mp4, started, monkeypatch, name):
    monkeypatch.setattr(install, "find_host", lambda: install.Host(name, command=f"/usr/bin/{name}"))
    done = install.install(mp4, "Kraken")
    assert done.active and started[0][0].endswith(name) and started[0][-1] == str(done.path)


def test_unfinished_files_are_refused(started, tmp_path):
    with pytest.raises(GlyphflightError, match="no video"):
        install.install(tmp_path / "none.mp4", "x")
    (tmp_path / "x.partial.mp4").write_bytes(b"")
    with pytest.raises(GlyphflightError, match="unfinished"):
        install.install(tmp_path / "x.partial.mp4", "x")
