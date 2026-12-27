"""The whole road from words to wallpaper, with the internet replaced by two pictures."""

import sys
import types

import cv2
import numpy as np
import pytest

from glyphflight import cli, find, install, render, scene
from glyphflight.engine import GlyphflightError

pytestmark = pytest.mark.usefixtures("has_gpu")
FAST = ["--size", "320x200", "--jobs", "1", "--seconds", "2.5"]


def picture(path):
    """A bright beast on a dark hatched ground."""
    y, x = np.mgrid[0:600, 0:900]
    image = np.zeros((600, 900, 3), np.uint8) + np.uint8(20 + 15 * ((x + y) % 9 < 3))[..., None]
    cv2.ellipse(image, (450, 300), (230, 120), 20, 0, 360, (40, 120, 230), -1)
    for k in range(40, 230, 14):
        cv2.ellipse(image, (450, 300), (k, k // 2), 20, 0, 360, (20, 60, 150), 3)
    cv2.circle(image, (560, 280), 22, (80, 230, 250), -1)
    cv2.imwrite(str(path), image)
    return path


def art(number):
    return find.Art(
        id=f"t{number}", source="museum", title=f"Dragon {number}", artist="Some One", year="1801",
        license="CC0", license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        page=f"https://example.org/{number}", image_url=f"https://example.org/{number}.jpg",
        width=900, height=600, thumb_url="", credit=f"Dragon {number}, Some One, 1801, CC0",
    )  # fmt: skip


@pytest.fixture
def world(monkeypatch, tmp_path):
    seen = types.SimpleNamespace(searches=[], fetched=[], started=[], broken=set(), arts=[art(n) for n in range(1, 7)])

    def search(query, n=12, sources=None):
        seen.searches.append(query)
        return seen.arts[:n]

    def fetch(chosen, max_side=6000):
        seen.fetched.append(chosen.id)
        if chosen.id in seen.broken:
            raise OSError("the museum is closed")
        return picture(tmp_path / f"{chosen.id}.png")

    monkeypatch.setattr(find, "search", search)
    monkeypatch.setattr(find, "fetch", fetch)
    monkeypatch.setattr(install, "_start", seen.started.append)
    monkeypatch.setattr(install, "_lively_program", lambda: "Lively.exe")
    monkeypatch.setenv("GLYPHFLIGHT_LIVELY", str(tmp_path / "library"))
    monkeypatch.setenv("GLYPHFLIGHT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(render, "RUN_UP", 2)  # exact joins are tested elsewhere
    seen.home = tmp_path / "home"
    return seen


def test_words_to_wallpaper(world, capsys):
    """No subcommand; the first picture cannot be fetched; the second one is used."""
    world.broken.add("t1")
    words = "a dragon in a storm at night"
    assert cli.main([words, *FAST]) == 0
    text = capsys.readouterr().out
    folder = world.home / "a-dragon-in-a-storm-at-night"
    video = folder / f"{folder.name}.mp4"
    assert world.fetched == ["t1", "t2"] and world.searches == [words]
    assert "museum is closed" in text and "Dragon 2 (Some One, 1801)  [CC0" in text
    assert text.index("First look") < text.index("This will take roughly") < text.index("Done in")
    assert (folder / "still.png").exists() and render.check(video, 75).ok
    assert "CC0" in video.with_suffix(".credit.txt").read_text(encoding="utf-8")
    recipe = scene.read_recipe(folder / "recipe.toml")
    assert recipe["art"]["title"] == "Dragon 2"
    assert {"rain", "lightning"} <= {layer["type"] for layer in recipe["layer"]}  # the words set the mood
    assert not world.started and "glyphflight install" in text  # nobody said yes

    # The same words again: no new search, and edits to the recipe survive.
    (folder / "recipe.toml").write_text((folder / "recipe.toml").read_text(encoding="utf-8") + "# mine\n", encoding="utf-8")
    made = video.stat().st_mtime_ns
    assert cli.main(["make", words, *FAST, "--install"]) == 0
    assert video.stat().st_mtime_ns == made  # nothing changed, so nothing is rendered again
    assert len(world.searches) == 1 and "# mine" in (folder / "recipe.toml").read_text(encoding="utf-8")
    assert world.started and world.started[0][1] == "setwp"

    # Another pick gets a folder of its own.
    assert cli.main([words, "--pick", "3", "--preview", *FAST]) == 0
    assert (world.home / f"{folder.name}-2" / "preview.mp4").exists() and video.exists()


def test_gives_up_after_four_with_advice(world, capsys):
    world.broken |= {f"t{n}" for n in range(1, 7)}
    assert cli.main(["dragon", *FAST]) == 1
    assert world.fetched == ["t1", "t2", "t3", "t4"]
    assert "your own picture" in capsys.readouterr().err


def test_nothing_found(world, capsys):
    world.arts = []
    assert cli.main(["purple", "zeppelin", *FAST]) == 1
    error = capsys.readouterr().err
    assert 'glyphflight "zeppelin"' in error and "my-picture.jpg" in error


def test_own_picture(world, tmp_path):
    assert cli.main([str(picture(tmp_path / "My Beast.png")), "--preview", *FAST]) == 0
    assert (world.home / "my-beast" / "preview.png").exists() and not world.searches


def test_asks_when_called_bare(monkeypatch):
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda question: "a stormy sea")
    assert cli.ask() == ["make", "a stormy sea"]


@pytest.mark.parametrize(
    "typed, meant",
    [
        (["a dragon in a storm"], ["make", "a dragon in a storm"]),
        (["dragon", "storm", "--quick"], ["make", "dragon", "storm", "--quick"]),
        (["--debug", "dragon"], ["--debug", "make", "dragon"]),
        (["still", "life", "with", "skull"], ["make", "still", "life", "with", "skull"]),
        (["still", "dragon", "5"], ["still", "dragon", "5"]),
        (["doctor"], ["doctor"]),
        (["--help"], ["--help"]),
    ],
)
def test_plain_words(typed, meant):
    assert cli.plain_words(typed) == meant


def test_missing_file_is_said_plainly(world, capsys):
    assert cli.main(["dragon.jpg"]) == 1
    assert "There is no file dragon.jpg" in capsys.readouterr().err
    with pytest.raises(GlyphflightError):
        cli.main(["--debug", "dragon.jpg"])


def test_a_wrong_picture_is_not_rendered(world, capsys):
    """Dragons are no pinball machine: say so at once, and still let people insist."""
    assert cli.main(["pinball machine", *FAST]) == 1
    error = capsys.readouterr().err
    assert not world.fetched and "really shows 'pinball machine'" in error and "--pick 1" in error
    assert cli.main(["pinball machine", "--pick", "1", "--preview", *FAST]) == 0
    assert world.fetched == ["t1"]
