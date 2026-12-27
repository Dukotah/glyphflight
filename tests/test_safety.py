"""Things that went wrong for a first-time user or could be done by a hostile recipe."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from glyphflight import animate, cli, find, render, scene, screen, video
from glyphflight.engine import GlyphflightError, Look


@pytest.fixture
def photo(tmp_path):
    rng = np.random.default_rng(3)
    picture = np.zeros((300, 480, 3), "u1")
    picture[60:240, 150:330] = rng.integers(90, 255, (180, 180, 3))
    file = tmp_path / "photo.png"
    Image.fromarray(picture).save(file)
    return file


@pytest.mark.parametrize("name", ["/etc/holiday", "../../holiday", "C:\\Users\\you\\holiday", "..", "CON", "nul", "été", "龍", ""])
def test_a_name_can_never_be_a_path(tmp_path, photo, name):
    recipe = tmp_path / "shared.toml"
    recipe.write_text(f"name = {json.dumps(name)}\n[art]\nfile = {json.dumps(str(photo))}\n", encoding="utf-8")
    got = scene.read_recipe(recipe)["name"]
    assert got and got == scene.slug(got) and not set(got) & set("/\\:.") and got not in ("con", "nul")


def test_accents_become_letters():
    assert scene.slug("Mon été à Kraków") == "mon-ete-a-krakow"


def args(*words):
    return cli.build_parser().parse_args(["make", *map(str, words)])


def test_out_never_replaces_another_recipe(tmp_path):
    out = tmp_path / "proj"
    out.mkdir()
    (out / "recipe.toml").write_text("mine = 1\n")
    with pytest.raises(GlyphflightError, match="already holds"):
        cli._folder_for("dragon", {"what": "dragon"}, args("dragon", "--out", out))
    folder, again = cli._folder_for("dragon", {"what": "dragon"}, args("dragon", "--out", out, "--fresh"))
    assert folder == out and not again


@pytest.mark.parametrize("wrong", [["--size", "banana"], ["--size", "99999x99999"], ["--font", "none.ttf"], ["--mood", "stromy"]])
def test_wrong_options_are_reported_before_searching(tmp_path, monkeypatch, wrong):
    monkeypatch.setattr(find, "search", lambda *a, **k: pytest.fail("searched"))
    with pytest.raises(GlyphflightError):
        cli.cmd_make(args("tiger", "--out", tmp_path / "t", *wrong))


@pytest.mark.parametrize("n", ["0", "-1", "two"])
def test_picks_count_from_one(n, capsys):
    with pytest.raises(SystemExit):
        args("tiger", f"--pick={n}")


@pytest.mark.parametrize("size", [(4000, 60), (60, 4000)])
def test_strips_are_refused(tmp_path, size):
    file = tmp_path / "strip.png"
    Image.new("RGB", size, (200, 120, 40)).save(file)
    with pytest.raises(GlyphflightError, match="long and thin"):
        animate.read_picture({"file": str(file)})


def test_damaged_picture_is_explained(tmp_path):
    file = tmp_path / "bad.jpg"
    file.write_bytes(b"\xff\xd8\xff\xe0 not really")
    with pytest.raises(GlyphflightError, match="Could not read"):
        animate.read_picture({"file": str(file)})


def test_sixteen_bit_greys_keep_their_range(tmp_path):
    file = tmp_path / "deep.png"
    Image.fromarray(np.tile(np.linspace(0, 65535, 400, dtype=np.uint16), (300, 1))).save(file)
    picture = animate.read_picture({"file": str(file)})
    assert picture.min() < 5 and picture.max() > 250 and 110 < picture.mean() < 145


def test_a_recipes_download_has_the_usual_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("GLYPHFLIGHT_CACHE", str(tmp_path))
    data = io.BytesIO()
    Image.new("L", (12000, 9000)).save(data, "PNG")
    monkeypatch.setattr(find, "_get", lambda *a, **k: data.getvalue())
    with pytest.raises(GlyphflightError, match="Could not download"):
        animate._download("https://example.org/huge.png")
    monkeypatch.setattr(find, "_get", lambda *a, **k: b"junk")
    with pytest.raises(GlyphflightError):
        animate._download("https://example.org/junk.jpg")
    assert not list(tmp_path.rglob("*.jpg"))


@pytest.mark.parametrize("part", [
    {"motion": {"secconds": 5}}, {"motion": {"fps": 0}}, {"motion": {"seconds": "long"}}, {"motion": {"mood": "stromy"}},
    {"motion": {"seconds": 1e9}}, {"masks": {"subjct": "none"}}, {"look": {"glow": "lots"}},
])
def test_mistakes_in_a_recipe_are_named(photo, part):
    with pytest.raises(GlyphflightError):
        scene.load({"name": "x", "art": {"file": str(photo)}, **part}, (640, 400))


def test_look_still_takes_whole_numbers():
    assert Look.from_dict({"glow": 1}).glow == 1


def test_search_says_when_nothing_could_be_reached(monkeypatch):
    monkeypatch.setattr(find, "notes", lambda: [f"{s}: skipped, no route" for s in "abcde"])
    assert "online" in cli._nothing_found(find.parse_prompt("walrus"))
    monkeypatch.setattr(find, "notes", lambda: [])
    assert "English" in cli._nothing_found(find.parse_prompt("龍"))


def test_ampersand_and_comma_join_like_and():
    assert "lion" in find.parse_prompt("lion & lamb").terms
    assert find.parse_prompt("lion, lamb").terms == find.parse_prompt("lion and lamb").terms


def test_one_render_at_a_time(tmp_path):
    with render._only_one(tmp_path):
        with pytest.raises(GlyphflightError, match="already being rendered"), render._only_one(tmp_path):
            pass
    with render._only_one(tmp_path):
        pass


def test_length_of_a_clip_that_does_not_say(monkeypatch):
    monkeypatch.setattr(video, "describe", lambda p: "Stream #0: Video: vp8, 640x360, 30 fps\n  Duration: N/A, start: 0")
    monkeypatch.setattr(video, "_walk", lambda p: "frame=1 time=00:00:01.00 x\rframe=9 time=00:00:08.50 speed=9x")
    assert video.probe("x.webm")["seconds"] == 8.5


def test_unwritable_folder(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    with pytest.raises(GlyphflightError, match="Cannot write"):
        cli._writable(blocked / "inside")


def test_sizes():
    assert screen.parse_size("1920x1080") == (1920, 1080)


BAD = [
    {"loook": {}}, {"motion": 3}, {"look": 5}, {"layer": 5}, {"layer": {"type": "mist"}}, {"camera": {"x": 0.5, "y": 0.5}},
    {"motion": {"mood": 5}}, {"motion": {"fps": "x"}}, {"title": 5}, {"look": {"gamma": float("nan")}}, {"look": {"crf": -5}},
    {"look": {"ground": "red"}}, {"camera": [{"at": 0, "x": float("nan"), "y": 0.5}]}, {"camera": [{"at": 0, "x": 0.5, "y": 0.5, "zoom": float("inf")}]},
    {"layer": [{"type": "mist", "strength": "big"}]},
]


@pytest.mark.parametrize("part", BAD)
def test_every_kind_of_nonsense_gets_a_sentence(photo, part):
    with pytest.raises(GlyphflightError):
        scene.load({"name": "x", "art": {"file": str(photo)}, **part}, (640, 400))


@pytest.mark.parametrize("art", [{"crop": "left"}, {"title": 5}, {"credit": "a\0b"}])
def test_nonsense_about_the_art(photo, art):
    with pytest.raises(GlyphflightError):
        scene.load({"name": "x", "art": {"file": str(photo), **art}}, (640, 400))


def test_recipes_may_not_point_into_the_network(tmp_path):
    recipe = tmp_path / "r.toml"
    recipe.write_text("[art]\nfile = '\\\\server\\share\\x.jpg'\n")
    with pytest.raises(GlyphflightError, match="network"):
        scene.read_recipe(recipe)


def test_a_strangers_recipe_gets_its_own_folder(tmp_path, monkeypatch, has_gpu):
    monkeypatch.setenv("GLYPHFLIGHT_HOME", str(tmp_path))
    mine = tmp_path / "holiday"
    mine.mkdir()
    (mine / "holiday.mp4").write_text("mine")
    folder = cli._claim("holiday", tmp_path / "stranger.toml", args("x"))
    assert folder == tmp_path / "holiday-2"
    assert cli._claim("holiday", tmp_path / "stranger.toml", args("x")) == folder
    assert cli._claim("holiday", tmp_path / "other.toml", args("x")) == tmp_path / "holiday-3"


@pytest.mark.parametrize("words", [["--mood", "fire"], ["--pick", "3"]])
def test_choices_that_a_recipe_would_ignore_are_refused(tmp_path, photo, words):
    recipe = tmp_path / "r.toml"
    recipe.write_text(f"[art]\nfile = {json.dumps(str(photo))}\n")
    with pytest.raises(GlyphflightError, match="cannot be combined"):
        cli.cmd_make(args(recipe, *words))


@pytest.mark.parametrize("seconds", ["nan", "inf", "-5", "0", "long"])
def test_impossible_lengths(seconds):
    with pytest.raises(SystemExit):
        args("tiger", f"--seconds={seconds}")


def test_out_dot_is_a_real_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder, _ = cli._folder_for("x", {}, args("x", "--out", "."))
    assert folder.name == tmp_path.name


def test_see_through_pictures_lose_their_hidden_colours(tmp_path):
    rgba = np.zeros((200, 300, 4), "u1")
    rgba[..., 0] = 255  # red, but invisible
    rgba[50:150, 50:250] = (240, 240, 240, 255)
    Image.fromarray(rgba).save(tmp_path / "logo.png")
    picture = animate.read_picture({"file": str(tmp_path / "logo.png")})
    assert picture[5, 5].max() < 5 and picture[100, 100].min() > 230


def test_a_very_long_wish_is_only_a_wish(monkeypatch, tmp_path):
    monkeypatch.setenv("GLYPHFLIGHT_HOME", str(tmp_path))
    monkeypatch.setattr(find, "search", lambda *a, **k: [])
    with pytest.raises(GlyphflightError):
        cli.cmd_make(args("dragon " * 90))


def test_rendering_a_saved_recipe_stays_beside_it(tmp_path, monkeypatch):
    monkeypatch.setenv("GLYPHFLIGHT_HOME", str(tmp_path))
    folder = tmp_path / "tiger"
    folder.mkdir()
    (folder / "recipe.toml").write_text("")
    (folder / "request.json").write_text("{}")
    assert cli._claim("tiger", folder / "recipe.toml", args("x")) == folder
