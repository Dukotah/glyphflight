import copy
from functools import lru_cache

import cv2
import numpy as np
import pytest

from glyphflight import animate
from glyphflight import animate_palettes as palettes
from glyphflight.engine import GlyphflightError

SMALL = (240, 150)


def disc_on_dark(w=240, h=160):
    """An orange ball in front of plain darkness."""
    img = np.full((h, w, 3), 6, "u1")
    cv2.circle(img, (w // 2, h // 2), 45, (220, 120, 40), -1)
    rng = np.random.default_rng(1)
    for _ in range(60):
        x, y = rng.integers(-27, 27, 2)
        cv2.circle(img, (w // 2 + int(x), h // 2 + int(y)), 2, (120, 40, 20), -1)
    return img


def drawing_on_paper(w=240, h=160, margin=0):
    """A hatched box on cream paper, optionally inside a wide white margin."""
    img = np.full((h, w, 3), (238, 228, 205), "u1")
    for x in range(75, 165, 4):
        cv2.line(img, (x, 40), (x + 10, 125), (40, 34, 30), 1)
    cv2.rectangle(img, (75, 40), (175, 125), (30, 25, 25), 2)
    return cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)) if margin else img


@lru_cache
def ball_recipe():
    return animate.suggest(disc_on_dark(), seconds=5)


def test_dark_ground_and_subject():
    a = animate.analyse(disc_on_dark())
    assert not a.light
    assert a.confidence["subject"] > 0.5
    m = a.masks["subject"]
    h, w = m.shape
    assert m[h // 2, w // 2] > 0.9 and m[10, 10] < 0.1
    x0, y0, x1, y1 = a.subject_box
    assert 0.2 < x0 < 0.4 and 0.6 < x1 < 0.8


def test_paper_is_recognised_and_turned_black():
    a = animate.analyse(drawing_on_paper())
    assert a.light and a.kind in ("line", "paper")
    ground, _, alpha = animate.paint(a, {"palette": "ember-and-rain", "own_colour": 0.0})
    h, w = alpha.shape
    corner = ground[: h // 6, : w // 6] * (1 - alpha[: h // 6, : w // 6, None])
    assert corner.max() < 0.08


def test_margins_are_cropped():
    x0, y0, x1, y1 = animate.analyse(drawing_on_paper(margin=20)).crop
    assert x0 > 0.05 and y0 > 0.05 and x1 < 0.95 and y1 < 0.95


def test_black_space_is_not_a_margin():
    assert animate.analyse(disc_on_dark()).crop[0] < 0.05


@pytest.mark.parametrize("img", [np.zeros((64, 64, 3), "u1"), np.full((50, 400, 3), 255, "u1"), np.random.default_rng(0).integers(0, 255, (300, 60, 3), "u1"), np.zeros((40, 40), "u1")])
def test_hopeless_pictures_do_not_crash(img):
    a = animate.analyse(img)
    assert all(np.isfinite(m).all() for m in a.masks.values())
    recipe = animate.suggest(img)
    assert recipe["layer"] and recipe["camera"]


def test_suggest_is_complete_and_repeatable():
    img = disc_on_dark()
    one, two = animate.suggest(img, {"title": "A burning ball"}), animate.suggest(img, {"title": "A burning ball"})
    assert one == two
    assert one["motion"]["mood"] == "fire"
    assert one["look"]["palette"] in palettes.names()
    assert {layer["type"] for layer in one["layer"]} <= set(animate.LAYERS)
    assert animate.suggest(img, mood="sea")["motion"]["mood"] == "sea"
    assert animate.suggest(img, mood="sleepy") == animate.suggest(img, mood=None)


def test_moods_combine():
    recipe = animate.suggest(disc_on_dark(), mood=["storm", "sleepy", "night"])
    kinds = {layer["type"] for layer in recipe["layer"]}
    assert {"rain", "lightning", "stars"} <= kinds
    assert recipe["motion"]["mood"] == ["storm", "night"]
    assert recipe["look"]["palette"] != "natural" and recipe["look"]["ground_light"] < 0.7
    assert animate.read_moods("snow, night") == ["snow", "night"] and animate.read_moods(None) == []


def test_explained_recipe_is_the_same_recipe():
    tomllib = pytest.importorskip("tomllib")
    recipe = animate.suggest(disc_on_dark(), {"title": 'A "ball" # not a comment', "file": "x.jpg"})
    text = animate.explain(recipe)
    assert "# Layers" in text and "# Camera" in text
    assert tomllib.loads(text) == recipe


def test_palettes_keep_subject_and_ground_apart():
    for name, p in palettes.PALETTES.items():
        gap = abs((palettes.hue_of(p["subject"][1]) - palettes.hue_of(p["ground"][1]) + 180) % 360 - 180)
        assert gap > 30, name
    assert set().union(*palettes.MOODS.values()) <= set(palettes.PALETTES)


# ---------------------------------------------------------------- with a graphics card


@pytest.fixture(scope="module")
def gpu():
    from glyphflight import engine

    try:
        return engine.gpu()
    except Exception as error:
        pytest.skip(f"no OpenGL here: {error}")


def make(change=None, size=SMALL, **extra):
    recipe = copy.deepcopy(ball_recipe())
    recipe["_picture"] = disc_on_dark()
    recipe.update(extra)
    if change:
        change(recipe)
    return animate.ArtScene(recipe, size)


def test_every_layer_loops_exactly_and_depends_on_n_only(gpu):
    layers = [{"type": kind, "strength": 1.0, "area": "all"} for kind in animate.LAYERS]
    scene = make(layer=layers)
    n = scene.count
    assert n % 75 == 0
    first = scene.frame(0).copy()
    assert first.shape == (150, 240, 3) and first.dtype == np.uint8
    scene.frame(37)
    assert np.array_equal(scene.frame(0), first)
    assert np.array_equal(scene.frame(n), first)
    step = lambda a, b: np.abs(scene.frame(a).astype(int) - scene.frame(b)).mean()  # noqa: E731
    seam, usual = step(n - 1, 0), np.mean([step(k, k + 1) for k in (10, 40, 90)])
    assert usual > 0 and seam < 3 * usual + 0.5


def test_polygons_and_bad_values(gpu):
    square = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.6], [0.1, 0.6]]
    scene = make(masks={"subject": square})
    m = scene.analysis.masks["subject"]
    h, w = m.shape
    assert m[int(0.3 * h), int(0.25 * w)] > 0.9 and m[int(0.8 * h), int(0.8 * w)] < 0.1
    for change in (
        lambda r: r["look"].update(palette="ember-and-rian"),
        lambda r: r.update(layer=[{"type": "fogg"}]),
        lambda r: r.update(layer=[{"type": "mist", "area": "nowhere"}]),
        lambda r: r.update(masks={"subject": [[0, 0], [1, 1]]}),
        lambda r: r.update(camera=[{"at": 0, "x": 0.5}]),
        lambda r: r["art"].update(crop=[0.5, 0, 0.4, 1]),
    ):
        with pytest.raises(GlyphflightError):
            make(change)


def test_camera_is_closed_and_stays_inside(gpu):
    keys = [dict(at=0, x=-1, y=0.5, zoom=1), dict(at=0.5, x=2, y=0.1, zoom=2)]
    scene = make(camera=keys)
    views = np.array([scene.view(n) for n in range(scene.count + 1)])
    assert np.allclose(views[0], views[-1])
    assert (views[:, 0] - views[:, 2] / 2 > -0.01).all() and (views[:, 0] + views[:, 2] / 2 < 1.01).all()
    assert np.abs(np.diff(views[:, 0])).max() < 0.05


def test_suggested_camera_keeps_the_subject_in_sight():
    a, recipe = animate.analyse(disc_on_dark()), ball_recipe()
    x0, y0, x1, y1 = a.subject_box
    aspect = a.picture.shape[1] / a.picture.shape[0] / 1.6
    for stop in recipe["camera"]:
        w, h = min(1, 1 / aspect) / stop["zoom"], min(1, aspect) / stop["zoom"]
        seen_x = min(stop["x"] + w / 2, x1) - max(stop["x"] - w / 2, x0)
        seen_y = min(stop["y"] + h / 2, y1) - max(stop["y"] - h / 2, y0)
        assert seen_x > 0.9 * (x1 - x0) and seen_y > 0.9 * (y1 - y0)
    assert max(s["zoom"] for s in recipe["camera"]) <= 1.15 * recipe["camera"][0]["zoom"]


def test_tall_figures_keep_their_heads():
    """A figure taller than the screen is framed from the top, or around the point somebody marked."""
    import numpy as np

    from glyphflight.animate import suggest

    tall = np.zeros((1200, 800, 3), "u1") + 12
    tall[60:1150, 250:550] = np.random.default_rng(1).integers(90, 230, (1090, 300, 3))
    low = max(stop["y"] for stop in suggest(tall)["camera"])
    assert low < 0.5
    marked = suggest(tall, {"title": "x", "aim": [0.5, 0.8]})["camera"]
    assert min(stop["y"] for stop in marked) > 0.6


def test_a_round_thing_in_a_tall_picture_is_centred():
    from types import SimpleNamespace

    box = (0.05, 0.4, 0.95, 0.61)  # 270 by 273 pixels
    a = SimpleNamespace(picture=np.zeros((1300, 300, 3)), land=False, plain=False, subject_box=box, focus=[(0.5, 0.5, 1.0)], crop=(0, 0, 1, 1))
    assert all(abs(stop["y"] - 0.505) < 0.03 for stop in animate._path(a, True))
    a.subject_box = (0.3, 0.1, 0.7, 0.9)  # somebody standing: the head stays in view
    assert all(stop["y"] < 0.4 for stop in animate._path(a, True))


def test_a_picture_that_reaches_its_edges_fills_the_screen():
    """Black beside the picture is fine around a lone subject, and looks like a mistake around anything else."""
    from types import SimpleNamespace

    mask = np.zeros((400, 400), "f4")
    mask[100:300, 100:300] = 1
    a = SimpleNamespace(
        picture=np.zeros((400, 400, 3)), land=False, plain=True, masks={"subject": mask}, subject_box=(0, 0, 1, 1), focus=[(0.5, 0.5, 1.0)], crop=(0, 0, 1, 1)
    )
    assert min(stop["zoom"] for stop in animate._path(a, True)) < 1
    mask[250:300] = 1  # ground that runs out of the picture on both sides
    assert min(stop["zoom"] for stop in animate._path(a, True)) >= 1
    mask[250:300, :100] = mask[250:300, 300:] = 0
    a.plain = False
    assert min(stop["zoom"] for stop in animate._path(a, True)) >= 1


def test_snow_is_not_a_white_wall():
    rng = np.random.default_rng(0)
    snow = np.clip(0.9 + rng.normal(0, 0.05, (600, 900, 1)), 0, 1).repeat(3, 2).astype("f4")
    snow[250:350, 400:500] = 0.1
    calm = animate._calm_glare(snow, 0.9)
    assert calm[:200].mean() < 0.45 * snow[:200].mean()
    assert calm[:200, :, 2].mean() > calm[:200, :, 0].mean()  # and it is cool
    beside, away = calm[300, 510:530].mean(), calm[300, 700:850].mean()
    assert beside < 1.35 * away  # no halo around the dark figure
    dark = np.full((600, 900, 3), 0.15, "f4")
    assert np.allclose(animate._calm_glare(dark, 0.9), dark, atol=0.02)


def test_grey_pictures_get_a_warm_subject_on_cool_ground():
    """A black and white photo: the figure turns warm, what surrounds it cool."""
    rng = np.random.default_rng(2)
    grey = np.clip(70 + rng.normal(0, 8, (500, 800)), 0, 255)
    y, x = np.mgrid[0:500, 0:800]
    disc = np.hypot(x - 400, y - 250) < 130
    grey[disc] = np.clip(200 + 25 * np.sin(x[disc] / 6), 0, 255)
    a = animate.analyse(np.repeat(grey[..., None], 3, 2).astype("u1"), ground="dark")
    ground, front, alpha = animate.paint(a, {"palette": "natural", "own_colour": 1.0})
    alpha = np.broadcast_to(alpha, front.shape[:2])
    whole = front * alpha[..., None] + ground * (1 - alpha[..., None])
    h, w = whole.shape[:2]
    middle, corner = whole[h * 2 // 5 : h * 3 // 5, w * 2 // 5 : w * 3 // 5].reshape(-1, 3).mean(0), whole[: h // 5, : w // 5].reshape(-1, 3).mean(0)
    assert corner[2] > corner[0]
    assert middle[0] / middle[2] > 1.2 * corner[0] / corner[2]
