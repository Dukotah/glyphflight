import numpy as np
import pytest

from glyphflight import render, scene
from glyphflight.engine import RUN_UP, GlyphflightError, Lettering, Look, auto_cell

pytestmark = pytest.mark.usefixtures("has_gpu")
SMALL = (480, 300)


def test_any_starting_point_gives_the_same_letters(rings):
    """Parts are rendered separately, so a part's first frame must match its neighbour's film."""
    film = scene.load(rings(), SMALL)
    long, short = Lettering(SMALL, (6, 12)), Lettering(SMALL, (6, 12))
    join = 100
    render.warm_up(long, film, join, 170)
    render.warm_up(short, film, join, RUN_UP)
    for n in range(join, join + 3):
        a, b = render.draw(long, film, n), render.draw(short, film, n)
        assert np.array_equal(long.letters, short.letters)
        assert np.array_equal(a, b)


def test_loop_point_letters_match(rings):
    """Playing over the end arrives at exactly the frame the film began with."""
    film = scene.load(rings(), SMALL)
    total = scene.frame_count(film)
    letters = Lettering(SMALL, (6, 12))
    render.warm_up(letters, film, 0)
    first = render.draw(letters, film, 0)
    render.warm_up(letters, film, total, total)
    assert np.array_equal(first, render.draw(letters, film, total))


@pytest.mark.parametrize("size", [(1920, 1080), (1920, 1200), (2560, 1440), (3840, 2160), (1366, 768), (3440, 1440)])
def test_sizes(size):
    letters = Lettering(size)
    x, y = letters.origin
    assert 0 <= size[0] - letters.cols * letters.cell[0] < letters.cell[0]
    assert 0 <= size[1] - letters.rows * letters.cell[1] < letters.cell[1]
    ramp = np.linspace(0, 1, size[0], dtype=np.float32)
    image = letters.draw(np.broadcast_to(ramp[None, :, None], (size[1], size[0], 3)), 0)
    assert image.shape == (size[1], size[0], 3) and image.dtype == np.uint8
    assert image[:, : size[0] // 8].mean() < image[:, -size[0] // 8 :].mean() / 3
    if x or y:  # the margin is plain background
        assert image[0, 0].max() < 60


def test_cells_fit_common_screens():
    for size in [(1920, 1080), (1920, 1200), (2560, 1440), (3840, 2160)]:
        cell = auto_cell(size)
        assert size[0] % cell[0] == 0 and size[1] % cell[1] == 0


def test_uint8_float_and_other_sizes_are_accepted():
    picture = np.random.default_rng(0).integers(0, 256, (300, 480, 3)).astype(np.uint8)
    a = Lettering(SMALL).draw(picture, 0)
    b = Lettering(SMALL).draw(picture.astype(np.float32) / 255, 0)
    assert np.array_equal(a, b)
    assert Lettering(SMALL).draw(np.zeros((90, 200, 3), np.uint8), 0).shape == (300, 480, 3)


def test_dark_is_empty_and_shapes_are_followed():
    letters = Lettering(SMALL, (6, 12))
    letters.draw(np.zeros((300, 480, 3), np.float32), 0)
    assert (letters.letters == 0).all()
    y, x = np.mgrid[0:300, 0:480]
    letters.reset()
    letters.draw(np.repeat(((x + y / 2) % 24 < 3)[..., None], 3, 2).astype(np.float32), 0)
    used = "".join(letters.chars[k] for k in letters.letters.ravel())
    assert used.count("/") > 5 * max(1, used.count("\\"))


def test_over_puts_readable_text():
    letters = Lettering(SMALL, (6, 12))
    mask = np.zeros((letters.rows, letters.cols), bool)
    index = np.zeros_like(mask, int)
    mask[3, 4:6], index[3, 4:6] = True, [letters.glyph("H"), letters.glyph("i")]
    image = letters.draw(np.zeros((300, 480, 3)), 0, over=(mask, index, np.ones((letters.rows, letters.cols, 3))))
    assert image[36:48, 24:36].max() > 200 and image[100:].max() < 30


def test_look_explains_typos():
    assert Look.from_dict({"sharp": 2, "ground": [1, 2, 3], "palette": ["x"]}).ground == (1, 2, 3)
    with pytest.raises(GlyphflightError, match="Did you mean 'gamma'"):
        Look.from_dict({"gama": 1})


def test_flow_follows_strokes():
    from glyphflight.flow import field

    y, x = np.mgrid[0:120, 0:120]
    stripes = np.repeat(((x + y) // 6 % 2 * 255).astype(np.uint8)[..., None], 3, 2)
    v = field(stripes, np.dstack([np.ones((120, 120)), np.zeros((120, 120))]))[30:90, 30:90].mean((0, 1))
    assert v[0] > 0.5 and v[1] < -0.5  # along the stripe, not straight along the guide
