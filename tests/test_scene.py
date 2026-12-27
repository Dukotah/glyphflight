import numpy as np
import pytest

from glyphflight import scene
from glyphflight.engine import GlyphflightError


def test_recipe_round_trip(tmp_path):
    (tmp_path / "art.jpg").write_bytes(b"x")
    recipe = {
        "art": {"file": "art.jpg", "title": 'The "Größe" of C:\\new\ttab', "year": "1801"},
        "look": {"sharp": 1.5, "ground": [4, 5, 9], "palette": [[0.1, 0.2, 0.3], [1, 1, 1]]},
        "motion": {"seconds": 60, "fps": 30, "mood": "storm"},
        "layer": [{"type": "flow", "strength": 0.5, "area": [[0, 0], [1, 0.5]]}, {"type": "rain", "on": True}],
        "camera": [{"at": 0.0, "x": 0.5, "y": 0.5, "zoom": 1.1}],
    }
    path = scene.write_recipe(recipe, tmp_path / "storm" / ".." / "storm.toml")
    back = scene.read_recipe(path)
    assert back["name"] == "storm" and back["art"]["file"] == str(tmp_path / "art.jpg")
    assert back["art"]["title"] == recipe["art"]["title"]
    for part in ("look", "motion", "layer", "camera"):
        assert back[part] == recipe[part]


def test_recipe_errors(tmp_path):
    (tmp_path / "a.toml").write_text("[motion]\nseconds = 5\n")
    with pytest.raises(GlyphflightError, match=r"\[art\]"):
        scene.read_recipe(tmp_path / "a.toml")
    (tmp_path / "b.toml").write_text("[art\n")
    with pytest.raises(GlyphflightError, match="not a valid recipe"):
        scene.read_recipe(tmp_path / "b.toml")
    (tmp_path / "c.toml").write_text('[art]\nfile = "gone.jpg"\n')
    with pytest.raises(GlyphflightError, match="missing"):
        scene.read_recipe(tmp_path / "c.toml")
    with pytest.raises(GlyphflightError, match="no file or recipe"):
        scene.load("no-such-thing")


def test_notepad_byte_order_mark(tmp_path):
    (tmp_path / "a.toml").write_bytes(b"\xef\xbb\xbf" + b'[art]\nurl = "https://example.org/a.jpg"\n')
    assert scene.read_recipe(tmp_path / "a.toml")["art"]["url"]


def test_tidy_loop():
    assert scene.tidy_loop(61) == 60 and scene.tidy_loop(0.1) == 2.5 and scene.tidy_loop(10, 25) == 9


def test_prototype_style_scene(tmp_path, has_gpu):
    (tmp_path / "note.txt").write_text("0.5")
    (tmp_path / "old.py").write_text(
        "from fine import *; import flow, video\n"
        "S = S_('old', 5, sharp=2.0, crf=22)\n"
        "level = float(open('note.txt').read())\n"
        "sh = Shader('uniform float t;void main(){o=vec4(vec3(vn(scr()*5.)*t),1);}', (W, H), 1200, 'f1')\n"
        "def frame(n): return sh(t=level + .2 * np.sin(2 * np.pi * n / S.N))[..., :3]\n"
        "if __name__ == '__main__': main(S, frame)\n"
    )
    old = scene.load(tmp_path / "old.py", (960, 600))
    assert (old.name, old.loop, old.look.sharp, old.look.crf) == ("old", 5, 2.0, 22)
    assert old.frame(3).shape == (1200, 1920, 3) and np.array_equal(old.frame(3), old.frame(3))


def test_saved_recipe_keeps_its_comments_and_values(tmp_path):
    import glob
    import os
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    from glyphflight import scene

    source = sorted(glob.glob(os.path.join(os.path.dirname(scene.__file__), "recipes", "*.toml")))[0]
    with open(source, "rb") as f:
        recipe = tomllib.load(f)
    text = scene.write_recipe(recipe, tmp_path / "recipe.toml").read_text(encoding="utf-8")
    assert tomllib.loads(text) == recipe
    assert "#" in text
