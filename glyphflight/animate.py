"""Turn any picture into a living scene.

    recipe = suggest(rgb, art)            # look at the picture, write down every decision
    scene = ArtScene(recipe, (1920, 1200))
    scene.frame(0)                        # uint8 height x width x 3; frame(n) depends on n only

Everything automatic can be overruled in the recipe: crop, ground, masks (as polygons), palette,
layers and camera. `explain(recipe)` gives the recipe as TOML with a comment on every choice.
"""

from __future__ import annotations

import difflib
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np

from . import animate_palettes as palettes
from . import animate_shader, flow
from .animate_analyse import Analysis, _mood_from_words, analyse, blur, lab, shrink, smooth
from .engine import DEFAULT_SIZE, FORGET, GlyphflightError, Look, Shader, Texture
from .scene import check_motion

__all__ = ["Analysis", "ArtScene", "analyse", "explain", "suggest", "MOODS"]

f4 = np.float32
MOODS = tuple(palettes.MOODS)
LAYERS = ("flow", "mist", "rain", "snow", "embers", "stars", "lightning", "glow", "water", "pulse", "breathe")
KNOWN_MASKS = ("subject", "sky", "water", "fire", "blank")  # each also with add_ or cut_ in front
SIDE = 2000  # longest side kept of the source picture
SURE = 0.35  # from this confidence on, the subject gets a layer of its own
LOOK = dict(sharp=2.0, gamma=0.92, ink=1.05, lift=1.3, sat=1.45, black=0.02, pop=1.3)
HOT = {"snow": (1.0, 1.0, 1.1), "fire": (1.5, 0.62, 0.14), "gold": (1.4, 0.85, 0.30)}


# ---------------------------------------------------------------- deciding


def _seed(picture):
    return int(hashlib.sha1(shrink(picture, 32).tobytes()).hexdigest()[:8], 16)


def _get(art, key):
    value = art.get(key) if isinstance(art, dict) else getattr(art, key, None)
    return value if value not in ("", None) else None


def read_moods(mood):
    """None, "storm", "storm night" or ["storm", "night"] -> the moods we know, in order."""
    if mood is None:
        return []
    words = [mood] if isinstance(mood, str) else list(mood)
    words = [w for word in words for w in str(word).lower().replace(",", " ").replace("+", " ").split()]
    return list(dict.fromkeys(w for w in words if w in MOODS))


def check_moods(mood):
    """Say so when a mood is misspelt, rather than quietly ignoring it."""
    words = [mood] if isinstance(mood, str) else list(mood or ())
    for word in (w for item in words for w in str(item).lower().replace(",", " ").replace("+", " ").split()):
        if word not in MOODS:
            raise _near(word, MOODS, "mood")


def suggest(img, art=None, mood=None, seconds=90):
    """A complete recipe for a picture (RGB uint8).

    art: an Art from find.py, a dict, or None. mood: None, one of MOODS or several of them;
    unknown words are ignored. A mood that was asked for is made plain to see.
    """
    title = str(_get(art, "title") or "") if art is not None else ""
    a = analyse(img, title, ground=_get(art, "ground") if art is not None else None)
    asked = read_moods(mood)
    moods = asked or [a.mood]
    sure = a.confidence
    seed = _seed(a.picture)
    about = {}
    if art is not None:
        for key in ("file", "url", "title", "artist", "year", "license", "license_url", "page", "source", "credit"):
            value = _get(art, key) or (_get(art, "image_url") if key == "url" else None)
            if value is not None:
                about[key] = str(value) if isinstance(value, Path) else value
    about["crop"] = list(a.crop)
    about["ground"] = "line" if a.kind == "line" else "paper" if a.light else "dark"
    recipe = {"art": about}

    # Colour. Vivid pictures whose subject and ground already differ keep their own hues.
    hs, hg = a.hues["subject"], a.hues["ground"]
    apart = abs((hs[0] - hg[0] + 180) % 360 - 180)
    vivid = a.colourful > 0.42 and a.kind != "line"
    if a.plain:
        vivid = a.colourful > 0.3 and a.kind != "line"
    palette = palettes.choose(moods, hs[0], hs[1] if a.kind != "line" else 0, seed, bool(asked))
    own = 0.0 if a.kind == "line" else round(float(np.clip(a.colourful * 1.3 - 0.1, 0, 0.6)), 2)
    if asked:
        own = 0.9 if a.kind == "space" and a.colourful > 0.3 else min(own, 0.45)
    elif vivid and (a.plain or apart > 35 or sure["subject"] < SURE or a.colourful > 0.55):
        palette, own = "natural", 1.0
    recipe["look"] = {**LOOK, "palette": palette, "own_colour": own, "ground_light": _dusk(moods, bool(asked))}
    recipe["masks"] = {"subject": "auto"}
    recipe["motion"] = {"seconds": _tidy(seconds, 30), "fps": 30, "mood": moods[0] if len(moods) == 1 else moods}

    # Motion: something for the subject, something for the ground, weather for the mood.
    split = sure["subject"] >= SURE
    layer = lambda kind, strength, area: layers.append({"type": kind, "strength": round(strength, 2), "area": area})  # noqa: E731
    layers = []
    layer("flow", 1.0 if split else 0.7, "ground" if split else "calm")
    layer("breathe", 1.0 if split else 0.45, "subject" if split else "busy")
    layer("pulse", 1.0, "all")
    if sure["water"] > 0.45:
        layer("water", 1.0, "water")
    if sure["fire"] > 0.4:
        layer("glow", 1.0, "fire")
    sky = "sky" if sure["sky"] > 0.35 else "ground" if split else "all"
    weather = sky if not asked else "ground" if split else "all"
    much = 1.35 if asked else 0.85  # what was asked for has to show
    if "storm" in moods:
        if asked or _mood_from_words(title) == "storm":  # a dark sky alone is no reason for rain
            layer("rain", 1.0 * much, "all")
        layer("lightning", 0.9 * much, weather)
    if "snow" in moods:
        layer("snow", 0.95 * much, "all")
    if "fire" in moods:
        layer("embers", 1.0 * much, "all")
        if asked and sure["fire"] <= 0.4:
            layer("glow", 0.6, "highlights")
    elif "gold" in moods:
        layer("embers", 0.55 * much, "all")
    if "night" in moods:
        layer("stars", 0.9 * much, "ground" if split else "calm")
    if "sea" in moods and asked and sure["water"] <= 0.45:
        layer("water", 1.0, "ground" if split else "calm")
    haze = max({"mist": 1.3, "storm": 0.9, "sea": 0.9, "fire": 0.8, "gold": 0.7, "snow": 0.7, "night": 0.5}[m] for m in moods)
    layer("mist", haze * (1.2 if asked else 1.0) * (0.6 if a.kind == "space" and not asked else 1.0), weather if "mist" not in moods else "ground" if split else "all")
    recipe["layer"] = layers
    recipe["camera"] = _path(a, split, _get(art, "aim") if art is not None else None)
    return recipe


def _dusk(moods, asked):
    """How bright the ground may be: night and storm darken it, most of all when asked for."""
    light = min({"night": 0.62, "storm": 0.8, "fire": 0.85}.get(m, 1.0) for m in moods)
    return round(light if asked else (1 + light) / 2, 2)


def _floats(a, ratio):
    """Is the subject surrounded by nothing, so that black beside the picture would not show as a cut?"""
    if not a.plain:
        return False
    m = a.masks["subject"]
    edges = (m[:, 2:8], m[:, -8:-2]) if ratio < 1 else (m[2:8], m[-8:-2])
    return max(float((edge > 0.3).mean()) for edge in edges) < 0.06


def _path(a, split, aim=None):
    """Four stops of a slow closed walk: wide, a little closer, wide, a little closer. The subject stays in sight.

    aim: the point of the whole picture that matters most, when somebody has looked at it.
    """
    H, W = a.picture.shape[:2]
    ratio = W / H / 1.6  # below 1: taller than the screen
    cover = np.array([min(1.0, 1 / ratio), min(1.0, ratio)])  # what zoom 1 shows
    land = split and a.land
    low, high = (np.array(a.subject_box[:2]), np.array(a.subject_box[2:])) if split else (np.full(2, 0.03), np.full(2, 0.97))
    if split:  # the guess may have missed a horn or a tail
        low, high = np.maximum(low - 0.05, 0), np.minimum(high + 0.05, 1)
    if land:  # land runs out of the picture anyway: go by its height, with sky above
        far = float(np.clip(cover[1] / ((high - low)[1] * 1.3), 1.0, 1.2))
    else:
        far = float(np.clip((cover / (high - low)).min(), 0.6 if split else 0.7, 1.2))
        if not _floats(a, ratio) or far > 0.94:
            far = max(far, 1.03)  # fill the screen; only a subject on empty ground may float in black
    first = np.array(a.focus[0][:2])
    if aim is not None:
        x0, y0, x1, y1 = a.crop
        first = np.clip([(aim[0] - x0) / (x1 - x0), (aim[1] - y0) / (y1 - y0)], 0.02, 0.98)
    others = [p for p in a.focus[1:]]
    second = np.array(max(others, key=lambda p: p[2] * (0.35 + np.hypot(p[0] - first[0], (p[1] - first[1]) / ratio)))[:2]) if others else first

    upright = not split or (a.subject_box[3] - a.subject_box[1]) * H > 1.25 * (a.subject_box[2] - a.subject_box[0]) * W

    def stop(at, towards, pull, zoom):
        view = cover / zoom
        middle = (low + high) / 2
        want = middle + (towards - middle) * pull
        spare = 0.02 * (high - low)  # this much of the subject may leave the frame
        a0, a1 = high - view / 2 - spare, low + view / 2 + spare
        fits = a0 <= a1
        centre = np.where(fits, np.clip(want, np.minimum(a0, a1), np.maximum(a0, a1)), np.clip(first * 0.7 + want * 0.3, np.minimum(a0, a1), np.maximum(a0, a1)))
        centre = np.clip(centre, first - view * 0.36, first + view * 0.36)  # the best part never leaves
        if aim is not None:
            centre = np.clip(centre, first - view * [0.2, 0.12], first + view * [0.2, 0.16])
        elif not land and high[1] - low[1] > view[1] and upright:
            # Taller than the screen: what stands upright has its face at the top, and that must not be cut off.
            centre[1] = min(centre[1], low[1] + view[1] * 0.5 + 0.12 * (high[1] - low[1] - view[1]))
        return dict(at=at, x=round(float(centre[0]), 3), y=round(float(centre[1]), 3), zoom=round(float(zoom), 3))

    near = 1.10 if land or not split else 1.06
    return [stop(0.0, first, 0.15, far), stop(0.27, first, 0.6, far * near), stop(0.52, second, 0.2, far), stop(0.77, second, 0.6, far * (0.3 + 0.7 * near))]


# ---------------------------------------------------------------- painting


def _crisp(y, unit, amount=1.0):
    """Local contrast at two scales; large bright areas give way to what is drawn on them."""
    soft = blur(y, 0.6 * unit)
    b1, b2 = _wide(soft, 9 * unit), _wide(soft, 2.6 * unit)
    gain = 1 + amount * (1.3 * (soft - b1) / (b1 + 0.12) + 1.0 * (soft - b2) / (b2 + 0.12))
    return np.clip(y * np.clip(gain, 0.12, 2.4), 0, 1)


def busy_at(y, unit):
    """How much drawing there is around each point."""
    return _wide(np.abs(y - _wide(y, 4 * unit)), 9 * unit)


def _wide(a, s):
    """A large blur, cheaply."""
    k = max(1, int(s / 4))
    if k == 1:
        return blur(a, s)
    h, w = a.shape[:2]
    small = cv2.resize(a, (max(4, w // k), max(4, h // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(blur(small, s / k), (w, h), interpolation=cv2.INTER_LINEAR)


def _fill(picture, hole):
    """Continue the ground behind the subject (pull and push through a pyramid)."""
    keep = (1 - hole)[..., None].astype(f4)
    levels = [(picture * keep, keep)]
    while min(levels[-1][0].shape[:2]) > 4:
        c, k = levels[-1]
        size = max(1, c.shape[1] // 2), max(1, c.shape[0] // 2)
        k2 = cv2.resize(k, size, interpolation=cv2.INTER_AREA)
        levels.append((cv2.resize(c, size, interpolation=cv2.INTER_AREA), k2[..., None] if k2.ndim == 2 else k2))
    c, k = levels[-1]
    out = c / np.maximum(k, 1e-4)
    for c, k in reversed(levels[:-1]):
        up = cv2.resize(out, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = c + up * (1 - np.minimum(k, 1)) if k is levels[0][1] else np.where(k > 1e-3, c / np.maximum(k, 1e-3), 0) * np.minimum(k, 1) + up * (1 - np.minimum(k, 1))
    return out


def _calm_glare(colour, unit, limit=0.46):
    """Snow, sails and pale skies: large bright areas become dim and cool, and keep their drawing and small lights."""
    bright = colour.max(2)
    small = shrink_to(bright, 500)  # close dark figures first, or a bright halo stays around them
    size = max(3, int(26 * unit * small.shape[1] / bright.shape[1])) | 1
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    around = _wide(cv2.resize(closed, bright.shape[::-1], interpolation=cv2.INTER_LINEAR), 14 * unit)
    pale = 1 - smooth((bright - colour.min(2)) / np.maximum(bright, 0.05), 0.15, 0.55)
    over = np.maximum(around / limit, 1)
    dim = over ** -(0.35 + 0.55 * pale)
    spark = np.clip(bright / np.maximum(around, 0.05), 0.4, 1.7) ** (0.9 * smooth(over, 1.0, 1.8))
    cool = (pale * smooth(over, 1.0, 1.8))[..., None]
    tinted = bright[..., None] * np.array([0.55, 0.80, 1.0], f4)
    return (colour * (1 - 0.7 * cool) + tinted * 0.7 * cool) * (dim * spark)[..., None]


def paint(a: Analysis, look: dict):
    """Colour the picture for black. Returns (ground rgb, subject rgb, subject alpha), float32 0..1."""
    pic = a.picture
    if max(pic.shape[:2]) > SIDE:
        pic = shrink(pic, SIDE)
    h, w = pic.shape[:2]
    unit = max(h, w) / 1000
    up = lambda m: cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731
    void, blank, subject = up(a.masks["void"]), up(a.masks["blank"]), up(a.masks["subject"])
    sal = _wide(up(a.masks["saliency"]), 8 * unit)
    valid = up(a.masks["void"])[::4, ::4] < 0.5
    split = a.confidence["subject"] >= SURE
    rgb = pic.astype(f4) / 255
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    paper = np.array(a.paper, f4) / 255

    if a.light:
        light = cv2.dilate(shrink_to(y, 400), np.ones((17, 17)))  # how bright the paper is, place by place
        bed = cv2.resize(blur(light, 14), (w, h), interpolation=cv2.INTER_LINEAR)
        low = np.percentile(y[::4, ::4][valid], 1.0)
        y = np.clip((y - low) / np.maximum(bed * 0.97 - low, 0.1), 0, 1)
    else:
        low, high = np.percentile(y[::4, ::4][valid], (0.8, 99.6))
        y = np.clip((y - low) / max(high - low, 0.05), 0, 1)
        middle = np.median(y[::4, ::4][valid])
        lift = float(np.clip(np.log(0.30) / np.log(np.clip(middle, 0.02, 0.9)), 0.55, 1.7))
        y = y ** (max(lift, 0.85) if a.kind == "space" else lift)
    ink = 1 - y

    # How much is going on here? Large even areas sink towards black so that the drawing stands out.
    busy = smooth(busy_at(y, unit), 0.008, 0.045)
    colours = lab((rgb * 255).clip(0, 255).astype("u1"))
    neutral = lab(paper[None, None] * 255)[0, 0] if a.light else np.zeros(3, f4)
    tint = np.hypot(colours[..., 1] - neutral[1], colours[..., 2] - neutral[2])
    lively = np.maximum(busy, smooth(tint, 26, 52))
    value = _wide(y, 5 * unit)

    if a.kind == "line":
        # The value the engraver meant at each place: hatching seen from a step back.
        value = _wide(y, 4.5 * unit)
        low, high = np.percentile(value[::4, ::4][valid], (12, 96))
        value = np.clip((value - low) / max(high - low, 0.12), 0, 1)
        # Half-close the eyes so that hatching becomes grey, let them adapt, then sharpen what is left.
        grey = blur(y, 0.9 * unit)
        room = _wide(grey, 40 * unit)
        grey = np.clip(grey * (0.42 / (0.12 + room)) ** 0.5, 0, 1)
        middle = np.clip(np.median(grey[::4, ::4][valid]), 0.02, 0.9)
        grey = grey ** float(np.clip(np.log(0.42) / np.log(middle), 0.45, 1.25))  # dark prints need lifting
        fine = _crisp(grey, unit, 0.9)
        front = fine * (0.48 + 0.24 * value) + 0.16 * smooth(value, 0.80, 1.0) * fine**2
        back = np.clip(np.clip(ink, 0, 1) ** 1.05 * (1.15 if a.sparse else 0.8), 0, 1)
        if not split:  # no cut-out: a light sheet glows by its lines, a dark one by its lights
            if a.sparse:  # where lines crowd finer than letters, bring out the shapes they build
                near, far = blur(ink, 1.6 * unit), _wide(ink, 9 * unit)
                crowded = smooth(far, 0.18, 0.40)
                back = np.clip(back * (1 + crowded * np.clip(2.4 * (near - far) / (far + 0.1), -0.85, 0.6)), 0, 1)
            front = back = np.minimum(back, 0.40 + 0.35 * back) if a.sparse else front
    elif a.light:
        tone = _crisp(y, unit)
        around = _wide(y, 7 * unit)
        shine = smooth(y - around, 0.02, 0.30) * smooth(y, 0.55, 0.95)
        tone = tone * (0.46 + 0.20 * lively + 0.34 * shine)
        coloured = np.clip(np.maximum(smooth(tint, 5, 26), smooth(ink, 0.10, 0.45)), 0, 1)
        front = tone * (0.75 + 0.25 * np.maximum(lively, coloured))
        back = coloured * (0.30 + 0.70 * np.maximum(tone, 0.55 * smooth(ink, 0.3, 0.9))) * (0.45 + 0.55 * lively)
        if not split:
            front = back
    else:
        # Let the eye adapt: deep shadows and bright passages both keep their drawing.
        room = _wide(y, 55 * unit)
        y = np.clip(y * (0.30 / (0.10 + room)) ** 0.42, 0, 1)
        tone = _crisp(y, unit)
        tone = np.clip(tone * (0.85 + 0.45 * smooth(tint, 22, 50)), 0, 1)  # colour is light too
        front = tone * (0.62 + 0.38 * lively)
        back = tone * (0.34 + 0.56 * lively)
        if not split:
            front = back = tone * (0.45 + 0.60 * lively)
    clear = 1 - blank
    back = back * (clear if a.light else 1)
    if not split:
        front = front * (clear if a.light else 1)

    name = look.get("palette", "natural")
    own = float(look.get("own_colour", 1.0 if name == "natural" else 0.3))
    colour = palettes.PALETTES.get(name)
    # The picture's own hue at the new tone.
    base = rgb / np.maximum(paper, 0.2) if a.light else rgb
    grey = base.mean(2, keepdims=True)
    base = np.clip(grey + (base - grey) * 1.5, 0.0, None)
    base = blur(base, 0.8 * unit)
    pure = base / np.maximum(base.max(2, keepdims=True), 0.04)
    natural_front, natural_back = pure * front[..., None], pure * back[..., None]
    dusk = float(look.get("ground_light", 1.0))
    if colour is None:
        s, g = natural_front, natural_back
        if not a.light:  # greys and browns take sides: what matters turns warm, what surrounds it cool
            dull = (1 - smooth(tint, 8, 30))[..., None] * (0.65 + 0.25 * (1 - smooth(a.colourful, 0.15, 0.4)))
            alone = split and not a.plain  # cut out from darkness, the "subject" is ground and all
            lead = np.ones_like(sal) if alone else np.clip(smooth(sal, 0.3, 0.85) * 0.7 + smooth(value, 0.5, 0.85) * 0.4, 0, 1)
            sun, shade = np.array([1.0, 0.76, 0.46], f4), np.array([0.30, 0.56, 1.0], f4)
            s = s * (1 - dull) + front[..., None] * (sun * lead[..., None] + shade * (1 - lead[..., None])) * dull
            g = g * (1 - dull) + back[..., None] * shade * dull if split else s
    else:
        if split:
            s, g = palettes.ramp(colour["subject"], front), palettes.ramp(colour["ground"], back * 0.86)
            if a.plain or a.land:  # nothing behind it to carry the second hue: the subject's quiet parts do
                lead = np.clip(smooth(sal, 0.15, 0.55) + 0.5 * smooth(value, 0.55, 0.9), 0, 1)[..., None]
                if a.land:  # from warm light on the skyline to a cold foreground
                    down = np.linspace(0, 1, h, dtype=f4)[:, None, None]
                    lead = 1 - (1.25 - 0.45 * dusk) * smooth(down, a.horizon, a.horizon + 0.75 * (1 - a.horizon) + 0.15)
                    lead = np.clip(lead, 0.08, 1)
                s = s * lead + palettes.ramp(colour["ground"], front) * (1 - lead) * (0.4 + 0.6 * dusk)
        else:
            # one layer: shade in the ground's hue, light and points of interest in the subject's
            by_value = a.kind == "line" and not a.sparse
            warm = np.clip((smooth(value, 0.35, 0.75) if by_value else smooth(_wide(front, 5 * unit), 0.10, 0.45)) * 0.75 + smooth(sal, 0.35, 0.9) * 0.45, 0, 1)[..., None]
            s = palettes.ramp(colour["subject"], front) * warm + palettes.ramp(colour["ground"], front * 0.9) * (1 - warm) * dusk
            g = s
        vivid = np.clip(smooth(tint, 14, 40) * own * 1.5, 0, 1)[..., None]
        s = s * (1 - vivid) + natural_front * vivid
        g = g * (1 - vivid * 0.7) + natural_back * vivid * 0.7
        if a.kind != "line":  # the one strongest colour of the subject becomes the accent
            hue = np.degrees(np.arctan2(colours[..., 2], colours[..., 1]))
            odd = np.abs((hue - a.hues["subject"][0] + 180) % 360 - 180)
            spot = (smooth(tint, 30, 50) * smooth(odd, 35, 60))[..., None] * (1 - own)
            s = s * (1 - spot) + np.array(colour["accent"], f4) * (0.25 + front[..., None]) * spot

    g, s = _calm_glare(g, unit), _calm_glare(s, unit)
    if split:
        g = g * dusk
    else:
        g = s = s * (1 - vivid * (1 - dusk) * 0.6) if colour is not None else s
    # A dark breath around the subject keeps its outline readable.
    alpha = subject if split else np.zeros_like(subject)
    if split:
        near = _wide(alpha, 16 * unit)
        g = g * (1 - 0.55 * smooth(near, 0.05, 0.6))[..., None]
        hole = cv2.dilate(shrink_to(alpha, 1200), np.ones((9, 9)))
        small = cv2.resize(g, (hole.shape[1], hole.shape[0]), interpolation=cv2.INTER_AREA)
        filled = cv2.resize(_fill(small, (hole > 0.08).astype(f4)), (w, h), interpolation=cv2.INTER_LINEAR)
        inside = cv2.resize(blur((hole > 0.08).astype(f4), 1), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        g = g * (1 - inside) + filled * inside
    keep = (1 - void)[..., None]
    return np.clip(g * keep, 0, 1), np.clip(s * keep, 0, 1), alpha * (1 - void)


def shrink_to(m, side):
    k = min(1.0, side / max(m.shape))
    return cv2.resize(m, (round(m.shape[1] * k), round(m.shape[0] * k)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- the scene


def _tidy(seconds, fps):
    cycle = FORGET / fps
    return max(1, round(float(seconds) / cycle)) * cycle


def _polygons(value, size, what):
    """Mask from polygons in 0..1 picture coordinates: one [[x, y], ...] or a list of them."""
    w, h = size
    try:
        shapes = [value] if np.ndim(value[0][0]) == 0 else value
        out = np.zeros((h, w), "u1")
        for shape in shapes:
            points = np.array(shape, float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError
            cv2.fillPoly(out, [np.round(points * [w, h]).astype(np.int32)], 255)
    except (TypeError, ValueError, IndexError, KeyError) as error:
        raise GlyphflightError(f"{what} should be a polygon: a list of at least three [x, y] points between 0 and 1.") from error
    return blur(out.astype(f4) / 255, max(w, h) / 500)


def _near(name, options, what):
    close = difflib.get_close_matches(str(name), options, 1)
    hint = f" Did you mean '{close[0]}'?" if close else ""
    return GlyphflightError(f"There is no {what} called '{name}'.{hint} Choose from: {', '.join(options)}.")


def _download(url):
    """A recipe's picture, fetched once and kept in the cache."""
    import time

    from . import find

    path = find._cache("art") / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".jpg")
    if not path.is_file():
        try:
            # Opened with find's limits and saved afresh, so nothing odd is ever kept or decoded twice.
            image = find._open(find._get(url, find.IMAGE_TYPES, find.IMAGE_CAP, time.monotonic() + 180), 6000)
            data = io.BytesIO()
            image.save(data, "JPEG", quality=95, subsampling=0)
            find._write(path, data.getvalue())
        except (OSError, ValueError) as error:
            raise GlyphflightError(f"Could not download the picture {url}: {error}") from error
    return path


def _over_plain(full, image):
    """A see-through picture on plain black, or on white when what is drawn is dark itself."""
    if full is None or full.ndim != 3 or full.shape[2] != 4 or full.shape[:2] != image.shape[:2]:
        return image
    alpha = full[..., 3:].astype(f4) / np.iinfo(full.dtype).max if full.dtype.kind == "u" else np.clip(full[..., 3:], 0, 1).astype(f4)
    if alpha.min() > 0.99:
        return image
    drawn = float((image.mean(2, keepdims=True) * alpha).sum() / max(alpha.sum(), 1))
    return (image * alpha + (255 if drawn < 60 else 0) * (1 - alpha)).astype("u1")


def read_picture(art):
    """The recipe's picture as RGB uint8."""
    if art.get("file"):
        path = Path(art["file"]).expanduser()
    elif art.get("url"):
        path = _download(art["url"])
    else:
        raise GlyphflightError("The recipe's [art] section needs a `file` or a `url`.")
    data = np.fromfile(path, "u1") if path.is_file() else None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data is not None and data.size else None
    if image is not None and path.suffix.lower() in (".png", ".webp", ".tif", ".tiff"):
        image = _over_plain(cv2.imdecode(data, cv2.IMREAD_UNCHANGED), image)
    if image is None:
        raise GlyphflightError(f"Could not read the picture {path}. It may be damaged, or not a JPEG, PNG, WebP, TIFF or BMP.")
    if min(image.shape[:2]) < 32:
        raise GlyphflightError(f"The picture {path.name} is too small ({image.shape[1]}x{image.shape[0]}).")
    if max(image.shape[:2]) > 5 * min(image.shape[:2]):
        raise GlyphflightError(f"The picture {path.name} is too long and thin ({image.shape[1]}x{image.shape[0]}) to fill a screen. Crop it first.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class ArtScene:
    """A picture that moves. Implements the Scene protocol: name, loop, fps, look, credit, frame(n)."""

    def __init__(self, recipe, size=DEFAULT_SIZE):
        self.recipe, self.size = recipe, tuple(int(v) for v in size)
        art, motion = dict(recipe.get("art", {})), dict(recipe.get("motion", {}))
        look = dict(LOOK, **recipe.get("look", {}))
        self.fps = check_motion(motion)
        check_moods(motion.get("mood"))
        self.loop = _tidy(motion.get("seconds", 90), self.fps)
        self.count = int(round(self.loop * self.fps))
        self.name = recipe.get("name") or "".join(c if c.isalnum() else "-" for c in str(art.get("title") or Path(str(art.get("file") or "scene")).stem).lower()).strip("-")[:60]
        self.credit = art.get("credit") or ", ".join(str(art[k]) for k in ("artist", "title", "year", "license") if art.get(k))
        palette = look.get("palette", "natural")
        if palette not in palettes.names():
            raise _near(palette, palettes.names(), "palette")
        self.look = Look.from_dict({k: v for k, v in look.items() if k not in ("palette", "own_colour", "ground_light")})

        picture = recipe.get("_picture")
        picture = read_picture(art) if picture is None else picture
        a = self.analysis = analyse(picture, art.get("title", ""), crop=art.get("crop"), ground=art.get("ground"))
        self._masks(recipe.get("masks", {}))
        layers = recipe.get("layer")
        if layers is None or recipe.get("camera") is None:
            auto = suggest(picture, art, motion.get("mood"), self.loop)
            layers = auto["layer"] if layers is None else layers
        keys = recipe.get("camera") or auto["camera"]
        mood = palettes.leading(read_moods(motion.get("mood")) or [a.mood])

        ground, front, alpha = paint(a, look)
        h, w = a.masks["subject"].shape
        self.aspect = a.picture.shape[1] / a.picture.shape[0]
        areas = {name: np.zeros((h, w), f4) for name in LAYERS}
        strength = dict.fromkeys(LAYERS, 0.0)
        for item in layers:
            kind = item.get("type")
            if kind not in LAYERS:
                raise _near(kind, LAYERS, "layer type")
            power = float(item.get("strength", 1.0))
            if power <= 0:
                continue
            strength[kind] = max(strength[kind], power)
            areas[kind] = np.maximum(areas[kind], self._area(item.get("area", "all"), kind) * power)
        for kind in LAYERS:
            if strength[kind]:
                areas[kind] /= strength[kind]
        self._camera(keys)
        self._build(a, ground, front, alpha, areas, strength, mood, palette)

    def _masks(self, wanted):
        a = self.analysis
        h, w = a.masks["subject"].shape
        for name, value in wanted.items():
            if name not in KNOWN_MASKS and name.partition("_")[2] not in KNOWN_MASKS:
                raise _near(name, KNOWN_MASKS, "mask")
            if value == "auto":
                continue
            if name.startswith(("add_", "cut_")) and name[4:] in a.masks:
                shape = _polygons(value, (w, h), f"[masks] {name}")
                base = a.masks[name[4:]]
                a.masks[name[4:]] = np.maximum(base, shape) if name[0] == "a" else base * (1 - shape)
                a.confidence[name[4:]] = 1.0
            elif value == "none":
                a.masks[name] = np.zeros((h, w), f4)
                a.confidence[name] = 0.0
            else:
                a.masks[name] = _polygons(value, (w, h), f"[masks] {name}")
                a.confidence[name] = 1.0
        a.masks["ground"] = 1 - a.masks["subject"]

    def _area(self, area, kind):
        a, m = self.analysis, self.analysis.masks
        if not isinstance(area, str):
            return _polygons(area, a.size, f"The area of layer '{kind}'")
        if area == "calm":
            return 1 - smooth(blur(m["saliency"], 12), 0.25, 0.75)
        if area == "busy":
            return smooth(blur(m["saliency"], 12), 0.2, 0.7)
        if area not in m:
            raise _near(area, [*m, "calm", "busy"], "area")
        return m[area]

    def _build(self, a, ground, front, alpha, areas, strength, mood, palette):
        h, w = a.masks["subject"].shape
        y, x = np.mgrid[0:h, 0:w].astype(f4)
        unit = max(h, w) / 1000
        split = a.confidence["subject"] >= SURE
        mask = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)

        # Which way the ground drifts: along the horizon in sky and water, in slow eddies elsewhere.
        rng = np.random.default_rng(_seed(a.picture))
        px, py = rng.uniform(0, 2 * np.pi, 2)
        eddy = np.dstack([0.75 + 0.35 * np.sin(y / (95 * unit) + px), 0.42 * np.sin(x / (120 * unit) + y / (210 * unit) + py)])
        lie = np.dstack([0.9 + 0.2 * np.sin(y / (50 * unit)), 0.16 * np.sin(x / (60 * unit))])
        rise = np.dstack([0.25 * np.sin(y / (40 * unit)), np.full_like(x, -0.9)])
        flat = np.clip(areas["water"] + a.masks["sky"] * min(1.0, a.confidence["sky"] * 1.5), 0, 1)[..., None]
        fire = (a.masks["fire"] * min(1.0, a.confidence["fire"]))[..., None]
        guide = eddy * (1 - flat) + lie * flat
        guide = guide * (1 - fire) + rise * fire
        still = np.clip(blur(mask, 4 * unit) * 1.6, 0, 1) if split else 0
        edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y)) / (30 * unit)
        guide = guide * (np.maximum(areas["flow"], areas["water"]) * (1 - still) * np.clip(edge, 0, 1))[..., None]
        small = cv2.resize((ground * 255).astype("u1"), (w, h), interpolation=cv2.INTER_AREA)
        velocity = flow.field(small, guide.astype(f4), s1=1.2 * unit, s2=4 * unit)

        # The subject leans from its foot, and what is thin or far from the middle stirs the most.
        body = a.masks["subject"] if split else areas["breathe"]
        total = body.sum() + 1e-6
        cx, cy = (body * x).sum() / total, (body * y).sum() / total
        solid = blur(cv2.distanceTransform((body > 0.5).astype("u1"), cv2.DIST_L2, 5), 6 * unit)
        thin = np.clip(1 - solid / (np.percentile(solid[body > 0.5], 85) + 1e-6), 0, 1) if (body > 0.5).any() else body * 0
        reach = np.clip(np.hypot(x - cx, (y - cy) * 1.2) / (0.42 * max(h, w)), 0, 1)
        foot = np.clip((np.where(body.max(1) > 0.5)[0].max(initial=h - 1) - y) / (0.8 * h), 0, 1)
        wall = np.clip(edge / 2.5, 0, 1)  # whatever touches the frame stays put
        sway = blur(areas["breathe"], 12 * unit) if not split else 1.0
        sway = blur((0.25 + 0.75 * foot) * wall * sway, 14 * unit)
        tip = blur(thin * reach * wall, 14 * unit) * (1.0 if split else 0.4)

        depth = 0.12 + 0.75 * smooth(y / h, a.horizon, 1.05) * (0.4 + 0.6 * a.confidence["horizon"])
        if not split:
            depth = depth + 0.4 * blur(a.masks["saliency"], 40 * unit)
        side = (45 if a.plain else 90) if self.widest < 1 else 12  # how softly the sides end in black
        rim = smooth(np.minimum(x, w - 1 - x) / unit, 1, side) * smooth(np.minimum(y, h - 1 - y) / unit, 1, side)
        pack = lambda *m: Texture((np.dstack([np.broadcast_to(v, (h, w)) for v in m]).clip(0, 1) * 255 + 0.5).astype("u1"), (False, False), mip=True)  # noqa: E731
        as8 = lambda c: Texture((c * 255 + 0.5).astype("u1"), (False, False), mip=True)  # noqa: E731
        tones = palettes.PALETTES.get(palette)
        air = tones["air"] if tones else {"fire": (0.62, 0.20, 0.12), "gold": (0.40, 0.36, 0.55)}.get(mood, (0.32, 0.44, 0.66))
        self.uniforms = dict(
            img=as8(ground), vel=Texture(velocity, (False, False)), subj=as8(front),
            m1=pack(mask, sway, tip, blur(depth.astype(f4), 20 * unit)),
            m2=pack(areas["mist"], areas["water"], areas["glow"], areas["lightning"]),
            m3=pack(areas["rain"], areas["snow"], areas["embers"], areas["pulse"]),
            m4=pack(areas["flow"], a.masks["highlights"], rim, a.masks["void"]),
            m5=pack(areas["stars"]), n3=Texture(np.random.default_rng(3).integers(0, 255, (64, 64, 64, 1)).astype("u1")),
            VS=(float(w), float(h)), A=float(w / h), SA=self.size[0] / self.size[1], air=tuple(map(float, air)),
            hot=HOT.get(mood, (1.4, 0.72, 0.22)), dist=48.0 * unit * min(1.5, max(strength["flow"], strength["water"])), frontal=1.0,
        )  # fmt: skip
        bolt = float(np.clip(a.horizon, 0.35, 0.8))
        code = animate_shader.source(self.loop, strength, bolt, _seed(a.picture) % 97, flashes=max(1, round(self.loop / 32)))
        self.shader = Shader(code, self.size, self.size[1], "f1")

    def _camera(self, keys):
        """A smooth closed curve through the stops, never showing more than there is."""
        try:
            keys = sorted(((float(k.get("at", 0)) % 1.0, float(k["x"]), float(k["y"]), float(k.get("zoom", 1))) for k in keys))
        except (KeyError, TypeError, ValueError) as error:
            raise GlyphflightError("Every [[camera]] stop needs numbers for `at`, `x` and `y`, and may have a `zoom`.") from error
        if not keys or min(k[3] for k in keys) <= 0:
            raise GlyphflightError("The camera needs at least one stop, and `zoom` has to be above 0.")
        at = np.array([k[0] for k in keys])
        ratio = self.aspect / (self.size[0] / self.size[1])
        self.cover = min(1.0, 1 / ratio), min(1.0, ratio)
        # pull every stop to where the camera can really go, or it would race there and wait at the edge
        reach = [[max(0.5 - c / k[3] / 2 - 0.016, 0) for c in self.cover] for k in keys]
        values = np.array([(0.5 + np.clip(k[1] - 0.5, -r[0], r[0]), 0.5 + np.clip(k[2] - 0.5, -r[1], r[1]), np.log(k[3])) for k, r in zip(keys, reach, strict=True)])
        steps = 720
        t = np.arange(steps) / steps
        eased = np.zeros((steps, 3))
        for i in range(len(keys)):
            j = (i + 1) % len(keys)
            span = (at[j] - at[i]) % 1.0 or 1.0
            q = ((t - at[i]) % 1.0) / span
            inside = q < 1
            e = q[inside] * q[inside] * (3 - 2 * q[inside])
            eased[inside] = values[i] + (values[j] - values[i]) * e[:, None]
        wave = np.fft.rfft(eased, axis=0)  # round off every corner, exactly periodic
        k = np.arange(len(wave))[:, None]
        path = np.fft.irfft(wave * np.exp(-((k / 7.0) ** 2)), steps, axis=0)
        zoom = np.exp(path[:, 2])
        view = np.stack([self.cover[0] / zoom, self.cover[1] / zoom], 1)
        room = np.maximum(0.5 - view / 2 - 0.016, 0)
        centre = 0.5 + _softly(path[:, :2] - 0.5, room)
        self.widest = float(zoom.min())
        self.path = np.concatenate([centre, view], 1)

    def view(self, n):
        """Centre and size of what the camera sees at frame n, in picture coordinates."""
        s = (n % self.count) / self.count * len(self.path)
        i = int(s)
        f = s - i
        return self.path[i % len(self.path)] * (1 - f) + self.path[(i + 1) % len(self.path)] * f

    def frame(self, n):
        n = int(n) % self.count
        t = n / self.count
        turn = 2 * np.pi * t
        u = self.uniforms
        slide = 0.020 * np.sin(turn + 0.6), 0.006 * np.cos(2 * turn)
        u.update(t=t, ph=(t * max(1, round(self.loop / 15))) % 1.0, cam=tuple(float(v) for v in self.view(n)), par=tuple(map(float, slide)))
        return self.shader(**u)[..., :3]


def _softly(offset, room):
    """Clamp without a visible stop."""
    room = np.maximum(room, 1e-6)
    r = offset / room
    knee = 0.7
    over = np.maximum(np.abs(r) - knee, 0)
    limited = np.minimum(np.abs(r), knee) + (1 - knee) * np.tanh(over / (1 - knee))
    return np.sign(r) * limited * room


# ---------------------------------------------------------------- the recipe, with its reasons

_COMMENTS = {
    "crop": "left, top, right, bottom of the part to use, 0..1",
    "ground": "line (ink on paper), paper (colour on paper), dark (paintings, photos), or auto",
    "palette": "natural, or " + ", ".join(palettes.PALETTES),
    "own_colour": "how much of the picture's own colour shines through the palette, 0..1",
    "ground_light": "brightness of everything behind the subject; 0.6 is night, 1 is as painted",
    "sharp": "how strongly outlines shape the letters",
    "gamma": "below 1 lifts the shadows",
    "ink": "weight of the letters",
    "lift": "brightness",
    "sat": "saturation",
    "black": "anything darker than this stays empty",
    "pop": "local contrast in the colours",
    "seconds": "loop length, rounded to 2.5 s steps",
    "mood": ", ".join(MOODS) + "; a list combines several",
}
_ABOUT_LAYERS = {
    "flow": "the ground streams along its own strokes",
    "breathe": "the subject leans and breathes",
    "pulse": "slow light over the highlights",
    "mist": "drifting haze",
    "rain": "falling rain",
    "snow": "falling flakes or drifting specks",
    "embers": "rising sparks",
    "stars": "twinkling points where the ground is dark",
    "lightning": "a rare soft flash",
    "glow": "fire flickers",
    "water": "ripples",
}


def explain(recipe):
    """The recipe as TOML with comments, ready to be edited by hand."""
    from .scene import to_toml

    lines, section, layer = [], "", None
    recipe = {k: v for k, v in recipe.items() if not k.startswith("_")}
    for line in to_toml(recipe).splitlines():
        if line.startswith("["):
            section = line.strip("[]")
            if section == "masks":
                lines += [
                    "# What is the subject? Draw it yourself when the guess is wrong, for example",
                    "#   subject = [[0.2, 0.9], [0.3, 0.1], [0.7, 0.1], [0.8, 0.9]]   points are x, y from the top left, 0..1",
                    "# add_subject and cut_subject = polygon correct the guess; \"none\" switches it off. Also: sky, water, fire, blank.",
                ]
            elif section == "layer" and layer is None:
                lines += [
                    f"# Layers: {', '.join(LAYERS)}. strength 0 = off, 1 = normal.",
                    "# area: all, subject, ground, sky, water, fire, highlights, calm, busy, or a polygon.",
                ]
                layer = ""
            elif section == "camera" and not any(x.startswith("# Camera") for x in lines):
                lines += ["# Camera: a closed walk through these stops. at 0..1 of the loop; zoom 1 fills the screen, 1.5 is closer."]
        key = line.split(" = ")[0]
        note = _COMMENTS.get(key) if section in ("art", "look", "motion") else None
        if section == "layer" and key == "type":
            note = _ABOUT_LAYERS.get(line.split('"')[1])
        lines.append(f"{line}  # {note}" if note else line)
    return "\n".join(lines) + "\n"
