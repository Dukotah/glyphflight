"""Look at a picture the way an animator would: what is ground, what is subject, where is the sky.

    a = analyse(rgb)          # uint8 height x width x 3
    a.masks["subject"]        # float32 0..1 at a.size (working size), a.confidence["subject"] says how sure

Only numpy and OpenCV: colour distance, geodesic saliency and GrabCut. No trained models, so every
guess comes with a confidence and every guess can be overridden in the recipe.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import cv2
import numpy as np

from .engine import GlyphflightError

f4 = np.float32
DEBUG = False
WORK = 1000  # longest side of masks


@dataclass
class Analysis:
    crop: tuple  # x0, y0, x1, y1 as fractions of the original picture
    picture: np.ndarray  # cropped, uint8 RGB
    kind: str  # "line" (ink on paper), "paper" (colour on paper), "painting", "space"
    light: bool  # True: the ground is light paper
    paper: tuple  # paper colour, RGB 0..255
    colourful: float  # 0 grey .. 1 vivid
    masks: dict  # subject, ground, sky, water, fire, blank, void, highlights, saliency: float32 0..1
    confidence: dict  # subject, sky, water, fire, horizon: 0..1
    horizon: float  # 0 top .. 1 bottom
    focus: list  # [(x, y, weight)], strongest first, 0..1
    subject_box: tuple  # x0, y0, x1, y1 as fractions
    hues: dict  # subject and ground: (hue in degrees, chroma)
    mood: str
    sparse: bool = False  # a line drawing with much bare paper: the ink itself should glow
    land: bool = False  # the subject is the whole land below the sky
    plain: bool = False  # the ground is empty: black space or bare paper
    support: float = 0.0  # how well the outline of the subject follows edges, 1 = chance
    notes: list = field(default_factory=list)

    @property
    def size(self):
        return self.masks["subject"].shape[1], self.masks["subject"].shape[0]


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), max(float(s), 0.3)) if s > 0 else a


def smooth(a, lo, hi):
    t = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)
    return (t * t * (3 - 2 * t)).astype(f4)


def shrink(rgb, side):
    h, w = rgb.shape[:2]
    k = side / max(h, w)
    size = max(8, round(w * k)), max(8, round(h * k))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


def lab(rgb):
    """L 0..100, a and b about -100..100."""
    return cv2.cvtColor(rgb.astype(f4) / 255, cv2.COLOR_RGB2LAB)


def guided(guide, mask, radius, eps=1e-3):
    """Snap a soft mask to the edges of a grey guide picture (guided filter)."""
    box = lambda a: cv2.blur(a, (2 * radius + 1,) * 2)  # noqa: E731
    mg, mm = box(guide), box(mask)
    slope = (box(guide * mask) - mg * mm) / (box(guide * guide) - mg * mg + eps)
    return np.clip(box(slope) * guide + box(mm - slope * mg), 0, 1).astype(f4)


# ---------------------------------------------------------------- margins and frames


def find_crop(rgb):
    """Cut paper margins, scanner backdrops, frame lines and caption strips. Fractions x0, y0, x1, y1."""
    small = shrink(rgb, 800)
    colours = lab(blur(small, 0.7).clip(0, 255))
    h, w = small.shape[:2]
    box = [0, 0, w, h]  # x0, y0, x1, y1
    limit = [0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h]
    sides = ((0, 1), (1, 1), (2, -1), (3, -1))

    def strip(side, k, thick=1):
        x0, y0, x1, y1 = box
        inset_x, inset_y = int((x1 - x0) * 0.06), int((y1 - y0) * 0.06)
        if side in (0, 2):
            x = x0 + k if side == 0 else x1 - 1 - k
            return colours[y0 + inset_y : y1 - inset_y, min(x, x - thick + 1) if side == 2 else x : x + thick if side == 0 else x + 1]
        y = y0 + k if side == 1 else y1 - 1 - k
        return colours[min(y, y - thick + 1) if side == 3 else y : y + thick if side == 1 else y + 1, x0 + inset_x : x1 - inset_x]

    def move(side, k):
        box[side] += k if side < 2 else -k

    for _ in range(4):
        moved = False
        for side, sign in sides:
            span = (box[2] - box[0]) if side in (0, 2) else (box[3] - box[1])
            room = int(max(0, (limit[side] - box[side]) * sign))
            # blank margin: lines that hold (nearly) only the colour of the edge
            edge = strip(side, 0, 3).reshape(-1, 3)
            base = np.median(edge, 0)
            if base[0] < 8:  # black beside a planet or a stage is part of the picture; a thin black rim is not
                room = min(room, int(span * 0.035))
            if np.median(np.abs(edge - base).sum(1)) < 7:
                k = 0
                while k < room:
                    line = strip(side, k).reshape(-1, 3)
                    if (np.abs(line - base).sum(1) > 16).mean() > 0.13:
                        break
                    k += 1
                if k > 1 and k < room:
                    move(side, k + 1)
                    moved = True
                    room -= k + 1
            # a printed frame: a thin line, much darker or lighter than both neighbours, over the whole side
            reach = min(room, int(span * 0.05))
            if reach > 6:
                lines = np.array([np.median(strip(side, k)[..., 0]) for k in range(reach + 6)])
                for k in range(reach, -1, -1):
                    out = lines[max(0, k - 5) : max(1, k - 1)]
                    jump = np.median(np.abs(strip(side, k)[..., 0] - np.median(strip(side, k + 5)[..., 0])))
                    far = strip(side, k)[..., 0]
                    even = np.percentile(far, 80) - np.percentile(far, 20)
                    if jump > 22 and even < 20 and abs(lines[k] - lines[k + 5]) > 22 and (k < 4 or abs(np.median(out) - lines[k]) > 12):
                        move(side, k + 4)
                        moved = True
                        break
        if not moved:
            break
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) < 0.3 * w * h:
        return (0.0, 0.0, 1.0, 1.0)
    # a title block above or below, fenced off by a long ruled line
    grey = colours[y0:y1, x0:x1, 0]
    if np.percentile(grey, 75) > 62:
        dark = (blur(grey, 6) - grey > 9).astype("u1")
        rule = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(9, (x1 - x0) // 14)), "u1"))
        reach = cv2.dilate(rule, np.ones((5, 1), "u1")).mean(1)
        H = y1 - y0
        top = [k for k in range(int(0.17 * H)) if reach[k] > 0.72]
        low = [k for k in range(int(0.83 * H), H) if reach[k] > 0.72]
        if low:
            y1 = y0 + low[0] - 2
        if top:
            y0 = y0 + top[-1] + 3
    return (x0 / w, y0 / h, x1 / w, y1 / h)


# ---------------------------------------------------------------- saliency


def _paths(features, seeds, minimax):
    """Cheapest way from the seeds to every cell. minimax: cost is the colour range met on the way."""
    h, w, _ = features.shape
    F = features.astype(float)
    cost = np.full((h, w), 1e9)
    lo, hi = F.copy(), F.copy()
    heap = []
    for y, x in seeds:
        cost[y, x] = 0
        heap.append((0.0, y, x))
    heapq.heapify(heap)
    while heap:
        c, y, x = heapq.heappop(heap)
        if c > cost[y, x]:
            continue
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            j, i = y + dy, x + dx
            if 0 <= j < h and 0 <= i < w:
                if minimax:
                    a, b = np.minimum(lo[y, x], F[j, i]), np.maximum(hi[y, x], F[j, i])
                    n = float((b - a).sum())
                else:
                    n = c + max(0.0, float(np.abs(F[y, x] - F[j, i]).sum()) - 1.2)
                if n < cost[j, i] - 1e-9:
                    cost[j, i] = n
                    if minimax:
                        lo[j, i], hi[j, i] = a, b
                    heapq.heappush(heap, (n, j, i))
    return cost.astype(f4)


def saliency(features):
    """What the edge of the picture cannot reach without crossing a change of colour or texture."""
    h, w, _ = features.shape
    k = 84 / max(h, w)
    small = cv2.resize(features, (max(12, round(w * k)), max(12, round(h * k))), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    ring = [(0, x) for x in range(sw)] + [(y, x) for y in range(sh) for x in (0, sw - 1)]  # the bottom edge often is subject
    ring += [(sh - 1, x) for x in range(sw) if x < sw * 0.18 or x > sw * 0.82]
    barrier = _paths(small, ring, True)
    edge = np.concatenate([small[:2].reshape(-1, 3), small[:, :2].reshape(-1, 3), small[:, -2:].reshape(-1, 3)])
    centres = cv2.kmeans(edge.astype(f4), 3, None, (3, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)[2]
    away = np.min([np.abs(small - c).sum(2) for c in centres], 0)
    norm = lambda a: np.clip(a / (np.percentile(a, 97) + 1e-6), 0, 1)  # noqa: E731
    y, x = np.mgrid[0:sh, 0:sw].astype(f4)
    centre = np.exp(-(((x / sw - 0.5) / 0.42) ** 2 + ((y / sh - 0.52) / 0.46) ** 2))
    s = norm(blur(barrier, 1)) * 0.6 + norm(blur(away, 1)) * 0.4
    s = norm(s * (0.35 + 0.65 * centre))
    return cv2.resize(s.astype(f4), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def _separation(features, mask):
    """How differently inside and outside are coloured, 0..1 (Bhattacharyya over a coarse 3D histogram)."""
    q = np.clip((features + np.array([0, 40, 40], f4)) / np.array([12.6, 10, 10], f4), 0, 7).astype(int)
    index = (q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]).ravel()
    inside = np.bincount(index, mask.ravel(), 512)
    outside = np.bincount(index, 1 - mask.ravel(), 512)
    return float(1 - np.sqrt(inside / (inside.sum() + 1e-6) * outside / (outside.sum() + 1e-6)).sum())


def _solid(mask, least=0.004):
    """Drop crumbs and fill pinholes of a binary mask."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"), connectivity=4)
    keep = stats[:, 4] >= least * mask.size
    keep[0] = False
    out = keep[labels]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~out).astype("u1"), connectivity=4)
    small = stats[:, 4] < least * mask.size
    small[0] = False
    return out | small[labels]


def _on_edges(features, mask):
    """Does the outline of the mask run along real edges of the picture? About 1 = no better than chance."""
    m = mask.astype(f4)
    soft = blur(features, 1.2)
    steep = sum(cv2.Sobel(soft[..., k], cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(soft[..., k], cv2.CV_32F, 0, 1) ** 2 for k in range(3)) ** 0.5
    steep = cv2.dilate(steep, np.ones((3, 3)))
    line = cv2.dilate(m, np.ones((3, 3))) - cv2.erode(m, np.ones((3, 3))) > 0
    line[[0, 1, -1, -2]] = line[:, [0, 1, -1, -2]] = False
    return float(np.median(steep[line]) / (np.mean(steep) + 1e-6)) if line.any() else 0.0


def find_subject(features, sal, blank):
    """Mask and confidence of the main subject at the size of `features` (about 360 px)."""
    h, w, _ = features.shape
    low = features.min((0, 1))
    as8 = ((features - low) / (np.ptp(features, axis=(0, 1)).max() + 1e-6) * 255).astype("u1")
    cut = float(cv2.threshold((sal * 255).astype("u1"), 0, 1, cv2.THRESH_OTSU)[0]) / 255
    guess = np.where(sal > cut, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("u1")
    guess[sal > max(0.8, cut)] = cv2.GC_FGD
    guess[sal < cut * 0.35] = cv2.GC_BGD
    guess[blank > 0.6] = cv2.GC_BGD
    first = (guess & 1).astype(bool)
    if first.mean() < 0.01 or (guess & 1 == 0).mean() < 0.01:
        return sal, 0.0
    cv2.setRNGSeed(1)
    try:
        cv2.grabCut(as8, guess, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return sal, 0.0
    mask = _solid((guess & 1).astype(bool), 0.006)
    # bridge gaps between parts of one figure (dark hair between a face and a cap)
    edges = _on_edges(features, mask)
    reach = int(0.05 * max(h, w)) | 1
    pad = cv2.copyMakeBorder(mask.astype("u1"), reach, reach, reach, reach, cv2.BORDER_CONSTANT)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    mask = _solid(cv2.morphologyEx(pad, cv2.MORPH_CLOSE, disc)[reach:-reach, reach:-reach] > 0, 0.03) & ~(blank > 0.6)
    area = float(mask.mean())
    if area < 0.02 or area > 0.9:
        return sal, 0.0
    agree = float((mask & first).sum() / max(1, (mask | first).sum()))
    apart = _separation(features, mask.astype(f4))
    ring = np.concatenate([mask[0], mask[:, 0], mask[:, -1]])
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    whole = stats[1:, 4].max() / max(1, mask.sum()) if n > 1 else 0
    outline = cv2.findContours(mask.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    rough = sum(len(c) for c in outline) / (2 * np.sqrt(np.pi * mask.sum()))
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    flatness = np.ptp(cols) / (np.ptp(rows) + 1)  # a band along the horizon is no subject
    confidence = (
        smooth(apart, 0.25, 0.62)
        * smooth(agree, 0.25, 0.65)
        * smooth(area, 0.03, 0.12)
        * (1 - smooth(area, 0.62, 0.85))
        * (1 - 0.8 * smooth(float(ring.mean()), 0.2, 0.55))
        * (0.4 + 0.6 * smooth(whole, 0.45, 0.85))
        * (1 - 0.7 * smooth(rough, 3.0, 7.0))
        * (1 - 0.8 * smooth(flatness, 3.0, 5.0))
        * smooth(edges, 1.5, 2.3)
    )
    if DEBUG:
        print(f"  apart {apart:.2f} agree {agree:.2f} area {area:.2f} ring {ring.mean():.2f} whole {whole:.2f} rough {rough:.1f} flat {flatness:.1f} edges {edges:.2f}")
    return mask.astype(f4), float(confidence)


# ---------------------------------------------------------------- sky, water, fire, horizon


def find_sky(features, texture):
    """Region reached from the top edge through gentle changes only."""
    h, w, _ = features.shape
    k = 84 / max(h, w)
    size = max(12, round(w * k)), max(12, round(h * k))
    joined = np.dstack([features[..., :2] * 0.8, features[..., 2] * 0.8])
    small = cv2.resize(joined, size, interpolation=cv2.INTER_AREA)
    rough = cv2.resize(texture, size, interpolation=cv2.INTER_AREA)
    cost = _paths(small, [(0, x) for x in range(size[0])], False)
    y = np.mgrid[0 : size[1], 0 : size[0]][0] / size[1]
    cost = cost + np.maximum.accumulate(rough, 0) * 60 + 18 * y
    level = cv2.threshold(np.clip(cost / (np.percentile(cost, 95) + 1e-6) * 255, 0, 255).astype("u1"), 0, 1, cv2.THRESH_OTSU)[0]
    sky = cost / (np.percentile(cost, 95) + 1e-6) * 255 < level
    n, labels = cv2.connectedComponents(sky.astype("u1"))
    top = np.unique(labels[0][sky[0]])
    sky = np.isin(labels, top[top > 0])
    big = cv2.resize(sky.astype(f4), (w, h), interpolation=cv2.INTER_LINEAR)
    m = big > 0.5
    if m.mean() < 0.06 or m.mean() > 0.9:
        return big, 0.0
    apart = _separation(features, m.astype(f4))
    calm = float(texture[m].mean() / (texture[~m].mean() + 1e-6))
    wide = float(sky[0].mean())
    depth = sky.sum(0) / size[1]
    ragged = float(np.abs(np.diff(depth)).mean() * size[0] / 4)
    confidence = smooth(apart, 0.2, 0.55) * (1 - 0.85 * smooth(calm, 0.6, 1.5)) * smooth(wide, 0.35, 0.8) * (1 - 0.6 * smooth(ragged, 0.6, 2.0))
    return big, float(confidence * smooth(float(m.mean()), 0.06, 0.16))


def refine_sky(features, sky):
    """Let the colours decide: what looks like the top strip is sky, what looks like the bottom strip is land."""
    h, w, _ = features.shape
    inside = features[sky > 0.5]
    if len(inside) == 0 or np.ptp(np.percentile(inside, (10, 90), axis=0), axis=0).max() < 1:  # one flat colour: nothing to refine, and grabCut crawls on it
        return sky
    soft = blur(features, 0.012 * max(h, w))
    low = soft.min((0, 1))
    as8 = ((soft - low) / (np.ptp(soft, axis=(0, 1)).max() + 1e-6) * 255).astype("u1")
    y = np.mgrid[0:h, 0:w][0] / h
    guess = np.where(sky > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("u1")
    guess[(y < 0.10) & (sky > 0.5)] = cv2.GC_FGD
    guess[y > 0.86] = cv2.GC_BGD
    cv2.setRNGSeed(1)
    try:
        cv2.grabCut(as8, guess, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return sky
    new = _solid((guess & 1).astype(bool), 0.02)
    n, labels = cv2.connectedComponents(new.astype("u1"))
    top = np.unique(labels[0][new[0]])
    new = np.isin(labels, top[top > 0]).astype(f4)
    share = float(new.mean() / (sky.mean() + 1e-6))
    if not 0.6 < share < 2.2 or not 0.06 < new.mean() < 0.85 or _on_edges(features, new > 0.5) < _on_edges(features, sky > 0.5):
        return sky
    return new


def find_horizon(grey):
    """The row where the picture changes most, evenly across its width."""
    small = blur(cv2.resize(grey, (160, 120), interpolation=cv2.INTER_AREA), 1.5)
    step = small[2:] - small[:-2]
    signed = np.abs(step.mean(1)) / (np.abs(step).mean(1) + 1.0)
    strength = np.abs(step.mean(1)) * signed
    strength[:18] = strength[-14:] = 0
    k = int(strength.argmax())
    return (k + 1.5) / 120, float(smooth(strength[k] / (np.median(strength[18:-14]) + 0.6), 3, 9))


def find_focus(weight, count=5):
    """Peaks of interest, kept apart from each other."""
    h, w = weight.shape
    small = cv2.resize(weight, (96, max(8, round(96 * h / w))), interpolation=cv2.INTER_AREA)
    H = small.shape[0]
    small = blur(small, 5)
    y, x = np.mgrid[0:H, 0:96]
    points = []
    top = small.max() + 1e-6
    for _ in range(count):
        k = int(small.argmax())
        py, px = divmod(k, 96)
        if small[py, px] < 0.25 * top:
            break
        points.append((float((px + 0.5) / 96), float((py + 0.5) / H), float(small[py, px] / top)))
        small = small * (1 - np.exp(-((x - px) ** 2 + (y - py) ** 2) / (2 * 15.0**2)))
    return points or [(0.5, 0.5, 1.0)]


# ---------------------------------------------------------------- the whole look


def _hue(colours, weight):
    total = weight.sum() + 1e-6
    a, b = (colours[..., 1] * weight).sum() / total, (colours[..., 2] * weight).sum() / total
    return float(np.degrees(np.arctan2(b, a)) % 360), float(np.hypot(a, b))


WORDS = {
    "fire": "fire burning blaze flame volcano vesuvius eruption hell inferno lava pandemonium devil demon apocalypse phoenix",
    "storm": "storm tempest lightning thunder rain shipwreck wreck hurricane gale battle war kraken",
    "sea": "sea ocean wave ship boat fish whale harbour harbor shipwreck octopus squid mermaid coast jellyfish coral underwater",
    "night": "night moon rocket star nebula galaxy space astronaut earth saturn jupiter comet constellation milky planet skeleton skull death ghost owl bat",
    "snow": "snow winter blizzard frost ice arctic sleigh skating",
    "mist": "mist fog cloud dawn mountain fuji landscape waterfall forest crane",
    "gold": "gold golden king queen emperor sun saint angel tiger lion portrait autumn buddha goddess",
}


def _mood_from_words(text):
    text = f" {text.lower()} "
    for mood in ("fire", "storm", "sea", "snow", "night", "gold", "mist"):
        for word in WORDS[mood].split():
            if f" {word} " in text or f" {word}s " in text or f" {word}," in text:
                return mood
    return None


def _join(text):
    return "".join(c if c.isalnum() else " " for c in text)


def analyse(img, title="", crop=None, ground=None):
    """Study an RGB picture (uint8, height x width x 3).

    title: only helps to guess the mood. crop: (x0, y0, x1, y1) as fractions instead of looking for
    margins. ground: "line", "paper" or "dark" instead of deciding by eye.
    """
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, 2)
    img = img[..., :3]
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype("u1")
    crop = find_crop(img) if crop in (None, "auto") else tuple(np.clip(np.array(crop, float), 0, 1))
    if len(crop) != 4 or crop[2] - crop[0] < 0.02 or crop[3] - crop[1] < 0.02:
        raise GlyphflightError("`crop` should be [left, top, right, bottom] between 0 and 1, for example [0, 0, 1, 0.9].")
    H, W = img.shape[:2]
    pic = img[int(crop[1] * H) : max(int(crop[3] * H), int(crop[1] * H) + 8), int(crop[0] * W) : max(int(crop[2] * W), int(crop[0] * W) + 8)]
    work = shrink(pic, int(np.clip(max(pic.shape[:2]), 400, WORK)))
    h, w = work.shape[:2]
    unit = max(h, w) / 1000
    colours = lab(work)
    L = colours[..., 0]
    chroma = np.hypot(colours[..., 1], colours[..., 2])
    notes = []

    # Backdrop the scanner left around an oval or torn picture: perfectly flat and touching a corner.
    flat = (cv2.dilate(blur(L, 1), np.ones((5, 5))) - cv2.erode(blur(L, 1), np.ones((5, 5))) < 1.6).astype("u1")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    void = np.zeros((h, w), f4)
    if 0.0 < min(np.ptp(L), 1e9):
        c = 4
        corners = ((c, c), (c, w - 1 - c), (h - 1 - c, c), (h - 1 - c, w - 1 - c))
        for y, x in corners:
            k = labels[y, x]
            if sum(labels[p] == k for p in corners) > 2 and L[labels == k].mean() > 60:
                continue  # one light area all around is the paper itself
            if flat[y, x] and 0.004 < stats[k, 4] / (h * w) < 0.35 and L[y, x] > 12 and L[labels == k].std() < 1.2 and L[labels == k].mean() < 97:
                void[labels == k] = 1
    if void.any():
        void = cv2.dilate(void, np.ones((9, 9)))
        notes.append("flat backdrop in the corners was removed")
    valid = void < 0.5

    # Paper: the commonest light colour.
    bright = valid & (L >= np.percentile(L[valid], 60))
    histogram = blur(np.histogram(L[bright], 100, (0, 100))[0].astype(f4)[None], 2)[0]
    paper_l = float(histogram.argmax() + 0.5)
    near = bright & (np.abs(L - paper_l) < 5)
    near = near if near.any() else bright
    paper = np.array([paper_l, np.median(colours[..., 1][near]), np.median(colours[..., 2][near])], f4)
    tint = np.hypot(colours[..., 1] - paper[1], colours[..., 2] - paper[2])
    colourful = float(np.clip(np.percentile(tint[valid], 88) / 34, 0, 1))
    is_paper = (L > paper[0] - 9) & (tint < 7)
    paper_part = float(is_paper[valid].mean())
    fine = np.abs(L - blur(L, 3 * unit))
    lines = float(np.clip(fine[valid].mean() / 9, 0, 1))
    light = paper[0] > 58 and np.median(L[valid]) > 47 and paper_part > 0.12
    if light:
        kind = "line" if np.percentile(tint[valid], 92) < 14 and lines > 0.18 else "paper"
    else:
        kind = "space" if (L[valid] < 4).mean() > 0.4 and np.median(L[valid]) < 6 else "painting"
        if np.percentile(chroma[valid], 95) < 14 and lines > 0.3 and np.percentile(L[valid], 95) > 60:
            kind, light = "line", True
    if ground not in (None, "auto"):
        if ground not in ("line", "paper", "dark"):
            raise GlyphflightError(f"`ground` can be auto, line, paper or dark, not '{ground}'.")
        light = ground != "dark"
        kind = ground if light else kind if kind in ("painting", "space") else "painting"

    # Bare paper: large, light, without strokes.
    ink = np.clip((paper[0] - L) / max(paper[0] - np.percentile(L[valid], 1), 1), 0, 1).astype(f4)
    if light:
        stroke = np.maximum(smooth(ink, 0.10, 0.30), smooth(tint, 7, 14))
        dense = blur(stroke, 5 * unit)
        bare = (dense < 0.13).astype("u1")
        bare = cv2.morphologyEx(bare, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(17 * unit) | 1,) * 2))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bare, connectivity=4)
        rim = np.unique(np.concatenate([labels[:3].ravel(), labels[-3:].ravel(), labels[:, :3].ravel(), labels[:, -3:].ravel()]))
        good = np.zeros(n, bool)
        for k in range(1, n):
            part = stats[k, 4] / (h * w)
            good[k] = part > 0.008 or (k in rim and part > 0.002)
        blank = cv2.dilate(good[labels].astype(f4), np.ones((int(5 * unit) | 1,) * 2))
        blank = blur(blank * (1 - smooth(blur(stroke, 1.2 * unit), 0.2, 0.5)), 1.5 * unit)
        sparse = kind == "line" and (
            float(ink[valid].mean()) < 0.27 or (float(ink[valid].mean()) < 0.31 and float(blank.mean()) > 0.04)
        )
        notes.append(f"ink covers {float(ink[valid].mean()):.0%} of the paper")
    else:
        blank, sparse, stroke = np.zeros((h, w), f4), False, smooth(fine, 2, 10)

    # Features for the cut: for line work the hatching density says more than the colour.
    s = 300 / max(h, w)
    small = (round(w * s), round(h * s))
    down = lambda a: cv2.resize(a, small, interpolation=cv2.INTER_AREA)  # noqa: E731
    texture = down(blur(fine, 5 * unit)) / 14
    soft = down(blur(colours, (7 if kind == "line" else 2.2) * unit))
    if kind == "line":
        features = np.dstack([soft[..., 0], texture * 55, down(blur(stroke, 6 * unit)) * 45]).astype(f4)
    else:
        features = soft.copy()
        features[..., 0] *= 0.75
        features[..., 1:] *= 1.3
    if void.any():
        inside = down(valid.astype(f4)) > 0.5
        around = cv2.dilate((~inside).astype("u1"), np.ones((25, 25))).astype(bool) & inside
        if around.any():
            features[~inside] = np.median(features[around], 0)
    sal = saliency(features)
    # Look twice, once from closer and once with softer eyes, and trust the surer look.
    looks = []
    for k in (1.0, 1.25, 0.8):
        size = max(24, round(small[0] * k)), max(24, round(small[1] * k))
        scaled = [cv2.resize(m, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR) for m in (features, sal, down(blank))]
        looks.append(find_subject(*scaled))
        if DEBUG:
            print("look", k, round(looks[-1][1], 2), round(float(looks[-1][0].mean()), 2))
    subject, sure = max(looks, key=lambda look: (round(look[1], 1), look[0].mean()))
    grey = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY).astype(f4) / 255
    up = lambda a: cv2.resize(a.astype(f4), (w, h), interpolation=cv2.INTER_LINEAR)  # noqa: E731

    rim_blank = float(np.concatenate([blank[2] > 0.5, blank[:, 2] > 0.5, blank[:, -3] > 0.5]).mean())
    figure = _solid(blank < 0.5, 0.004).astype(f4) if light else None
    if light:
        n, _, stats, _ = cv2.connectedComponentsWithStats(figure.astype("u1"))
        one_piece = stats[1:, 4].max() / max(1, figure.sum()) if n > 1 else 0
        bare_part = float((blank > 0.5).mean())
    # The same for things that float on plain darkness.
    dim, plain = np.zeros((h, w), bool), False
    if not light:
        rim = np.concatenate([L[2:6].ravel(), L[:, 2:6].ravel(), L[:, -6:-2].ravel()])
        level = float(np.clip(np.percentile(rim, 60) + 5, 6, 15))
        quiet = ((blur(L, 1.5 * unit) < level) & (blur(fine, 5 * unit) < 1.6)).astype("u1")
        quiet = cv2.morphologyEx(quiet, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(9 * unit) | 1,) * 2))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(quiet, connectivity=4)
        rim = np.concatenate([labels[3], labels[:, 3], labels[:, -4]])
        for k in np.unique(rim[rim > 0]):
            if stats[k, 4] > 0.004 * h * w:
                dim |= labels == k
        rim_dim = float((rim > 0).mean())
        solid = _solid(~dim & valid, 0.004)
    if not light and rim_dim > 0.35 and dim.mean() > 0.12 and 0.04 < solid.mean() < 0.86:
        subject = blur(solid.astype(f4), 1.0)
        sure = max(sure, 0.5 + 0.45 * float(smooth(rim_dim, 0.35, 0.8)))
        notes.append("subject cut out from plain darkness")
        plain = True
    elif light and not (kind == "paper" and sure > 0.6 and rim_blank < 0.5) and _on_edges(features, down(figure) > 0.5) > 1.5 and 0.05 < figure.mean() < 0.92 and (rim_blank > 0.4 or (one_piece > 0.6 and bare_part > 0.07 and rim_blank > 0.1)):
        # Something drawn on bare paper: the paper itself is the best mask there is.
        subject = blur(figure * (1 - void), 1.0)
        sure = max(sure, 0.5 + 0.45 * float(smooth(rim_blank, 0.2, 0.8)))
        notes.append("subject cut out from bare paper")
        plain = True
    else:
        subject = guided(blur(grey, 1), up(subject), max(2, int(6 * unit)), 2e-3) if kind != "line" else blur(up(subject), 2 * unit)
        subject = smooth(subject, 0.25, 0.75) * (1 - void)

    sky, sky_sure = find_sky(features, texture)
    if sky_sure > 0.3:
        sky = refine_sky(features, sky)
    sky = smooth(guided(blur(grey, 1), up(sky), max(2, int(8 * unit)), 2e-3), 0.3, 0.7) * (1 - void)
    horizon, horizon_sure = find_horizon(L)
    if sky_sure > 0.3:
        columns = sky.mean(1)
        horizon = float(np.clip((columns > 0.5).sum() / h, 0.1, 0.95))
    edge = float((sky > 0.5).mean())
    if horizon_sure > 0.7 and abs(edge - horizon) < 0.2 and sky[2].mean() > 0.8:
        sky_sure = max(sky_sure, 0.6 * horizon_sure)
    if 1.1 * sky_sure > max(0.35, sure) and not any("cut out" in note for note in notes):
        subject, sure = (1 - sky) * (1 - void), max(0.4, sky_sure * 0.9)
        notes.append("the land against the sky is the subject")

    y = np.mgrid[0:h, 0:w][0].astype(f4) / h
    hue = np.degrees(np.arctan2(colours[..., 2], colours[..., 1])) % 360
    hot = smooth(chroma, 38, 62) * smooth(L, 38, 60) * ((hue > 25) & (hue < 88))
    fire = blur(hot.astype(f4), 2 * unit)
    glow = float(hot.mean())
    dark_part = float((L < 38).mean())
    fire_sure = float(smooth(glow, 0.012, 0.06) * smooth(dark_part, 0.15, 0.4)) if kind == "painting" else 0.0
    # Water: below the horizon, bluish or grey, strokes lying flat.
    gx, gy = np.abs(cv2.Sobel(blur(L, unit), cv2.CV_32F, 1, 0)), np.abs(cv2.Sobel(blur(L, unit), cv2.CV_32F, 0, 1))
    lying = smooth(blur(gy, 14 * unit) / (blur(gx, 14 * unit) + 0.5), 1.15, 2.0)
    blue = smooth(-colours[..., 2] + 0.3 * -colours[..., 1], 2, 12)
    water = blur(np.clip(lying * 0.7 + blue * 0.6, 0, 1), 10 * unit) * smooth(y, horizon - 0.02, horizon + 0.06) * (1 - subject * min(1.0, sure * 1.5) * (0 if any("land" in note for note in notes) else 1))
    water = smooth(water, 0.35, 0.7) * (1 - void)
    below = water[int(horizon * h) :]
    water_sure = float(smooth(float(below.mean()) if below.size else 0, 0.25, 0.6)) * (0.9 if kind != "line" else 0.3)

    where = subject if sure > 0.3 else up(sal)
    detail = blur(np.minimum(fine, 14), 4 * unit)
    wide = blur(L, 25 * unit)
    interest = detail / (np.percentile(detail, 95) + 1e-6) + 0.8 * np.abs(blur(L, 6 * unit) - wide) / 12 + 0.5 * blur(chroma, 6 * unit) / 40
    x = np.mgrid[0:h, 0:w][1].astype(f4) / w
    centre = np.exp(-(((x - 0.5) / 0.5) ** 2) - ((y - 0.45) / 0.5) ** 2)
    interest = np.clip(interest, 0, 2.5) * (0.12 + where) * (0.25 + centre) * (1 - void) * (0.3 + 0.7 * up(sal))
    focus = find_focus(interest)
    m = where > 0.5
    if m.any() and sure > 0.3:
        rows, cols = np.where(m.any(1))[0], np.where(m.any(0))[0]
        # ignore the thinnest outliers
        xs, ys = np.where(m.sum(0) > 0.02 * m.sum(0).max())[0], np.where(m.sum(1) > 0.02 * m.sum(1).max())[0]
        box = (xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h) if len(xs) and len(ys) else (cols[0] / w, rows[0] / h, cols[-1] / w, rows[-1] / h)
    else:
        box = (0.0, 0.0, 1.0, 1.0)
    support = _on_edges(features, down(subject) > 0.5)
    masks = {
        "subject": subject.astype(f4), "ground": (1 - subject).astype(f4), "sky": sky.astype(f4), "water": water.astype(f4),
        "fire": fire.astype(f4), "blank": blank.astype(f4), "void": void.astype(f4), "saliency": up(sal),
        "highlights": smooth(L - wide, 8, 30) * (1 - blank) * (1 - void), "all": np.ones((h, w), f4),
    }  # fmt: skip
    hues = {"subject": _hue(colours, subject + 1e-4), "ground": _hue(colours, 1 - subject + 1e-4)}

    mood = _mood_from_words(_join(title))
    if mood is None:
        warm = np.cos(np.radians(_hue(colours, np.ones_like(L))[0] - 65))
        if fire_sure > 0.5:
            mood = "fire"
        elif kind == "space":
            mood = "night"
        elif water_sure > 0.6 and kind != "line":
            mood = "sea"
        elif kind == "painting":
            mood = "night" if np.median(L[valid]) < 30 and warm < 0.3 else "storm" if sky_sure > 0.5 and warm < 0.5 else "gold"
        elif sky_sure > 0.5:
            mood = "mist"
        else:
            mood = ("storm", "gold", "night", "mist")[int(L.mean() * 7 + colours[..., 1].std() * 13) % 4]
    return Analysis(
        crop=tuple(round(float(v), 4) for v in crop), picture=pic, kind=kind, light=bool(light),
        paper=tuple(int(v) for v in np.median(work[near], 0)) if near.any() else (255, 255, 255), colourful=colourful, masks=masks,
        confidence={"subject": float(sure), "sky": sky_sure, "water": water_sure, "fire": fire_sure, "horizon": horizon_sure},
        horizon=float(horizon), focus=focus, subject_box=tuple(round(float(v), 3) for v in box), hues=hues, mood=mood, sparse=bool(sparse), plain=plain, land=any("land" in note for note in notes), support=support, notes=notes,
    )  # fmt: skip
