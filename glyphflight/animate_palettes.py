"""Directed colour: two or three hues, subject and ground never in the same one, everything on black.

A palette is a pair of ramps (shadow, middle, light) plus an accent and a colour for mist and weather.
`natural` keeps the picture's own hues and only pushes them apart.
"""

from __future__ import annotations

import numpy as np

f4 = np.float32


def _hex(text):
    return tuple(int(text[i : i + 2], 16) / 255 for i in (0, 2, 4))


def _p(subject, ground, accent, air):
    return {
        "subject": [_hex(c) for c in subject.split()],
        "ground": [_hex(c) for c in ground.split()],
        "accent": _hex(accent),
        "air": _hex(air),
    }


PALETTES = {
    # storm: hot thing in cold weather, or cold thing in a dark sea
    "ember-and-rain": _p("3a0708 d8521c ffc27a", "0a1a30 2f5f92 a8d4ff", "ffe13a", "5c86b8"),
    "bone-and-tide": _p("0d2b2e 62c4b0 f4fff0", "160f38 4a3f9c a9a6ff", "ff4a2a", "6a62c0"),
    "brass-and-slate": _p("331a06 c98a2c ffeab0", "08202b 2b7486 9fe6ea", "ff5a30", "4c93a6"),
    # fire
    "furnace": _p("3b0a02 e8701a ffe08a", "2a0612 8c1f3c ff8a6a", "fff2c0", "a8361c"),
    "gold-in-ash": _p("3a1e04 e0a02a fff3c4", "1f0a24 6e2a62 e08ac0", "ff4a1c", "8a3440"),
    "ice-in-fire": _p("0a2734 6cc7d8 f2ffff", "300a04 a83a12 ffa050", "ffd84a", "b04a1e"),
    # mist
    "jade-morning": _p("0a2c22 4fb58c eafff0", "14203a 46618f b8cdf4", "ff6a3c", "7896b8"),
    "persimmon-fog": _p("36100a dd6a3c ffe0c0", "0a2630 3a7a80 b4eae0", "ffd24a", "6aa0a4"),
    # sea
    "coral-reef": _p("38101a ea6a5a ffdcc0", "04242e 13848c 96f4e4", "ffd84a", "2f9aa0"),
    "sand-and-deep": _p("30200c d2a45a fff4d0", "05163a 2454ac 90c6ff", "ff5a3c", "3c74c4"),
    "foam": _p("07303a 58c8c8 f6fffa", "0e1440 3a4aa8 a4b2ff", "ffb03a", "5a78d0"),
    # night
    "moonlit": _p("20242e a8a894 fffbe0", "070f38 2a42a4 94b0ff", "ffb84a", "4a62c8"),
    "neon": _p("062c36 2cc4d4 e0ffff", "2a0630 962a92 ffa0ee", "ffe04a", "8c3cae"),
    "rose-midnight": _p("380a24 e25a8c ffdce4", "061a34 23588e 94d2ff", "ffd04a", "3f6cac"),
    # snow
    "hearth-in-snow": _p("3a1206 e07a34 ffe6c0", "12243a 6c93b8 f0f8ff", "ff4a3a", "a8c4de"),
    "berry-and-frost": _p("3a0818 dc3c5c ffd8dc", "0e2a36 5ca0b0 ecffff", "ffc84a", "9cc8d4"),
    # gold
    "altar": _p("331804 d8922a fff0b8", "0a1440 2c48a0 9cb8ff", "ff4a34", "4a62b4"),
    "lion": _p("381204 e0762a ffe2a0", "04261e 1f7a5c 9cf0c4", "fff0a0", "3a8a70"),
    "laurel": _p("302406 ccb040 fffbd0", "260a30 703a90 d8a8ff", "ff6a3c", "7a4a9c"),
}
MOODS = {
    "storm": ["ember-and-rain", "bone-and-tide", "brass-and-slate"],
    "fire": ["furnace", "gold-in-ash", "ice-in-fire"],
    "mist": ["jade-morning", "persimmon-fog", "bone-and-tide"],
    "sea": ["coral-reef", "sand-and-deep", "foam"],
    "night": ["moonlit", "neon", "rose-midnight"],
    "snow": ["hearth-in-snow", "berry-and-frost", "bone-and-tide"],
    "gold": ["altar", "lion", "laurel"],
}


# When the mood was asked for in words, the subject takes the warm side and the weather the cold one.
ASKED = {
    "storm": ["ember-and-rain", "brass-and-slate"],
    "night": ["rose-midnight", "altar", "ember-and-rain", "moonlit"],
    "snow": ["hearth-in-snow", "berry-and-frost"],
    "sea": ["coral-reef", "sand-and-deep"],
    "mist": ["persimmon-fog", "jade-morning"],
}


def leading(moods):
    """The mood that decides the colours when several are asked for."""
    if "fire" in moods and not {"storm", "snow", "sea"} & set(moods):
        return "fire"
    return next((m for m in ("snow", "storm", "sea", "gold", "mist", "night", "fire") if m in moods), "storm")


def names():
    return ["natural", *PALETTES]


def ramp(stops, t):
    """Colour for tone t (any shape, 0..1): black, then the three stops. float32 ...x3."""
    t = np.clip(t, 0, 1)
    where = np.array([0.0, 0.22, 0.62, 1.0], f4)
    table = np.array([(0, 0, 0), *stops], f4)
    fine = np.stack([np.interp(np.linspace(0, 1, 1024), where, table[:, k]) for k in range(3)], 1).astype(f4)
    return fine[(t * 1023 + 0.5).astype(np.int32)]


def hue_of(rgb):
    import cv2

    a, b = cv2.cvtColor(np.array([[rgb]], f4), cv2.COLOR_RGB2LAB)[0, 0, 1:]
    return float(np.degrees(np.arctan2(b, a)) % 360)


def choose(moods, subject_hue, chroma, seed=0, asked=False):
    """The palette of this mood whose subject colour is closest to the subject's own; grey pictures take turns."""
    mood = leading(moods)
    options = (ASKED.get(mood) if asked else None) or MOODS[mood]
    if chroma < 9:
        return options[seed % len(options)]
    gap = lambda name: abs((hue_of(PALETTES[name]["subject"][1]) - subject_hue + 180) % 360 - 180)  # noqa: E731
    return min(options, key=gap)
