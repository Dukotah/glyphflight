"""Find public-domain art worth turning into a wallpaper.

    arts = search("dragon")                 # best first, all legally reusable
    contact_sheet(arts, "sheet.jpg")        # numbered thumbnails to pick from
    path = fetch(arts[0])                   # cached picture + credit JSON

Sources, none of which needs a key: Cleveland Museum of Art, Art Institute of
Chicago, The Met, NASA, Wellcome Collection, Wikimedia Commons.

Only public domain, CC0 and CC BY pictures are returned. An item whose licence
is missing, unclear or anything else is dropped. A source that is down or
refuses us is skipped and explained in `notes()`; it never fails the search.

Everything downloaded is treated as untrusted: https only, public addresses
only (checked on the address actually connected to, redirects included), size
caps, and pictures are always decoded and re-encoded, never stored as received.
HTTP proxies are not used.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import html
import http.client
import io
import ipaddress
import json
import logging
import math
import os
import re
import socket
import ssl
import tempfile
import threading
import time
import unicodedata
import urllib.parse
import warnings
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

__all__ = ["Art", "MOODS", "Prompt", "SOURCES", "contact_sheet", "fetch", "notes", "parse_prompt", "search"]

log = logging.getLogger(__name__)

# Wikimedia allows far more requests to clients whose User-Agent holds a project
# URL. Put the project's page here once there is one; never a person's details.
USER_AGENT = "glyphflight/0.1"

SEARCH_BUDGET = 7.5           # seconds for a whole search
SLOW_EXTRA = 3.5              # more, only when too few pictures have arrived by then
API_BUDGET = 4.5              # of which this much may go on the sources' replies
PER_SOURCE = 14               # thumbnails looked at from each source
JSON_CAP = 8 << 20
THUMB_CAP = 3 << 20
IMAGE_CAP = 90 << 20
MAX_PIXELS = 178_000_000      # refuse to decode anything larger
MAX_PIXELS_NOT_JPEG = 60_000_000  # PNG and WebP cannot be decoded at reduced size
REPLY_TTL = 24 * 3600         # repeat searches within a day use the saved replies
IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

PD = ("Public domain", "https://creativecommons.org/publicdomain/mark/1.0/")
CC0 = ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/")
NASA_TERMS = "https://www.nasa.gov/nasa-brand-center/images-and-media/"


@dataclass(frozen=True)
class Art:
    id: str
    source: str
    title: str
    artist: str
    year: str
    license: str
    license_url: str
    page: str
    image_url: str
    width: int               # of the original; 0 when the source does not say
    height: int
    thumb_url: str
    score: float = 0.0
    credit: str = ""         # ready-to-print credit line
    kind: str = ""           # painting, print, drawing, photo, space, object, image
    text: str = ""           # subject words used for ranking


# ---------------------------------------------------------------- network

class Blocked(OSError):
    """The request was refused by our own safety rules."""


def _public(ip: str) -> bool:
    a = ipaddress.ip_address(ip.split("%")[0])
    a = getattr(a, "ipv4_mapped", None) or a
    return a.is_global and not a.is_multicast


_lock = threading.Lock()


_names: dict[tuple, tuple[float, list]] = {}
_turns: dict[str, threading.Lock] = {}


def _lookup(host, port) -> list:
    """Addresses of a host, asked for once at a time and remembered for a minute."""
    with _lock:
        turn = _turns.setdefault(host, threading.Lock())
    with turn:
        t, found = _names.get((host, port), (0.0, []))
        if time.monotonic() - t < 60 and found:
            return found
        try:
            found = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except socket.gaierror:             # one more try if DNS hiccups
            time.sleep(0.4)
            found = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        _names[host, port] = time.monotonic(), found
        return found


def _connect(address, timeout=None, source_address=None, **_):
    """socket.create_connection, but only ever to a public address."""
    host, port = address
    err: OSError = Blocked(f"{host} has no public address")
    for family, kind, proto, _c, sa in _lookup(host, port):
        if not _public(sa[0]):
            continue
        s = socket.socket(family, kind, proto)
        try:
            s.settimeout(timeout)
            s.connect(sa)
            return s
        except OSError as e:
            s.close()
            err = e
    raise err


class _Conn(http.client.HTTPSConnection):
    _tls = None                 # shared: loading the certificate list is slow

    def __init__(self, host):
        with _lock:
            if _Conn._tls is None:
                _Conn._tls = ssl.create_default_context()
        super().__init__(host, context=_Conn._tls)
        self._create_connection = _connect


def _check_url(url: str) -> str:
    p = urllib.parse.urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password or p.port not in (None, 443):
        raise Blocked(f"refused address: {url[:120]!r}")
    if re.search(r"[\x00-\x20\x7f]", url):
        raise Blocked("refused address: control characters")
    return p.hostname


# At most this many requests at once to each host.
_LIMITS = {"commons.wikimedia.org": 1, "upload.wikimedia.org": 1, "www.artic.edu": 6,
           "api.artic.edu": 2, "collectionapi.metmuseum.org": 4}
_gates: dict[str, threading.BoundedSemaphore] = {}
_closed: dict[str, float] = {}      # host -> time before which we must not ask again
_idle: dict[str, list] = {}         # open connections waiting for reuse


def _ask(host: str, url: str, headers: dict, deadline: float):
    """Send one GET, on a kept-open connection when there is one."""
    p = urllib.parse.urlsplit(url)
    path = urllib.parse.quote(p.path or "/", safe="/%:@!$&'()*+,;=~-._") + (f"?{p.query}" if p.query else "")
    while True:
        with _lock:
            c = _idle[host].pop() if _idle.get(host) else None
        used = c is not None
        c = c or _Conn(host)
        left = deadline - time.monotonic()
        if left <= 0.05:
            c.close()
            raise TimeoutError(f"{host}: no time left")
        c.timeout = left
        if c.sock:
            c.sock.settimeout(left)
        try:
            c.request("GET", path, headers=headers)
            return c, c.getresponse()
        except (OSError, http.client.HTTPException) as e:
            c.close()
            if not used or isinstance(e, TimeoutError):
                raise           # a kept-open connection may have gone stale: try afresh


def _get(url: str, types, cap: int, deadline: float, head: int = 0) -> bytes:
    """GET with a hard deadline and size cap. head: only the first N bytes."""
    for _ in range(5):
        out = _get1(url, types, cap, deadline, head)
        if isinstance(out, bytes):
            return out
        url = urllib.parse.urljoin(url, out)    # redirect: checked again from scratch
    raise Blocked("too many redirects")


def _get1(url, types, cap, deadline, head):
    host = _check_url(url)
    with _lock:
        gate = _gates.setdefault(host, threading.BoundedSemaphore(_LIMITS.get(host, 8)))
    if not gate.acquire(timeout=max(0.0, deadline - time.monotonic())):
        raise TimeoutError(f"{host}: no time left")
    c = None
    try:
        if _closed.get(host, 0) > time.monotonic():
            raise Blocked(f"{host} asked us to slow down")
        h = {"User-Agent": USER_AGENT, "Accept": ", ".join(sorted(types))}
        if head:
            h["Range"] = f"bytes=0-{head - 1}"
        c, r = _ask(host, url, h, deadline)
        if r.status in (301, 302, 303, 307, 308) and r.headers.get("Location"):
            return str(r.headers["Location"])
        if r.status not in (200, 206):
            if r.status in (403, 429, 503):
                try:
                    pause = float(r.headers.get("Retry-After") or 5)
                except ValueError:
                    pause = 60.0
                _closed[host] = time.monotonic() + min(max(pause, 5.0), 3600)
            raise OSError(f"{host} answered {r.status} {_clean(r.reason, 40)}")
        ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype not in types:
            raise Blocked(f"{host} sent {ctype or 'no content type'}")
        want = r.headers.get("Content-Length") or ""
        if not head and want.isdigit() and int(want) > cap:
            raise Blocked(f"{host}: file is over the size cap")
        out = bytearray()
        while chunk := r.read1(1 << 16):
            out += chunk
            if head and len(out) >= head:
                break
            if len(out) > cap:
                raise Blocked(f"{host}: file is over the size cap")
            if time.monotonic() > deadline:
                raise TimeoutError(f"{host}: too slow")
        if not head and want.isdigit() and len(out) < int(want):
            raise OSError(f"{host}: download was cut short")
        if r.isclosed() and not r.will_close:
            with _lock:
                _idle.setdefault(host, []).append(c)
            c = None
        return bytes(out[:head] if head else out)
    finally:
        if c is not None:
            c.close()
        gate.release()


def _cache(*parts: str) -> Path:
    base = os.environ.get("GLYPHFLIGHT_CACHE")
    if not base:
        from platformdirs import user_cache_dir
        base = user_cache_dir("glyphflight", appauthor=False)
    d = Path(base).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)        # mkstemp keeps files private; a contact sheet is for sharing
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _saved(folder: str, url: str, types, cap: int, deadline: float, ttl: float, head: int = 0) -> bytes:
    name = hashlib.sha256(f"{url}#{head}".encode()).hexdigest()[:32]
    try:
        p = _cache(folder) / name
        if time.time() - p.stat().st_mtime < ttl:
            return p.read_bytes()
    except OSError:
        p = None if not os.access(_try_dir(folder), os.W_OK) else _cache(folder) / name
    data = _get(url, types, cap, deadline, head)
    if folder == "replies":
        d = json.loads(data)        # never save a broken reply or an error
        if isinstance(d, dict) and "error" in d:
            return data
    if p is not None:
        try:
            _write(p, data)
        except OSError:
            pass
    return data


def _try_dir(folder: str) -> str:
    try:
        return str(_cache(folder))
    except OSError:
        return ""


def _json(base: str, params: dict, deadline: float):
    url = base + ("?" + urllib.parse.urlencode(params) if params else "")
    return json.loads(_saved("replies", url, {"application/json"}, JSON_CAP, deadline, REPLY_TTL))


# ---------------------------------------------------------------- words

@dataclass(frozen=True)
class Prompt:
    """What a person typed, taken apart. `terms` runs from exact to broad."""
    subject: str                 # what must be in the picture
    terms: tuple[str, ...]       # ways to ask for the subject, best first
    moods: tuple[str, ...]       # any of MOODS, in the order they were typed
    original: str
    artist: str = ""             # a known artist named in the text
    weights: tuple[float, ...] = field(default=(), repr=False, compare=False)


# mood -> words that ask for it and are not the subject themselves.
MOODS = {
    "storm": "storm storms stormy tempest thunderstorm thunder rain rainy raining rainstorm hurricane windy squall gale",
    "fire": "fire fires fiery burning flames flame flaming blazing ablaze inferno hell infernal embers",
    "mist": "mist misty fog foggy haze hazy smoke smoky steam cloudy ghostly",
    "sea": "sea seas ocean oceans oceanic underwater undersea seaside",
    "night": "night nighttime nights midnight moonlight moonlit dark darkness starlit starry dusk twilight evening nocturnal",
    "gold": "gold golden gilded gilt gleaming glowing",
    "snow": "snow snowy snowing snowstorm blizzard winter wintry ice icy frozen frost frosty",
}
_MOOD = {w: m for m, ws in MOODS.items() for w in ws.split()}
_MOOD_ALSO = {"blizzard": ("storm",), "snowstorm": ("storm",)}
# Subjects that suggest a mood without being used up by it.
_HINT = {"moon": "night", "stars": "night", "aurora": "night", "lightning": "storm", "shipwreck": "storm",
         "volcano": "fire", "lava": "fire", "phoenix": "fire", "eruption": "fire", "wave": "sea",
         "waves": "sea", "sunset": "gold", "sunrise": "gold"}

# What people type -> what cataloguers wrote; the first entry is asked first.
_THEMES = {
    "storm at sea": ["storm at sea", "shipwreck", "stormy sea", "tempest", "rough sea"],
    "city at night": ["city at night", "city night", "moonlight city", "night view", "nocturne"],
    "northern lights": ["aurora borealis", "aurora", "northern lights"],
    "starry night": ["starry night", "night sky", "stars"],
    "night sky": ["night sky", "starry night", "milky way", "stars"],
    "sinking ship": ["shipwreck", "sinking ship", "ship in distress"],
    "forest fire": ["forest fire", "burning forest", "forest"],
    "snow storm": ["snow storm", "blizzard", "snow"],
    "outer space": ["galaxy", "nebula", "stars"],
    "grim reaper": ["death skeleton", "dance of death", "skeleton"],
    "sea monster": ["sea monster", "leviathan", "sea serpent", "kraken"],
    "samurai": ["samurai", "japanese warrior"],
    "angel": ["angel", "archangel", "angels"],
    "skull": ["skull", "vanitas", "skeleton"],
    "volcano": ["volcano", "vesuvius", "eruption"],
    "octopus": ["octopus", "cephalopod"],
    "flowers": ["flowers", "bouquet", "flower"],
    "ship": ["ship", "ships at sea", "sailing ship", "frigate", "warship"],
    "nebula": ["nebula", "supernova remnant"],
    "space": ["galaxy", "nebula", "stars"],
    "wave": ["wave", "great wave", "breakers"],
    "forest": ["forest", "woods"],
    "mermaid": ["mermaid", "siren"],
    "moon": ["moon", "moonlight"],
    "whale": ["whale", "leviathan"],
    "demon": ["demon", "devil", "temptation of saint anthony"],
    "castle": ["castle", "ruins"],
    "kraken": ["kraken", "sea monster", "octopus"],
    "wizard": ["wizard", "magician", "alchemist"],
    "witch": ["witch", "witches", "sorceress"],
    "ninja": ["ninja", "samurai"],
    "viking": ["viking", "viking ship", "norse"],
    "pirate": ["pirate", "pirate ship", "buccaneer"],
    "werewolf": ["werewolf", "wolf"],
    "dinosaur": ["dinosaur", "prehistoric", "iguanodon"],
    "koi": ["koi", "carp"],
    "jellyfish": ["jellyfish", "medusae"],
    "robot": ["robot", "automaton"],
    "spaceship": ["spacecraft", "rocket", "shuttle"],
    "lighthouse": ["lighthouse", "beacon"],
    "knight": ["knight", "knight on horseback", "armor"],
    "phoenix": ["phoenix", "firebird"],
    "kitten": ["kitten", "cat"], "puppy": ["puppy", "dog"], "bunny": ["rabbit", "hare"],
    "raven": ["raven", "crow"], "crow": ["crow", "raven"], "shark": ["shark", "whale"],
    "leopard": ["leopard", "panther"], "panther": ["panther", "leopard"],
    "ghost": ["ghost", "phantom", "apparition"], "devil": ["devil", "demon", "lucifer"],
    "mountain": ["mountain", "mountains", "alps"], "sunset": ["sunset", "sunrise"],
    "butterfly": ["butterfly", "butterflies", "moth"], "snake": ["snake", "serpent"],
    "train": ["train", "locomotive", "railway"], "city": ["city", "cityscape", "skyline"],
    "boat": ["boat", "sailboat", "ship"], "temple": ["temple", "pagoda", "shrine"],
    "galaxy": ["galaxy", "spiral galaxy"], "bridge": ["bridge"], "battle": ["battle", "cavalry"],
    "eagle": ["eagle", "hawk", "falcon"], "peacock": ["peacock", "peafowl"],
}
# thing + mood -> what the two make together
_TOGETHER = {(ship, "storm"): ("shipwreck", "storm at sea") for ship in ("ship", "boat", "sailboat", "frigate")}
_TOGETHER.update({("city", "fire"): ("great fire", "city fire", "conflagration"),
                  ("town", "fire"): ("great fire", "conflagration"), ("mountain", "fire"): ("volcano", "eruption"),
                  ("landscape", "snow"): ("winter landscape", "snow landscape"),
                  ("ship", "fire"): ("burning ship", "naval battle")})
_ALIASES = {"ships": "ship", "stormy sea": "storm at sea", "stormy ocean": "storm at sea", "ocean storm": "storm at sea",
            "sea storm": "storm at sea", "rough sea": "storm at sea", "rough seas": "storm at sea",
            "stormy seas": "storm at sea", "storm in the ocean": "storm at sea", "storm on the ocean": "storm at sea",
            "flower": "flowers", "night city": "city at night", "aurora": "northern lights",
            "aurora borealis": "northern lights", "blizzard": "snow storm", "snowstorm": "snow storm",
            "the reaper": "grim reaper", "reaper": "grim reaper", "sea serpent": "sea monster",
            "wildfire": "forest fire", "giant squid": "kraken", "nebulae": "nebula", "cosmos": "outer space",
            "universe": "outer space"}
# Names in which a mood word is part of the thing itself.
_WHOLE = set(_THEMES) | set(_ALIASES) | {
    "snow leopard", "snowy owl", "snow owl", "snow queen", "sea turtle", "sea horse", "sea lion", "sea dragon",
    "polar bear", "golden eagle", "golden retriever", "golden gate bridge", "golden gate", "gold fish",
    "golden fleece", "night watch", "night heron", "fire engine", "fire opal", "ice cave", "dark knight",
    "sea shell", "sea shells", "sea urchin", "winter palace", "red sea", "dead sea", "black sea"}

_ARTISTS = {a.split()[-1]: a for a in (
    "vincent van gogh|claude monet|katsushika hokusai|utagawa hiroshige|utagawa kuniyoshi|gustave dore|"
    "albrecht durer|francisco goya|william blake|caspar david friedrich|winslow homer|sandro botticelli|"
    "pieter bruegel|hieronymus bosch|michelangelo caravaggio|johannes vermeer|edvard munch|gustav klimt|"
    "john constable|eugene delacroix|theodore gericault|ivan aivazovsky|giovanni piranesi|ernst haeckel|"
    "john audubon|edgar degas|paul cezanne|paul gauguin|georges seurat|pierre renoir|edouard manet|"
    "camille pissarro|henri rousseau|odilon redon|arnold bocklin|thomas cole|frederic church|albert bierstadt|"
    "john waterhouse|peter rubens|kitagawa utamaro|tsukioka yoshitoshi|kawanabe kyosai|alphonse mucha|"
    "franz marc|leonardo da vinci|nicolas poussin|jacopo tintoretto|george stubbs|edwin landseer|"
    "james whistler|john sargent|henry fuseli|john martin|aubrey beardsley|arthur rackham|gustave moreau|"
    "rembrandt|michelangelo|raphael|titian|canaletto|el greco|turner|monet").split("|")}
_ARTISTS.update({"van gogh": "vincent van gogh", "da vinci": "leonardo da vinci", "leonardo": "leonardo da vinci",
                 "turner": "joseph mallord william turner", "caravaggio": "caravaggio", "monet": "claude monet",
                 "friedrich": "caspar david friedrich", "bosch": "hieronymus bosch"})
for _w in ("cole", "church", "martin", "marc", "homer", "vinci", "gogh", "blake", "raphael", "constable"):
    _ARTISTS.pop(_w, None)          # too often a place, a saint or an ordinary word on their own
for _w in ("frederic church", "thomas cole", "john martin", "franz marc", "winslow homer", "william blake",
           "john constable"):
    _ARTISTS[_w] = _w

_STOP = {"a", "an", "the", "of", "at", "in", "on", "and", "with", "by", "to", "for", "from"}
# Words that join things; what stands on either side is a separate thing.
_JOIN = _STOP - {"of", "a", "an", "the"} | {
    "into", "over", "under", "above", "below", "beneath", "behind", "beside", "near", "through", "across", "during",
    "against", "between", "around", "inside", "outside", "among", "within", "while", "vs", "versus", "or", "is",
    "are", "that", "which", "as", "like", "who", "its", "his", "her", "their", "up", "down", "out", "off",
    "next", "front", "surrounded", "covered", "lit", "made", "filled", "full", "wearing", "holding"}
_FILLER = {"please", "wallpaper", "wallpapers", "background", "desktop", "picture", "pictures", "image", "images",
           "photo", "painting", "paintings", "drawing", "artwork", "art", "print", "scene", "animated", "ascii",
           "live", "some", "something", "cool", "epic", "awesome", "beautiful", "amazing", "nice", "really", "very",
           "badass", "majestic", "stunning", "i", "want", "need", "like", "me", "my", "show", "make", "give", "find",
           "get", "can", "you", "would", "of", "a", "an", "the", "with", "just", "maybe", "kind", "style", "vibes",
           "vibe", "aesthetic", "hd", "4k", "one", "to", "see", "have", "love", "us", "im", "thinking"}
_NOT_VERBS = {"king", "ring", "wing", "spring", "lightning", "morning", "evening", "building", "viking", "string",
              "sling", "sailing", "ceiling", "wedding", "pudding", "hunting", "herring", "starling", "duckling"}
# Known words: never "corrected", and what misspellings are corrected to.
_VOCAB = set("""
abbey airship alien alligator alps anchor angel animal ankh antelope apple archer armor armour army astronaut atlas aurora
autumn axe baby balloon bamboo banquet barn bat battle beach bear beast beauty bee beetle bird bison black blossom blue boar boat
bones book borealis bottle bouquet bread bridge brown buddha buffalo building bull bunny burning butterfly cactus calm camel
candle canyon carp castle cathedral cat cats cave cavalry cello centaur cherry chess chicken child children church circus city
cliff cliffs clock cloud clouds coast cobra comet coral cottage couple cow coyote crab crane creature cross crow crowd crown
crystal cyclops dance dancer dancing dark death deer deity demon desert devil dinosaur dog dogs dolphin door dove dragon
dream duck eagle earth eclipse egypt elephant emperor empress eruption eye eyes face fairy falcon fall fantasy farm fairies
feather field fields fight fighting fire fish fisherman flame flames floating flood flower flowers flying forest fountain
fox frog fruit galaxy garden gargoyle garlic geisha ghost giant girl glacier globe goat goddess gods gold golden goose gorilla
grapes grass great green griffin grim guitar hare harbor harbour harvest hawk heart hedgehog helmet hercules heron hill hills
hippo hippopotamus horse horses hound house howling human hummingbird hunt hunter hunting hurricane iceberg insect iris iron
island ivory jaguar japanese jelly jellyfish jesus jungle jupiter king kitten knight kraken lady lake landscape lantern lava
leaf leaves leopard leviathan library light lights lighthouse lightning lily lion lions lizard lobster locomotive lotus magic
maple map market mars marsh mask maze meadow medusa mermaid mermaids meteor midnight milky minotaur mirror mist misty monk
monkey monster moon moonlight moose moth mountain mountains mouse mushroom mushrooms music musician nebula night ninja
northern nymph oak ocean octopus olive orange orchid ostrich otter owl owls oxen pagoda palace palm panda panther parrot
path peach peacock pear pearl pegasus pelican penguin people persian phoenix piano pig pigeon pine pink pirate pirates planet
planets plant polar poppies poppy portrait prince princess puppy purple pyramid pyramids queen rabbit railway rain rainbow raven
reading reaper red reindeer rhino rhinoceros riding river road robot rocket rocks roman rome roof rooster rose roses ruins running
sailing sailboat sailor saint samurai satan saturn scorpion sea seahorse seal serpent shadow shark sheep shell shells ship
ships shipwreck shore shrimp silver sinking siren skeleton skeletons skull skulls sky sleeping smoke snail snake snow snowy
solar soldier soldiers space spaceship sparrow sphinx spider spiral spring squid squirrel stag star starry stars statue
stone stork storm stormy stream street summer sun sunflower sunflowers sunken sunrise sunset swamp swan sword table temple
thunder thunderstorm tiger tigers titan titanic toad tornado tower town train tree trees triton trojan tropical tulip tulips
turtle underwater unicorn valkyrie valley vampire vase venice venus vesuvius viking village vines violin volcano vulture walking
walrus wanderer war warrior warriors water waterfall wave waves whale whales wheat white wild willow wind windmill wine winter
witch witches wizard wolf wolves woman women wood woods world yellow zebra zeus borealis wheel whole house light might right
sight fight eight tight lion loin line mine wine storey story stormed tower lower power flower flour floor clown crown brown
paint point print queer quiet three there where these those about after again under over other
""".split()) | set(_MOOD) | _FILLER | _JOIN | _NOT_VERBS | {w for a in _ARTISTS for w in a.split()} | {
    w for t in list(_THEMES) + list(_WHOLE) for w in t.split()}
_BY_LETTER: dict[str, list[str]] = {}
for _w in sorted(_VOCAB):
    _BY_LETTER.setdefault(_w[0], []).append(_w)

_SPACE = {"nebula", "galaxy", "galaxies", "star", "stars", "space", "moon", "mars", "jupiter",
          "saturn", "venus", "mercury", "neptune", "uranus", "pluto", "planet", "planets", "sun",
          "solar", "earth", "aurora", "comet", "asteroid", "supernova", "astronaut", "rocket",
          "cosmos", "universe", "shuttle", "spaceship", "constellation", "meteor", "telescope", "orbit", "crater", "eclipse", "hubble", "webb", "apollo", "spacecraft",
          "hurricane", "milky", "satellite", "cosmic"}


def _plain(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


_IRREGULAR = {"wolves": "wolf", "women": "woman", "men": "man", "mice": "mouse", "geese": "goose", "oxen": "ox",
              "leaves": "leaf", "children": "child", "armour": "armor", "elves": "elf", "octopi": "octopus",
              "octopuses": "octopus", "volcanoes": "volcano", "volcanos": "volcano", "nebulae": "nebula",
              "leafs": "leaf", "octopus": "octopus", "iris": "iris", "cypress": "cypress", "cypresses": "cypress"}


def _stem(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("es") and w[-3] in "sxzh":
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _words(s) -> list[str]:
    return [_stem(w) for w in re.findall(r"[^\W_]+", _plain(s))]


_SURNAMES = {w for a in _ARTISTS for w in a.split() if len(w) < 7}      # too short to be guessed at


def _typo(a: str, b: str) -> int:
    """Edit distance in which swapping two neighbours counts as one slip."""
    prev2, prev = [], list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            v = min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                v = min(v, prev2[j - 2] + 1)
            row.append(v)
        prev2, prev = prev, row
    return prev[-1]


# Everyday words that look like a slip for one of ours: a flamingo is not flaming, money is not Monet.
_COMMON = set("""
ache acid actor adult agate agent aisle alarm album alley alloy amber ample anger ankle apron arena argue arrow ashes aside aspen
atom attic audio aunt award badge badger bagel baker ball ballet banana band bandit bank banner barber bark barley barrel basil
basin basket bass bath baton beach bead beaker beam bean beard beatles beaver bed beer bell belly belt bench berry bible bike
biker bill bingo birch birth biscuit bishop bite bitter blade blame blank blanket blast blaze blimp blind block blonde blood
board body bold bolt bomb bond bone bonfire boot booth border boss bowl bowling boxer boxing brain brake branch brand brass brave
bread breath brick bride bridal broken bronze broom brush bubble bucket bug bull bullet bump bunker burger burn burner bus bush
butter button cabin cable cage cake camera camp campfire canal cancer candy cane cannon canoe canvas cape captain car caravan card
cards cargo carpet carriage carrot cart cartoon case cash casino cello cellar cement center chain chair chalk champion chance chaos
chapel charm chart chase cheese cheetah chef chemist cherub chest chill chilli chimney chin china chip chips chocolate choir
chrome cider cigar cinema circle circuit clam claw clay clean clear clever climb climber cloak close cloth clover club coach coal
coat cobweb cocoa coconut code coffee coin cola cold collar color colour comb combat comic compass concert cook cookie cool copper
cord cork corn corner corridor cosmos costume cotton couch cough count country court cove cover crack cradle craft crater crash
cream creek crew crib cricket crime crisp crop crush crust crypt cube cup cupid curry curse curtain curve cushion cycle cycling
daisy damp dancers dart date dawn deal dealer deck deep den dentist desk diamond dice diesel diner dinner dirt disco dish diver
diving dock doctor doll dollar donkey donut doodle double dough dozen drain drama drawer dress drift drill drink drive driver
drone drop drought drum drummer drums duke dune dunes dust dusk eel egg eggs elbow elder elk elm ember embers engine engineer
epic fabric face factory fade faith fame fang fashion fast fat father fear feast fence fern ferret ferry fever fiber fiddle fig
file film finger fir fireplace firework fireworks fist flag flamingo flask flat flea fleet flesh flight flint flock floral flute
fly foam fog foil folk food fool foot football forge fork fort fortress fossil foundry frame freedom freeze friday fridge friend
friends frost funeral funny fur furnace gale gambler game gamer games gate gates gear gears gecko gem gems genie gibbon gift
ginger glare glass glasses glitch glitter gloom glove glow glue gnome godzilla golf gondola gospel gown grain grandma grape grave
graveyard gravity greece greek grill grind grit groom grotto ground group grove guard guide gum gun guru hail hair hall hammer
hammock hamster hand hands happy harp hat hatch haze hazel head heat heater heaven hedge heel helicopter hell help hen herb herd
hermit hero heroes hive hockey holiday hollow holly holy home honey hood hoof hook hope horn horns horror hospital hot hotel hour
human hut hyena ice icicle idol igloo ink insects jacket jade jail jam jar jazz jeans jeep jet jewel jewels joker jolly joy judge
juice jump kayak kettle key keys kid kids kilt kings kiss kitchen kite kiwi knife koala label lab lace ladder ladybug lamb lamp
land lane laser laugh laundry lawn leaf leather lemon lemur lens letter letters lime limbo line linen lips liquid little lodge log
loom loop lord lost lotion lounge love lovers luck lunar lunch lung lynx machine maiden mail mall mango manor mantis marble march
mare marine market marsh mason mass mast master match matrix meal meat medal melon melt memory menu mercury mercy metal metro
mice milk mill mime mind mint minister model modern mole mom money monk mosaic mosque moss motel moth mother motor mouth movie
mud mug mule mummy mural muscle museum mushroom myth nail nature navy neck needle neon nerve nest net newt noble noodle north nose
note novel nun nurse nut oasis oats octagon office oil onion opal opera orb orca orchard organ ore oven oyster paddle page pain
paint painter pair pancake pants paper parade paradise park party pass pasta pastry patrol pattern paw peace peak peanut peas
pebble pen pencil people pepper perch perfume pet petal phone photo pickle picnic pie pier pilgrim pill pillow pilot pin pinball
pipe pistol pit pitch pixel pizza plague plain plane plasma plate platypus play player plaza plough plow plug plum pocket poem
poet poker pole police pond pony pool pope popcorn porch port post pot potato potion pottery powder power prayer preacher present
priest prism prison prize prom pug pulse pump pumpkin punch punk puppet puzzle quail quartz quest quilt race racer racing racoon
raccoon radar radio raft rage raid rail ram ranch rapids rat rave ray razor rebel record reef relic retro revenge ribbon rice
rider ring rings riot ritual rivers robe robin rodeo roller rooftop room root rope rover rowing royal ruby rug rugby rum runner
rust saber sack saddle safari sage sail sailor sails salad salmon salt sand sandals sandwich santa satin sauce sauna savanna saw
scale scales scar scare scarf school science scooter score scout screen screw scroll scuba sculpture seat secret seed serene
shade shaman shape shed shelf sheriff shield shine shirt shock shoe shoes shop shot shoulder shovel shower shrine sick sign signal
silence silk silly singer sink sister skate skater skater skating ski skier skiing skin skirt sled sleep sleepy slide slime sloth
slope slow slug smile smith snack snap sniper snooker snorkel snowboard snowflake snowman soap soccer sock soda sofa soft soil
sole solid song soul sound soup south spa spade spark sparks speaker spear speed spell sphere spice spike spill spin spine spirit
spoon sport sports spot spray spruce spy square squad stable stadium staff stage stain stair stairs stall stamp stand stable
statues steak steam steel stem step steps stereo stew stick still sting stomach stool stop store stove straw strange strike string
strong studio stump style submarine suit sugar surf surfer surfing surprise sushi sweat sweater sweet swim swimmer swimming swing
switch symbol table taco tail tailor talk tango tank tape target tart tattoo taxi tea teacher team tears teddy teeth temper
tennis tent terrace terror text theater theatre thief thorn thread throne thumb ticket tide tile time tin toast tomato tomb tongue
tool tools tooth top torch torn tortoise totem touch tough tour towel toy toys track tractor trail trailer trap travel treasure
treat tribe trick trophy truck trumpet trunk truth tub tube tuna tundra tunnel turban turkey twilight twin twins twist ufo
umbrella uncle uniform urban vapor vault vegetable veil velvet venom vest victory video villa villain vine vinyl viper virus
vision voice void volley voodoo voyage wagon waiter wall wallet walnut wand warm wasp waste watch watermelon wax wealth weapon
weasel weather weaver web wedding weed week weird well west wet wheat whip whiskey whisper whistle wig window wing wings wire wish
wool word words work worker workshop worm worms worship wrestler wrist writer yacht yard yarn yoga yoyo zen zeppelin zero zombie
zone zoo zigzag cyberpunk steampunk anime manga vaporwave ferrari porsche lamborghini tesla batman pokemon pikachu mario sonic
minecraft naruto goku gundam hogwarts tokyo kyoto osaka berlin moscow madrid lisbon dublin prague vienna athens cairo delhi mumbai
sydney chicago boston texas florida alaska hawaii california nevada arizona canada mexico brazil peru chile spain france germany
italy norway sweden finland iceland ireland scotland england wales russia china india korea africa america europe asia
""".split())

_SPLIT = {"jelly fish": "jellyfish", "sea horse": "seahorse", "space ship": "spaceship", "sail boat": "sailboat",
          "water fall": "waterfall", "water falls": "waterfall", "light house": "lighthouse", "sun flower": "sunflower",
          "sun flowers": "sunflowers", "sun set": "sunset", "sun rise": "sunrise", "butter fly": "butterfly",
          "dragon fly": "dragonfly", "rain bow": "rainbow", "thunder storm": "thunderstorm", "star fish": "starfish",
          "wind mill": "windmill", "humming bird": "hummingbird", "air plane": "airplane", "air ship": "airship",
          "ship wreck": "shipwreck", "moon light": "moonlight", "rain forest": "rainforest", "were wolf": "werewolf"}

_SLIPS = {"gohg": "gogh", "lillies": "lilies", "lillys": "lilies", "elefant": "elephant", "teh": "the", "nite": "night", "wiht": "with", "adn": "and", "thru": "through", "pic": "picture",
          "pics": "pictures", "foto": "photo", "xmas": "christmas", "n": "and", "w": "with"}


def _spell(w: str) -> str:
    if w in _SLIPS:
        return _SLIPS[w]
    if len(w) < 4 or w in _VOCAB or _stem(w) in _VOCAB or w.isdigit() or w in _shelf_words()\
            or w in _COMMON or _stem(w) in _COMMON:
        return w
    if len(w) == 4:             # too short to guess at, except for one missing letter
        return next((v for v in _BY_LETTER.get(w[0], ()) if len(v) == 5 and any(
            v[:i] + v[i + 1:] == w for i in range(1, 5))), w)
    room = 1 if len(w) < 8 else 2
    near = [(d, abs(len(w) - len(v)), v) for v in _BY_LETTER.get(w[0], ())
            if len(v) > 3 and v not in _SURNAMES and abs(len(w) - len(v)) <= room and (d := _typo(w, v)) <= room]
    if w.endswith("ing"):
        near = [t for t in near if t[2].endswith("ing")]
    if near:
        return min(near)[2]
    if w.endswith("s") and (fixed := _spell(w[:-1])) != w[:-1]:
        return fixed
    return w


def _verb(w: str) -> bool:
    return len(w) > 5 and w.endswith("ing") and w not in _NOT_VERBS and _MOOD.get(w) is None


def _known(phrase: str) -> str | None:
    """The theme this phrase names, if any; plurals count."""
    phrase = _ALIASES.get(phrase, phrase)
    if phrase in _THEMES:
        return phrase
    one = " ".join(_stem(w) for w in phrase.split())
    one = _ALIASES.get(one, one)
    return one if one in _THEMES else None


def _corrected(original: str) -> list[str]:
    """The words of a request with slips of the keyboard put right."""
    joined = re.sub(r"\s*[&+]\s*|\s*,\s+", " and ", original.strip(" ,&+"))
    plain = " ".join(re.findall(r"[^\W_]+", re.sub(r"['\u2019]s\b|['\u2019]", "", _plain(joined))))
    for apart, whole in _SPLIT.items():
        plain = re.sub(rf"\b{apart}\b", whole, plain)
    return [_spell(w) for w in plain.split()[:40]]


def parse_prompt(text: str) -> Prompt:
    """Take apart plain words: "a dragon in a storm at night" is a dragon, with storm and night."""
    original = _clean(text, 300)
    raw = _corrected(original)

    # Drop "show me a cool picture of", and "wallpaper" at the end.
    toks = list(raw)
    while toks and toks[0] in _FILLER:
        toks.pop(0)
    while toks and toks[-1] in _FILLER | _JOIN:
        toks.pop()
    toks = toks or [w for w in raw if w not in _STOP] or raw

    # A known artist, with or without "by".
    artist = ""
    for size in (4, 3, 2, 1):
        for i in range(len(toks) - size + 1):
            name = " ".join(toks[i:i + size])
            if not artist and (name in _ARTISTS or size > 1 and name in _ARTISTS.values()):
                artist = _ARTISTS.get(name, name)
                rest = toks[:i] + toks[i + size:]
                while rest and rest[-1] in _FILLER | _JOIN:
                    rest.pop()
                while rest and rest[0] in _FILLER | _JOIN:
                    rest.pop(0)
                toks = rest
    named = artist.split()[-1] if artist else ""

    moods: list[str] = []

    def mood(m):
        if m not in moods:
            moods.append(m)
    whole = " ".join(w for w in toks if w not in ("a", "an", "the"))
    if not _known(whole):
        # Weather and sky words that only set the scene for something else.
        scene = re.sub(r"\b(rough|raging|choppy|angry|wild|crashing) (seas?|oceans?|waters?|waves)\b", "stormy sea", whole)
        scene = re.sub(r"\b(night|dark|starry|stormy|golden|misty|cloudy) (sky|skies)\b", r"\1", scene)
        scene = re.sub(r"\b(heavy|thick|deep|dense|falling|pouring|bright|raging|full) (?=(%s)\b)" % "|".join(_MOOD),
                       "", scene)
        if any(w not in _MOOD and w not in _JOIN and w != "of" for w in scene.split()):
            whole = scene
    if _known(whole):
        kept = whole.split()
        for w in kept:
            if w in _MOOD:
                mood(_MOOD[w])
    else:
        # Protect names such as "snow leopard", then take the mood words out.
        kept, i = [], 0
        seq = whole.split()
        while i < len(seq):
            size = next((k for k in (3, 2) if " ".join(seq[i:i + k]) in _WHOLE and i + k <= len(seq)
                         and not all(w in _MOOD or w in _JOIN for w in seq[i:i + k])
                         and not any(w in _JOIN for w in seq[i:i + k])), 0)
            if size:
                kept += seq[i:i + size]
                for w in seq[i:i + size]:
                    if w in _MOOD and _known(" ".join(seq[i:i + size])):
                        mood(_MOOD[w])
                i += size
                continue
            w = seq[i]
            i += 1
            if w in _MOOD:
                mood(_MOOD[w])
                for m in _MOOD_ALSO.get(w, ()):
                    mood(m)
                if i < len(seq) and seq[i] == "breathing":
                    i += 1
                kept.append("")          # a gap: what was joined to it is dangling now
            else:
                kept.append(w)
        # Joining words and verbs count only between two things that are both still here.
        def link(w):
            return w in _JOIN or w == "of" or _verb(w)

        def thing_next(j):              # a gap directly before a word was only its adjective
            while j < len(kept) and (kept[j] and link(kept[j])):
                j += 1
            return any(kept[j:j + 1]) or any(x and not link(x) for x in kept[j + 1:j + 2])
        out: list[str] = []
        for j, w in enumerate(kept):
            if not w or (w in _JOIN or w == "of" or _verb(w) and out) and (
                    not out or out[-1] in _JOIN or not thing_next(j + 1)):
                continue
            out.append(w)
        while out and (out[-1] in _JOIN or out[-1] == "of"):
            out.pop()
        if any(w not in _FILLER and w not in _JOIN for w in out):
            kept = out
        else:                            # nothing but mood: then the mood is the subject
            kept = whole.split()
    for w in kept:
        if w in _HINT or _stem(w) in _HINT:
            mood(_HINT.get(w) or _HINT[_stem(w)])
    subject = " ".join(kept)

    # Things in the subject, split where words join them. The first is the main one.
    things: list[list[str]] = [[]]
    for j, w in enumerate(kept):
        if w in _JOIN or _verb(w) and things[-1] and j + 1 < len(kept):
            things.append([])
        else:
            things[-1].append(w)
    things = [t for t in things if t]
    found: dict[str, float] = {}

    def add(term, weight):
        if term and weight > found.get(term, 0):
            found[term] = weight

    def ways(words, weight):
        name = " ".join(words)
        theme = _known(name)
        if theme:
            for t, k in zip(_THEMES[theme], (1.0, 0.92, 0.8, 0.72, 0.66)):
                add(t, weight * k)
            add(name, weight * 0.9)
            return
        add(name, weight)
        if "of" in words[1:-1]:          # "tower of babel": babel, then tower
            k = words.index("of", 1)
            add(" ".join(words[k + 1:]), weight * 0.8)
            add(" ".join(words[:k]), weight * 0.6)
        elif len(words) > 1:             # "great white shark": white shark, shark
            for k in range(1, len(words)):
                part = " ".join(words[k:])
                if _known(part):
                    ways(words[k:], weight * 0.86)
                    break
                add(part, weight * (0.9 - 0.06 * k))
    if things:
        if len(things) > 1 and not _known(subject):
            add(" ".join(w for t in things for w in t), 1.0)
            ways(things[0], 0.84)
            for t in things[1:3]:
                add(" ".join(t), 0.3)
        else:
            ways(things[0] if len(things) == 1 else kept, 1.0)
    for m in moods:                      # a ship in a storm is catalogued as a shipwreck
        for k, t in enumerate(_TOGETHER.get((_stem(things[0][-1]), m), ()) if things else ()):
            add(t, 1.06 - k * 0.02)
    if not subject and artist:
        subject = named if artist != "vincent van gogh" else "van gogh"
        add(subject, 1.0)
    ranked = sorted(found, key=lambda t: -found[t])[:8]
    return Prompt(subject, tuple(ranked), tuple(moods), original, artist, tuple(found[t] for t in ranked))


def _clean(s, limit=300) -> str:
    """Text from a source, safe to print: no markup, no control characters."""
    s = html.unescape(re.sub(r"<[^>]{0,2000}>", " ", str(s or "")))
    s = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def _asks(p: Prompt) -> list[str]:
    """What to send to the sources: the subject, the fuller phrase, then other words for it."""
    if not p.terms:
        return []
    if p.artist and p.subject in p.artist:
        return [p.artist]
    name = "van gogh" if p.artist.endswith("van gogh") else p.artist.split()[-1] if p.artist else ""
    out = [f"{name} {p.terms[0]}".strip()]
    rest = [name, *p.terms[1:]] if name else list(p.terms[1:])
    if p.moods and not any(w in _MOOD for w in p.terms[0].split()):
        # A subject of several words needs its simpler form more than it needs the mood.
        rest.insert(1 if len(p.terms[0].split()) > 1 else 0, f"{p.terms[0]} {p.moods[0]}")
    return list(dict.fromkeys(filter(None, out + rest)))


def _int(v) -> int:
    try:
        return max(0, int(float(v)))
    except (TypeError, ValueError, OverflowError):
        return 0


# ---------------------------------------------------------------- licences

def _licence(name) -> tuple[str, str] | None:
    """(label, url) for a licence we accept, else None. Must match in full."""
    s = _plain(name).strip().replace("_", "-")
    if s in {"pd", "pdm", "public domain", "public domain mark", "public domain mark 1.0"}:
        return PD
    if re.fullmatch(r"cc[- ]?0([- ]1\.0)?( universal)?", s) or s == "cc-zero":
        return CC0
    m = re.fullmatch(r"cc[- ]by(?:[- ]([1-4]\.[05]))?", s)
    if m:
        v = m.group(1) or "4.0"
        return f"CC BY {v}", f"https://creativecommons.org/licenses/by/{v}/"
    return None


_NASA_OK = re.compile(
    r"(nasa|jpl|caltech|jpl caltech|gsfc|goddard|goddard space flight center|msfc|jsc|ksc|arc|ames|"
    r"ames research center|grc|larc|ssc|afrc|stsci|space telescope science institute|"
    r"hubble heritage team|hubble heritage|the hubble heritage team|aura|cxc|sao|cfa|"
    r"harvard smithsonian cfa|swri|msss|asu|arizona state university|university of arizona|"
    r"univ of arizona|u of arizona|ssi|space science institute|sdo|soho|aia|noaa|usgs|"
    r"university of wisconsin|ucla|mps|dlr|ida|psi|lpi|jhuapl|johns hopkins university applied "
    r"physics laboratory|carnegie institution of washington|goddard sdo|ssc caltech|earth "
    r"observatory|visible earth|gsfc sdo|erau|esa)")


def _nasa_ok(d: dict) -> bool:
    """True only if every party named in the credit is NASA or a NASA mission partner."""
    desc = _plain(d.get("description"))
    credit = _plain(d.get("secondary_creator") or "")
    who = _plain(d.get("photographer") or "")
    everything = " ".join([desc, credit, who, _plain(d.get("title")), _plain(d.get("rights"))])
    if re.search(r"©|\(c\)|copyright|courtesy|all rights|permission|licen[cs]ed|getty|"
                 r"reuters|associated press|spacex|boeing|eso\b", everything):
        return False
    m = re.search(r"(?:image |photo |picture )?credits?\s*:\s*(.{3,200}?)(?:\n|\.\s|\.$|$)", desc)
    for c in filter(None, [credit, m.group(1) if m else ""]):
        c = re.sub(r"\b(image|photo|credits?|acknowledge?ment)\b:?", " ", c)
        parts = [re.sub(r"[^a-z ]+", " ", p) for p in re.split(r"[/,;&|]|\band\b|-(?=caltech)", c)]
        parts = [" ".join(p.split()) for p in parts if p.strip(" .-")]
        if not any("nasa" in p for p in parts) or not all(
                _NASA_OK.fullmatch(p) or p.startswith("nasa ") for p in parts):
            return False
    # A named photographer is fine only where the person is NASA staff.
    return not who or "nasa" in who


# ---------------------------------------------------------------- sources
# Each takes the expanded query and a deadline; yields Art with score 0.
# parse_* are pure so they can be tested on saved replies.

def _kind(s) -> str:
    s = _plain(s)
    for k, pat in (("photo", r"photograph|albumen|gelatin silver|daguerreotype|\bphotos?\b|negative"),
                   ("object", r"ceramic|porcelain|textile|silk panel|jewel|sculpture|metalwork|"
                              r"\barmor|vessel|costume|furniture|glass|\bcoin|netsuke|jade|ivory|"
                              r"lacquer|earthenware|bronze|enamel|embroider|tapestry|woven|"
                              r"\bbook\b|\bfan\b|carving|\btiles?\b"),
                   ("print", r"print|engrav|etching|lithograph|woodcut|woodblock|mezzotint|aquatint"),
                   ("painting", r"painting|\boil\b|tempera|hanging scroll|handscroll|canvas|fresco|"
                                r"miniature|folding screen"),
                   ("drawing", r"drawing|watercolou?r|gouache|\bink\b|chalk|pastel|graphite")):
        if re.search(pat, s):
            return k
    return "image"


def _many(jobs, deadline: float) -> list:
    """Run jobs together; whatever is not done by the deadline is dropped."""
    out, errs = [], []
    pool = ThreadPoolExecutor(max(1, min(12, len(jobs))))
    fs = [pool.submit(j) for j in jobs]
    wait(fs, max(0.0, deadline - time.monotonic()))
    pool.shutdown(wait=False, cancel_futures=True)
    for f in fs:
        if f.done() and not f.cancelled():
            if f.exception() is None:
                out.append(f.result())
            else:
                errs.append(f.exception())
    if not out:
        raise errs[0] if errs else TimeoutError("no reply in time")
    return out


def parse_cleveland(d) -> list[Art]:
    out = []
    for x in d.get("data") or []:
        img = (x.get("images") or {}).get("print") or {}
        web = (x.get("images") or {}).get("web") or {}
        if x.get("share_license_status") != "CC0" or x.get("copyright") or not img.get("url"):
            continue
        by = _clean(((x.get("creators") or [{}])[0] or {}).get("description"), 80)
        by = re.sub(r"\s*\(.*", "", by)
        out.append(_art(f"cma-{x['id']}", "Cleveland Museum of Art", x.get("title"), by,
                        x.get("creation_date"), CC0, x.get("url"), img["url"], img.get("width"),
                        img.get("height"), web.get("url") or img["url"], x.get("creditline"),
                        x.get("type"), " ".join(map(str, [x.get("technique") or "",
                                                           (x.get("description") or "")[:500]]))))
    return out


def _cleveland(terms, deadline):
    f = "id,title,creation_date,type,technique,description,share_license_status,copyright,images,url,creators,creditline"
    jobs = [lambda q=q, t=t: _json("https://openaccess-api.clevelandart.org/api/artworks/",
                                   {"q": q, "has_image": 1, "cc0": 1, "limit": 30, "type": t, "fields": f}, deadline)
            for i, q in enumerate(terms[:3]) for t in (("Painting", "Print", "Drawing") if i == 0 else ("Painting", "Print"))]
    return [a for d in _many(jobs, deadline) for a in parse_cleveland(d)]


def parse_chicago(d) -> list[Art]:
    out = []
    for x in d.get("data") or []:
        iid = str(x.get("image_id") or "")
        if x.get("is_public_domain") is not True or x.get("copyright_notice") or not re.fullmatch(r"[0-9a-f-]{36}", iid):
            continue
        th = x.get("thumbnail") or {}
        w, h = _int(th.get("width")), _int(th.get("height"))
        base = f"https://www.artic.edu/iiif/2/{iid}/full/"
        big = w if max(w, h) <= 3000 or not w else round(w * 3000 / max(w, h))
        tags = " ".join([str(t) for t in x.get("subject_titles") or []]
                        + [str(t) for t in x.get("term_titles") or [] if re.search(r"culture or style|\bscreens?\b", str(t))])
        alt = str(th.get("alt_text") or "")
        if not alt.startswith("A work made of"):    # their filler, says nothing of the subject
            tags += " " + alt
        out.append(_art(f"aic-{x['id']}", "Art Institute of Chicago", x.get("title"), x.get("artist_title"),
                        x.get("date_display"), CC0, f"https://www.artic.edu/artworks/{_int(x['id'])}",
                        f"{base}{big or 1686},/0/default.jpg", w, h, f"{base}400,/0/default.jpg",
                        x.get("credit_line"), x.get("artwork_type_title"),
                        tags))
    return out


def _chicago(terms, deadline):
    f = ("id,title,artist_title,date_display,is_public_domain,image_id,thumbnail,artwork_type_title,"
         "subject_titles,term_titles,credit_line,copyright_notice")

    def ask(q):
        body = {"q": q, "limit": 50, "fields": f.split(","), "query": {"bool": {"filter": [
            {"term": {"is_public_domain": True}},
            {"terms": {"artwork_type_title.keyword": ["Painting", "Print", "Drawing and Watercolor"]}}]}}}
        return _json("https://api.artic.edu/api/v1/artworks/search",
                     {"params": json.dumps(body, separators=(",", ":"))}, deadline)
    jobs = [lambda q=q: ask(q) for q in terms[:3]]
    return [a for d in _many(jobs, deadline) for a in parse_chicago(d)]


def parse_met(x) -> list[Art]:
    img, small = x.get("primaryImage"), x.get("primaryImageSmall")
    if x.get("isPublicDomain") is not True or x.get("rightsAndReproduction") or not img:
        return []
    tags = " ".join(str(t.get("term") or "") for t in x.get("tags") or [])
    return [_art(f"met-{x['objectID']}", "The Met", x.get("title"), x.get("artistDisplayName"),
                 x.get("objectDate"), CC0, f"https://www.metmuseum.org/art/collection/search/{_int(x['objectID'])}",
                 img, 0, 0, small or img, x.get("creditLine"),
                 f"{x.get('classification')} {x.get('objectName')} {x.get('medium')}", tags)]


def _met(terms, deadline):
    api = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
    # Few and gentle: a burst of requests here is answered with 403 for a while.
    asks = [(terms[0], "tags", "Paintings"), (terms[0], "title", "Prints"), (terms[0], "tags", "Prints"),
            (terms[min(1, len(terms) - 1)], "title", "Paintings")]

    def ask(q, by, m):
        return _json(api, {"q": q, by: "true", "medium": m, "hasImages": "true", "limit": 10}, deadline)
    found = _many([lambda a=a: ask(*a) for a in asks], deadline - 1.5)
    lists = [d.get("objectIDs") or [] for d in found]
    ids = list(dict.fromkeys(l[i] for i in range(10) for l in lists if i < len(l)))[:18]
    if not ids:
        return []
    get = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"
    return [a for d in _many([lambda i=i: _json(f"{get}{int(i)}", {}, deadline) for i in ids], deadline)
            for a in parse_met(d)]


def parse_nasa(d) -> list[Art]:
    out = []
    for it in (d.get("collection") or {}).get("items") or []:
        x = (it.get("data") or [{}])[0]
        links = [l for l in it.get("links") or [] if l.get("render") == "image"]
        if x.get("media_type") != "image" or not links or not _nasa_ok(x):
            continue
        jpg = [l for l in links if re.search(r"\.(jpe?g|png)$", _plain(l.get("href")))]
        big = max(jpg, key=lambda l: _int(l.get("width")) * _int(l.get("height")), default=None)
        small = min((l for l in jpg if _int(l.get("width")) >= 300), key=lambda l: _int(l.get("width")), default=big)
        if not big:
            continue
        nid = str(x.get("nasa_id"))
        q = lambda u: urllib.parse.quote(str(u), safe=":/~%")
        out.append(_art(f"nasa-{nid}", "NASA", x.get("title"), x.get("secondary_creator") or "NASA",
                        str(x.get("date_created") or "")[:4], ("Public domain (NASA)", NASA_TERMS),
                        "https://images.nasa.gov/details/" + urllib.parse.quote(nid, safe=""),
                        q(big["href"]), big.get("width"), big.get("height"), q(small["href"]),
                        x.get("secondary_creator") or "NASA", "space",
                        " ".join(map(str, x.get("keywords") or [])) + " " + str(x.get("description") or "")[:300]))
    return out


def _nasa(terms, deadline):
    jobs = [lambda q=q: _json("https://images-api.nasa.gov/search",
                              {"q": q, "media_type": "image", "page_size": 100}, deadline) for q in terms[:2]]
    return [a for d in _many(jobs, deadline) for a in parse_nasa(d)]


def parse_wellcome(d) -> list[Art]:
    out = []
    for x in d.get("results") or []:
        loc = (x.get("locations") or [{}])[0]
        lic = _licence({"cc-0": "cc0"}.get((loc.get("license") or {}).get("id"), (loc.get("license") or {}).get("id")))
        state = [(c.get("status") or {}).get("id") for c in loc.get("accessConditions") or []]
        m = re.fullmatch(r"https://iiif\.wellcomecollection\.org/image/([\w.-]+)/info\.json", str(loc.get("url")))
        if not lic or not m or any(s not in (None, "open") for s in state):
            continue
        src = x.get("source") or {}
        base = f"https://iiif.wellcomecollection.org/image/{m.group(1)}"
        who = ((src.get("contributors") or [{}])[0].get("agent") or {}).get("label")
        out.append(_art(f"wellcome-{x['id']}", "Wellcome Collection", src.get("title"), who, "", lic,
                        f"https://wellcomecollection.org/works/{urllib.parse.quote(str(src.get('id')), safe='')}/images?id={x['id']}",
                        f"{base}/full/!3000,3000/0/default.jpg", 0, 0, f"{base}/full/!400,400/0/default.jpg",
                        loc.get("credit") or "Wellcome Collection", src.get("title"), ""))
    return out


def _wellcome(terms, deadline):
    jobs = [lambda q=q: _json("https://api.wellcomecollection.org/catalogue/v2/images",
                              {"query": q, "locations.license": "pdm,cc-0,cc-by", "pageSize": 40,
                               "include": "source.contributors"}, deadline) for q in terms[:2]]
    return [a for d in _many(jobs, deadline) for a in parse_wellcome(d)]


_WM_STEPS = (3840, 1920, 1280)     # sizes Wikimedia keeps ready; others are refused


def parse_commons(d) -> list[Art]:
    out = []
    for p in (d.get("query") or {}).get("pages") or []:
        ii = (p.get("imageinfo") or [{}])[0]
        m = {k: (v or {}).get("value") for k, v in (ii.get("extmetadata") or {}).items()}
        short, code = _licence(m.get("LicenseShortName")), m.get("License")
        # Both fields must be acceptable when both are given.
        if not short or (code and not _licence(code)) or m.get("Restrictions"):
            continue
        if str(m.get("NonFree") or "").lower() in ("1", "true") or ii.get("mime") not in IMAGE_TYPES:
            continue
        # Uploads of modern work are mostly snapshots, and the likeliest to be wrongly labelled.
        date = _clean(m.get("DateTimeOriginal"), 60)
        years = [int(y) for y in re.findall(r"(?<!\d)(1\d{3}|20\d\d)(?!\d)", date)]
        if years and max(years) > 1955:
            continue
        w, h, thumb, url = _int(ii.get("width")), _int(ii.get("height")), str(ii.get("thumburl") or ""), str(ii.get("url") or "")
        if short[0].startswith("CC BY") and m.get("LicenseUrl"):
            u = str(m["LicenseUrl"]).replace("http://", "https://")
            if u.startswith("https://creativecommons.org/licenses/by/"):
                short = (short[0], u)
        if "/330px-" in thumb:
            step = next((s for s in _WM_STEPS if s < w), None)
            if step:
                url = thumb.replace("/330px-", f"/{step}px-")
        name = m.get("ObjectName") if "QS:" not in str(m.get("ObjectName")) else None
        name = name or re.sub(r"^File:|\.\w+$", "", str(p.get("title")))
        text = " ".join(str(m.get(k) or "") for k in ("Categories", "ImageDescription"))[:900]
        out.append(_art(f"commons-{_int(p.get('pageid'))}", "Wikimedia Commons", name, m.get("Artist"),
                        re.sub(r"\s*(date )?QS:.*", "", date), short, ii.get("descriptionurl"), url, w, h, thumb or url,
                        m.get("Attribution") or m.get("Credit"),
                        "image" if not date else "painting" if re.search(r"painting|oil on", _plain(text)) else text, text))
    return out


def _commons(terms, deadline):
    # One request at a time, and as few as will do: they limit hard.
    params = {"action": "query", "format": "json", "formatversion": 2, "generator": "search",
              "gsrnamespace": 6, "gsrlimit": 40, "prop": "imageinfo",
              "iiprop": "url|size|mime|extmetadata", "iiurlwidth": 330,
              "iiextmetadatafilter": "LicenseShortName|License|LicenseUrl|Restrictions|NonFree|ObjectName|"
                                     "Artist|DateTimeOriginal|Attribution|Credit|Categories|ImageDescription"}
    def ask(q):
        params["gsrsearch"] = f"{q} painting hastemplate:Artwork filetype:bitmap"
        for pause in (1, 0):
            d = _json("https://commons.wikimedia.org/w/api.php", params, deadline)
            if "error" not in d:
                return parse_commons(d)
            if "too-busy" not in str(d["error"].get("code")):
                break
            time.sleep(pause)       # often busy for just a moment: one more try
        raise OSError("commons: " + _clean(d["error"].get("info"), 120))

    # With a mood, the whole phrase goes first: "tiger snow", then "tiger".
    whole = terms[1:2] if len(terms) > 1 and terms[1].startswith(terms[0] + " ") else []
    arts: list[Art] = []
    for i, q in enumerate([*whole, terms[0], *terms[1:2]][:2]):
        try:
            arts += ask(q)
        except (OSError, http.client.HTTPException):
            if not arts:
                raise
            break
        if len(arts) >= 6 and i >= len(whole):
            break
    return arts


SOURCES = {"cleveland": _cleveland, "chicago": _chicago, "met": _met,
           "nasa": _nasa, "wellcome": _wellcome, "commons": _commons}


def _art(id, source, title, artist, year, lic, page, image, w, h, thumb, credit, kind, text) -> Art:
    title, artist, year = _clean(title, 160) or "Untitled", _clean(artist, 80), _clean(year, 40)
    credit = _clean(credit, 160)
    line = ", ".join(t.rstrip(". ") for t in (title, artist, year) if t) + ". " + source
    if credit and "http" not in credit and _plain(credit) not in _plain(line):
        line += f", {credit}"
    return Art(re.sub(r"[^\w.-]", "_", str(id))[:80], source, title, artist, year, lic[0], lic[1],
               str(page or ""), str(image), _int(w), _int(h), str(thumb),
               credit=f"{line} ({lic[0]})", kind=kind if kind == "space" else _kind(kind), text=_clean(text, 900))


# ---------------------------------------------------------------- ranking

_KIND = {"painting": 1.0, "print": 0.93, "space": 1.0, "drawing": 0.8, "image": 0.6, "photo": 0.45, "object": 0.12}
_DULL = re.compile(
    r"title ?page|frontispiece|\bpages?\b|\bleaf\b|folio|manuscript|\bmap\b|\bplan of|diagram|"
    r"bookplate|book cover|alphabet|\btext\b|sketch(es)?\b|stud(y|ies)\b|ornament|design for|"
    r"trade ?card|advertis|label|letter\b|initial\b|playing card|poster|ticket|cartoon|caricature|"
    r"satire|fragment|textile|\bverso\b|sheet of|portrait of|bust of|graph\b|chart\b|"
    r"artist.?s? concept|test\b|logo|engineer|workers?\b|briefing|ceremony|launch pad|team\b|surgeon|"
    r"daoyin|acupunct|exercises|astrolog|moxibust|herbal|pharmac|medic|"
    r"x.?ray|radiograph|reflectogram|\bdetails?\b|building|hospital|collage|montage|(three|four|five|six) famous|\w+ views\b|various|coat of arms|surimono|snuff|\bjar\b|\bvase\b|\bbowl\b|calendar")
_GRIM = re.compile(
    r"dissect|syphilis|disease|lesion|tumou?r|cancer|lepro|autopsy|corpse|deform|amputat|"
    r"surg(ery|ical)|execution|lynch|slave|nude|naked|rape|genital|penis|vagina|foetus|fetus|"
    r"cadaver|wound|suicide|massacre|trephin|patholog|fracture")


# Things that merely share the word.
_NOT = {"lion": r"sea.?lion|dandelion|lion (wharf|inn|house|gate)", "dragon": r"dragon.?(tree|fl(y|ies)|arum|root|cave)|dracaena",
        "tiger": r"tiger.?(lily|lilies|moth)", "star": r"star.?fish", "ship": r"ship'?s (boy|mate|doctor|surgeon)",
        "wolf": r"wolf ?gang|\b(mr|mrs|von|de) wolf", "moon": r"honeymoon", "comet": r"\bhms\b|yacht|steamer|racehorse|black comet", "eagle": r"spread eagle"}


def _relevance(a: Art, p: Prompt) -> float:
    """0..1: how sure the words make us that the picture shows the thing."""
    title, body = _words(a.title), set(_words(a.text))
    best = 0.0
    if p.artist and p.subject in p.artist:      # only the artist was asked for
        return 0.95 if _by(a, p) else 0.0
    for t, weight in zip(p.terms, p.weights):
        want = [w for w in _words(t) if w not in _STOP]
        if not want:
            continue
        inn = sum(w in title for w in want) / len(want)
        near = sum(w in title or w in body for w in want) / len(want)
        r = 0.0
        if inn == 1:
            # Best when the title is mostly the subject; long catalogue titles that
            # mention it late usually show it small.
            late = max(title.index(w) for w in want) - len(want) + 1
            if len(body) > 14 and not any(w in body for w in want):
                late += 5           # described at length without mentioning it
            r = 0.74 + 0.26 * min(1.0, 2.5 * len(want) / len(title)) - 0.035 * min(10, max(0, late - 1))
        elif near == 1:
            r = 0.22 + 0.48 * inn       # only the description mentions it: often a detail
        elif near >= 0.5 and len(want) > 1:
            r = 0.25 * near
        best = max(best, r * weight)
    if p.artist and _by(a, p):      # nothing else fits, but it is by the right hand
        best = max(best, 0.45)
    return best


def _by(a: Art, p: Prompt) -> bool:
    return bool(p.artist) and _stem(p.artist.split()[-1]) in _words(a.artist)


def _size_score(w: int, h: int) -> float:
    if not w or not h:
        return 0.8
    long, ratio = max(w, h), w / h
    s = float(np.clip((long - 700) / 1100, 0.05, 1))
    # 16:10 is ideal; a tall page still crops well to about 1:1.6.
    off = abs(math.log(ratio / 1.5))
    return s * float(np.clip(1.12 - 0.45 * off, 0.12, 1)) * (0.35 if off > 1.25 else 1)


def _spacey(p: Prompt) -> bool:
    words = set(_words(" ".join(p.terms)))
    return bool(words & {_stem(w) for w in _SPACE}) or {"city", "night"} <= words


def _meta(a: Art, p: Prompt) -> float:
    s = _relevance(a, p) * _KIND.get(a.kind, 0.5) * _size_score(a.width, a.height)
    t = _plain(a.title)
    if _DULL.search(t):
        s *= 0.5
    if re.search(r"folding screen|\bscreens?\b", _plain(a.text)):
        s *= 0.75               # small figures on a wide pale ground
    if _GRIM.search(t):
        s *= 0.25
    asked = set(_words(" ".join(p.terms)))
    if p.artist:
        s *= 1.0 if _by(a, p) else 0.5
    if p.moods:                 # a small bonus: the subject always comes first
        said = set(_words(a.title)) | set(_words(a.text))
        hits = sum(any(_stem(w) in said for w in MOODS[m].split()) for m in p.moods)
        s *= 1 + 0.25 * min(hits, 2)
    if any(w in _words(p.subject) and re.search(pat, t) for w, pat in _NOT.items()):
        s *= 0.4
    if not asked & {"portrait", "woman", "man", "king", "queen"} and (
            re.match(r"(mrs?|miss|sir|lady|lord|captain|dr)\b", t) or "portrait" in _words(a.text)):
        s *= 0.6                # a sitter called Flower, not flowers
    if not re.search(r"[a-z]{3}", re.sub(r"\b[a-z]*\d\w*", "", t)):
        s *= 0.4                # the "title" is only a file number
    if a.kind == "space" and not _spacey(p):
        s *= 0.1                # "dragon" at NASA is a capsule
    return s


def _open(data: bytes, max_side: int) -> Image.Image:
    """Decode untrusted bytes to RGB, no larger than max_side."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        im = Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP"))
    px = im.width * im.height
    if px > MAX_PIXELS or (im.format != "JPEG" and px > MAX_PIXELS_NOT_JPEG) or min(im.size) < 16:
        raise Blocked(f"picture size {im.width}x{im.height} refused")
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "P", "PA"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def _trim(L: np.ndarray) -> tuple[int, int, int, int]:
    """Cut away paper margins, mounts and scan borders: y0, y1, x0, x1."""
    h, w = L.shape
    y0, y1, x0, x1 = 0, h, 0, w
    my, mx = int(h * 0.3), int(w * 0.3)

    def busy(axis):             # which rows (or columns) hold more than one tone
        v = np.sort(L[y0:y1, x0:x1], axis=axis)
        k = v.shape[axis] - 1
        return np.take(v, round(k * 0.88), axis) - np.take(v, round(k * 0.12), axis) >= 26
    for _ in range(3):
        was = (y0, y1, x0, x1)
        b = np.flatnonzero(busy(1))
        y0, y1 = (min(my, y0 + int(b[0])), max(h - my, y0 + int(b[-1]) + 1)) if len(b) else (my, h - my)
        b = np.flatnonzero(busy(0))
        x0, x1 = (min(mx, x0 + int(b[0])), max(w - mx, x0 + int(b[-1]) + 1)) if len(b) else (mx, w - mx)
        if was == (y0, y1, x0, x1):
            break
        # Step over the ragged edge between one border and the next.
        y0, y1, x0, x1 = y0 + 2, y1 - 2, x0 + 2, x1 - 2
    return y0, y1, x0, x1


def _small(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    k = 256 / max(h, w)
    return rgb if k == 1 else cv2.resize(
        rgb, (max(48, round(w * k)), max(48, round(h * k))), interpolation=cv2.INTER_AREA)


def look(rgb: np.ndarray) -> dict:
    """Measure a thumbnail: how well would it carry a wallpaper?"""
    lab = cv2.cvtColor(_small(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)

    def rim(v):
        e = np.concatenate([v[:4].reshape(-1, 3), v[-4:].reshape(-1, 3),
                            v[:, :4].reshape(-1, 3), v[:, -4:].reshape(-1, 3)])
        g = np.median(e, 0)
        return g, float((np.linalg.norm(e - g, axis=1) < 14).mean()), e
    outer, outer_even, e = rim(lab)
    # A mid-grey, colourless surround is a studio backdrop, certainly so round a colourful thing.
    grey = float(((np.hypot(e[:, 1] - 128, e[:, 2] - 128) < 6) & (e[:, 0] > 45) & (e[:, 0] < 215)).mean())
    warm = float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean())
    backdrop = grey > 0.85 and (warm > 12 or outer_even > 0.55 and outer[0] < 165)
    y0, y1, x0, x1 = _trim(lab[..., 0])
    kept = (y1 - y0) * (x1 - x0) / lab[..., 0].size
    lab = lab[y0:y1, x0:x1]
    L = lab[..., 0]
    h, w = L.shape
    ground, even, _ = rim(lab)
    dist = np.linalg.norm(lab - ground, axis=2)
    # Local activity: flat means wall, paper or backdrop.
    mu = cv2.blur(L, (9, 9))
    act = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - mu * mu, 0))
    pale = float(((act < 5) & (mu > 105)).mean())
    dark = float(((act < 3) & (mu < 40)).mean())
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1)
    edges = float((np.hypot(gx, gy) > 90).mean())
    lo, hi = np.percentile(L, (3, 97))
    # Subject: what differs from the surround, joined up.
    m = cv2.GaussianBlur(dist, (0, 0), 4)
    t = max(12.0, float(cv2.threshold(np.clip(m, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)[0]))
    n, _lbl, st, ce = cv2.connectedComponentsWithStats((m > t).astype(np.uint8))
    area = off = 0.0
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = float(st[i, cv2.CC_STAT_AREA]) / (h * w)
        off = float(math.hypot(ce[i][0] / w - 0.5, ce[i][1] / h - 0.5))
    # Large shapes survive heavy blurring (the squint test); fine mush does not.
    squint = float(cv2.GaussianBlur(L, (0, 0), 7).std())
    return dict(contrast=float(hi - lo), edges=edges, pale=pale, dark=dark, even=even, area=area,
                off=off, squint=squint, ground=float(ground[0]), kept=kept, backdrop=float(backdrop),
                deep=float((cv2.GaussianBlur(L, (0, 0), 3) < 95).mean()),
                chroma=float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean()))


def _picture(f: dict) -> float:
    """0..1 from look()."""
    up = lambda v, a, b: float(np.clip((v - a) / (b - a), 0, 1))
    s = 0.26 * up(f["contrast"], 70, 190) + 0.12 * up(f["edges"], 0.02, 0.2)
    s += 0.28 * up(f["squint"], 9, 36) + 0.12 * up(f["area"], 0.04, 0.28)
    s += 0.08 * (1 - up(f["off"], 0.12, 0.4)) + 0.14 * up(f["chroma"], 4, 24)
    s *= 1 - 0.7 * up(f["pale"], 0.22, 0.7)
    s *= 1 - 0.6 * up(f["dark"], 0.75, 0.97)
    s *= 1 - 0.25 * (1 - up(f["kept"], 0.4, 0.75))
    if f["backdrop"]:
        s *= 0.45               # a thing photographed in a studio
    # A scene with its own darkness makes a far better wallpaper than a drawing alone on paper.
    blank = up(f["ground"], 130, 190) * up(f["even"], 0.35, 0.8)
    return s * (1 - 0.35 * blank) * (0.85 + 0.3 * up(f["deep"], 0.12, 0.5))


def _suits(rgb: np.ndarray, moods) -> float:
    """1.0 to 1.15: does the picture already have the light the words ask for?"""
    if not moods:
        return 1.0
    lab = cv2.cvtColor(_small(rgb), cv2.COLOR_RGB2LAB).astype(np.float32)
    y0, y1, x0, x1 = _trim(lab[..., 0])
    L, a, b = lab[y0:y1, x0:x1].reshape(-1, 3).mean(0) - (0, 128, 128)
    dark, pale = np.clip((130 - L) / 80, 0, 1), np.clip((L - 120) / 80, 0, 1)
    fit = {"night": dark, "storm": 0.8 * dark, "fire": np.clip(a / 18, 0, 1) * np.clip(b / 18, 0, 1),
           "gold": np.clip(b / 28, 0, 1), "sea": np.clip(-b / 10, 0, 1), "mist": 0.6 * pale, "snow": 0.7 * pale}
    return 1 + 0.15 * float(max(fit[m] for m in moods))


def _hash(rgb: np.ndarray) -> np.ndarray:
    """Perceptual hash of what is inside the margins."""
    g = cv2.cvtColor(_small(rgb), cv2.COLOR_RGB2GRAY)
    y0, y1, x0, x1 = _trim(g.astype(np.float32))
    g = cv2.resize(g[y0:y1, x0:x1], (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].ravel()[1:]
    return d > np.median(d)


def _thumb(a: Art, deadline: float) -> np.ndarray:
    return np.asarray(_open(_saved("thumbs", a.thumb_url, IMAGE_TYPES, THUMB_CAP, deadline, 30 * 86400), 480))


def _true_size(a: Art, deadline: float) -> tuple[int, int]:
    """Size of the original for sources whose search does not say."""
    if a.source == "Wellcome Collection":
        d = _json(a.image_url.split("/full/")[0] + "/info.json", {}, deadline)
        return _int(d.get("width")), _int(d.get("height"))
    from PIL import ImageFile
    p = ImageFile.Parser()
    p.feed(_saved("heads", a.image_url, IMAGE_TYPES, THUMB_CAP, deadline, 30 * 86400, head=96 << 10))
    return p.image.size if p.image else (0, 0)


_notes: list[str] = []


def notes() -> list[str]:
    """Plain-language remarks about the last search, such as a source that was down."""
    return list(_notes)


def search(query: str, n: int = 12, sources: list[str] | None = None) -> list[Art]:
    """The best n reusable pictures of `query`, best first. [] if none are found.

    `query` is plain words, such as "a dragon in a storm at night". Pictures of the
    whole phrase come first, then of its subject, then of near synonyms; the mood
    only breaks ties and never stands in for the subject.
    """
    out = _search(query, n, sources, 1)
    if not out and any("time" in r or "arrive" in r for r in _notes):
        out = _search(query, n, sources, 2.5)      # a slow line: ask again with more patience
    return out


def _search(query: str, n: int, sources: list[str] | None, patience: float) -> list[Art]:
    t0 = time.monotonic()
    prompt, remarks = parse_prompt(query), []
    _notes.clear()
    asks = _asks(prompt)
    names = list(SOURCES) if sources is None else list(sources)
    bad = [s for s in names if s not in SOURCES]
    if bad:
        raise ValueError(f"unknown source {bad[0]!r}; choose from {', '.join(SOURCES)}")
    if sources is None and not _spacey(prompt):
        names.remove("nasa")        # for "dragon" it only has the capsule
    if not asks or not names or n < 1:
        return []

    # Ask every source at once. As each answers, rank its finds on words and start
    # fetching thumbnails of the best, so one slow source does not hold up the rest.
    end, by_api = t0 + SEARCH_BUDGET * patience, t0 + API_BUDGET * patience
    last = end + SLOW_EXTRA
    pool = ThreadPoolExecutor(len(names) + 28)
    asked = {pool.submit(SOURCES[s], asks, by_api - 0.3): s for s in names}
    share = max(PER_SOURCE, math.ceil(2 * n / len(names)))
    looks, seen = {}, set()

    def judge(a: Art):
        rgb = _thumb(a, last)
        h, w = rgb.shape[:2]
        words = _meta(a, prompt) if a.width else _meta(replace(a, width=w * 9, height=h * 9), prompt) * 0.9
        rgb = _small(rgb)
        score = words ** 0.8 * (0.12 + 0.88 * _picture(look(rgb))) * _suits(rgb, prompt.moods)
        return replace(a, score=round(score, 4)), _hash(rgb)

    todo = set(asked)
    while todo and time.monotonic() < by_api + 0.2:
        done, todo = wait(todo, max(0.0, by_api + 0.2 - time.monotonic()), FIRST_COMPLETED)
        for f in done:
            if f.exception() is not None:
                remarks.append(f"{asked[f]}: skipped, {_clean(f.exception(), 120) or type(f.exception()).__name__}")
                continue
            best = sorted(((_meta(a, prompt), i, a) for i, a in enumerate(f.result())), key=lambda t: (-t[0], t[1]))
            best = [a for s, _i, a in best if s > 0.1 and not (a.id in seen or seen.add(a.id))]
            looks.update((pool.submit(judge, a), a) for a in best[:share])
    remarks += [f"{asked[f]}: skipped, no reply in time" for f in todo]

    wait(looks, max(0.0, end - 0.8 - time.monotonic()))
    while sum(f.done() for f in looks) < min(n + 4, len(looks)) and time.monotonic() < last - 0.8:
        wait([f for f in looks if not f.done()], 0.25, FIRST_COMPLETED)
    judged = [f.result() for f in looks if f.done() and not f.cancelled() and f.exception() is None]
    if len(judged) < len(looks):
        remarks.append(f"{len(looks) - len(judged)} of {len(looks)} thumbnails did not arrive")
        # Unseen ones go in at a discount: on a slow line some answer beats none.
        judged += [(replace(a, score=round(_meta(a, prompt) ** 0.8 * 0.35, 4)), None)
                   for f, a in looks.items() if not f.done() or isinstance(
                       f.exception(), (TimeoutError, ConnectionError, socket.gaierror))]
    judged.sort(key=lambda j: (-j[0].score, j[0].id))

    # Learn the true size of likely winners whose source did not give one.
    unsure = [i for i, (a, _h) in enumerate(judged[:n + 6]) if not a.width]
    sizes = {i: pool.submit(_true_size, judged[i][0], max(end, time.monotonic() + 1)) for i in unsure}
    wait(sizes.values(), max(0.7, end - time.monotonic()))
    pool.shutdown(wait=False, cancel_futures=True)
    for i, f in sizes.items():
        a, hsh = judged[i]
        if f.done() and not f.cancelled() and f.exception() is None and all(f.result()):
            w, h = f.result()
            judged[i] = replace(a, width=w, height=h, score=round(
                a.score * min(1.1, 1.1 * _size_score(w, h) / max(0.05, _size_score(w * 99, h * 99))), 4)), hsh
        else:
            judged[i] = replace(a, score=round(a.score * 0.85, 4)), hsh

    # Best first, without near-copies or a run of one title.
    out, hashes, titles = [], [], {}
    for a, hsh in sorted(judged, key=lambda j: (-j[0].score, j[0].id)):
        key = " ".join(_words(a.title)[:4])
        # On Commons a repeated title is usually a detail or a copy of the same picture.
        if titles.get(key, 0) >= (1 if a.source == "Wikimedia Commons" else 2) or hsh is not None and any(int((hsh != o).sum()) <= 14 for o in hashes):
            continue
        titles[key] = titles.get(key, 0) + 1
        if hsh is not None:
            hashes.append(hsh)
        out.append(a)
    _notes[:] = remarks
    for r in remarks:
        log.info("%s", r)
    if sources is None:
        out = _with_shelf(out, prompt)
    return out[:n]


def _with_shelf(found: list[Art], prompt: Prompt) -> list[Art]:
    """Put the hand-picked pictures first, unless the search found the fuller phrase in a title."""
    picked, covers = from_shelf(prompt)
    ids = {a.id for a in picked}
    found = [a for a in found if a.id not in ids]
    if covers >= 1:
        return picked + found
    want = set(_gist(prompt.subject))
    exact = [a for a in found if want <= set(_words(a.title)) and a.score > 0.35]
    return exact + picked + [a for a in found if a not in exact]


# ---------------------------------------------------------------- the shelf

# Pictures chosen by eye for the subjects people ask for most. Museums' own search engines
# often answer "wolf" with a man called Wolf; these are what a person would have picked.


@functools.lru_cache(maxsize=1)
def _shelf() -> tuple:
    """((keys, Art), ...) from shelf.json; each key is a set of word stems."""
    fields = {f.name for f in dataclasses.fields(Art)}
    path = Path(__file__).with_name("shelf.json")
    if not path.is_file():
        return ()
    rows = []
    for row in json.loads(path.read_text(encoding="utf-8")):
        art = Art(**{k: v for k, v in row.items() if k in fields})
        _hints[art.id] = {k: row[k] for k in ("aim", "ground") if k in row}
        _names[art.id] = row["for"]
        rows.append((tuple(frozenset(_gist(name)) for name in row["for"]), art))
    return tuple(rows)


@functools.lru_cache(1)
def _shelf_words() -> frozenset:
    """Every word a shelf picture answers to: spelt right by definition."""
    _shelf()
    return frozenset(w for names in _names.values() for name in names for w in _plain(name).split())


_hints: dict = {}
_names: dict = {}


def hints(art: Art) -> dict:
    """What was noted by hand about a shelf picture: `aim`, the (x, y) that matters most, and `ground`."""
    _shelf()
    return _hints.get(art.id, {})


# Words that say little without the word before them.
_VAGUE = frozenset(_stem(w) for w in "machine game room car engine tool board player station shop building man woman field show party table box set".split())


def shows(art: Art, prompt: Prompt) -> bool:
    """Whether the main thing asked for is named anywhere in what is known about the picture."""
    if on_shelf(art) or not prompt.terms:
        return True
    names = set(_gist(" ".join((art.title, art.text, art.artist))))
    thing = _gist(prompt.subject)
    if len(thing) > 1 and thing[-1] in _VAGUE:  # any machine is not a pinball machine
        return set(thing[-2:]) <= names
    wanted = {w for t in prompt.terms[:5] for w in _gist(t)[-1:]}
    return bool(names & wanted) or any(w in names for w in _gist(prompt.artist))


def on_shelf(art: Art) -> bool:
    return any(art.id == a.id for _keys, a in _shelf())


def _gist(text) -> list[str]:
    """The words of a phrase that carry meaning, as stems."""
    return [w for w in _words(text) if w not in _STOP and w not in _JOIN and w not in _FILLER]


# What a painter's name alone brings up first.
_FAMOUS = {"Starry Night", "Water Lilies", "The Night Watch", "Rain, Steam and Speed", "The Kiss", "Knight, Death, and the Devil"}


def from_shelf(p: Prompt) -> tuple[list[Art], float]:
    """Hand-picked pictures for a prompt, best first, and how much of the subject they cover (0..1)."""
    subject, said = _gist(p.subject), set(_gist(" ".join(_corrected(p.original))))
    if not said:
        return [], 0.0
    if p.artist and p.subject in p.artist:  # only a painter's name: any of their pictures will do
        works = list({art.id: art for _keys, art in _shelf() if _by(art, p)}.values())
        works.sort(key=lambda art: art.title not in _FAMOUS)
        return [replace(art, score=round(1 - 0.01 * n, 2)) for n, art in enumerate(works)], 1.0 if works else 0.0
    # The thing itself is the last word before anything joined to it: a "great white shark" on a beach.
    first = []
    for w in _plain(p.subject).split():
        if first and (w in _JOIN or w == "of" or _verb(w)):
            break
        first.append(w)
    whole = "of" in p.subject.split()
    head = (_gist(" ".join(first)) or subject or [""])[-1]
    moods = {_stem(w) for w in _MOOD}
    must = set(subject) - moods or set(subject)
    found = []
    for i, (keys, art) in enumerate(_shelf()):
        if p.artist and not _by(art, p):
            continue
        fits = [k for k in keys if k <= said and (must <= k or head in k and not whole)]
        if fits:
            key = max(fits, key=len)
            found.append((-len(key), i, len(key & must) / max(1, len(must)), art))
    found.sort(key=lambda f: f[:2])
    if not found:
        return [], 0.0
    return [replace(art, score=round(1 - 0.01 * n, 2)) for n, (*_x, art) in enumerate(found)], found[0][2]


# ---------------------------------------------------------------- output

def _allowed(a: Art) -> bool:
    return a.license_url == NASA_TERMS and a.source == "NASA" or _licence(
        a.license) is not None


def _scaled(art: Art) -> str:
    """A scaled copy of a Wikimedia original: that server often refuses originals but still hands out copies."""
    m = re.fullmatch(r"https://upload\.wikimedia\.org/wikipedia/commons/(\w/\w\w)/([^/?]+\.(?:jpe?g|png))(?:\?.*)?", art.image_url, re.I)
    wide = max((w for w in (960, 1280, 1920) if w < art.width), default=0)
    return f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{m[1]}/{m[2]}/{wide}px-{m[2]}" if m and wide else ""


def fetch(art: Art, max_side: int = 6000) -> Path:
    """Download a picture once; returns a JPEG path. Credit is beside it as .json."""
    if not _allowed(art):
        raise ValueError(f"licence {art.license!r} is not public domain, CC0 or CC BY")
    max_side = int(np.clip(int(max_side), 64, 12000))
    slug = re.sub(r"[^a-z0-9]+", "-", _plain(art.title)).strip("-")[:40] or "art"
    key = hashlib.sha256(f"{art.image_url}|{max_side}".encode()).hexdigest()[:16]
    path = _cache("art") / f"{slug}-{key}.jpg"
    side = path.with_suffix(".json")
    if path.is_file() and side.is_file():
        return path
    try:
        data = _get(art.image_url, IMAGE_TYPES, IMAGE_CAP, time.monotonic() + 180)
    except OSError:
        smaller = _scaled(art)
        if not smaller:
            raise
        data = _get(smaller, IMAGE_TYPES, IMAGE_CAP, time.monotonic() + 120)
    im = _open(data, max_side)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=95, subsampling=0, icc_profile=None)
    info = {k: v for k, v in asdict(art).items() if k not in ("score", "text")}
    info.update(saved_width=im.width, saved_height=im.height,
                sha256=hashlib.sha256(buf.getvalue()).hexdigest())
    # Credit first: a picture in the cache never lacks its credit.
    _write(side, json.dumps(info, ensure_ascii=False, indent=2).encode())
    _write(path, buf.getvalue())
    return path


def _font(size: int):
    p = Path(__file__).with_name("fonts") / "DejaVuSansMono-Bold.ttf"
    try:
        return ImageFont.truetype(str(p), size)
    except OSError:
        return ImageFont.load_default(size)


def contact_sheet(arts: list[Art], out) -> Path:
    """A numbered sheet of thumbnails (1 = first in the list)."""
    if not arts:
        raise ValueError("nothing to show")
    out = Path(out)
    cols, cw, ch, cap = min(4, len(arts)), 400, 300, 62
    rows = -(-len(arts) // cols)
    sheet = Image.new("RGB", (cols * cw, rows * (ch + cap)), (12, 12, 14))
    d, big, small = ImageDraw.Draw(sheet), _font(20), _font(13)
    end = time.monotonic() + 15

    def get(a):
        try:
            return Image.fromarray(_thumb(a, end))
        except (OSError, ValueError, SyntaxError, http.client.HTTPException, Image.DecompressionBombError):
            return None

    def fit(s, font, room):
        while s and d.textlength(s, font=font) > room:
            s = s[:-2].rstrip("…") + "…" if len(s) > 2 else ""
        return s
    with ThreadPoolExecutor(8) as pool:
        pics = list(pool.map(get, arts))
    for i, (a, im) in enumerate(zip(arts, pics)):
        x, y = i % cols * cw, i // cols * (ch + cap)
        if im is not None:
            im = ImageOps.contain(im, (cw - 12, ch - 10), Image.LANCZOS)
            sheet.paste(im, (x + (cw - im.width) // 2, y + 6 + (ch - 10 - im.height) // 2))
        else:
            d.text((x + 20, y + ch // 2), "(no preview)", font=small, fill=(130, 130, 130))
        num = str(i + 1)
        nw = d.textlength(num, font=big)
        d.text((x + 8, y + ch + 6), num, font=big, fill=(255, 190, 70))
        tx = x + 18 + nw
        room = cw - 28 - nw
        d.text((tx, y + ch + 5), fit(a.title, small, room), font=small, fill=(240, 240, 240))
        d.text((tx, y + ch + 23), fit(", ".join(filter(None, [a.artist, a.year])) or "date unknown", small, room),
               font=small, fill=(175, 175, 180))
        size = f" {a.width}x{a.height}" if a.width else ""
        d.text((tx, y + ch + 41), fit(f"{a.source}, {a.license}{size}", small, room), font=small, fill=(130, 150, 170))
    fmt = {".png": "PNG", ".webp": "WEBP"}.get(out.suffix.lower(), "JPEG")
    buf = io.BytesIO()
    sheet.save(buf, fmt, quality=90)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, buf.getvalue())
    return out
