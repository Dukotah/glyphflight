"""Finding art: licences, plain-words prompts, ranking and safe downloads. Offline unless marked `net`."""
import copy
import io
import json
import socket
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from glyphflight import find

FIX = Path(__file__).with_name("fixtures")
LATER = 1e12


def saved(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("GLYPHFLIGHT_CACHE", str(tmp_path / "cache"))
    find._closed.clear()


@pytest.fixture(autouse=True)
def offline(request, monkeypatch):
    if "net" not in request.keywords:
        def no(*a, **k):
            raise OSError("no network in tests")
        monkeypatch.setattr(find, "_connect", no)


def jpeg(w=600, h=400, kind="subject"):
    im = Image.new("RGB", (w, h), (238, 232, 215) if kind != "subject" else (12, 10, 20))
    d = ImageDraw.Draw(im)
    if kind == "subject":
        d.ellipse((w * .25, h * .15, w * .75, h * .9), fill=(215, 120, 50))
        for i in range(0, w // 2, 9):
            d.line((w * .25 + i, h * .2, w * .4 + i / 2, h * .85), fill=(250, 220, 150), width=2)
    else:
        d.rectangle((w * .47, h * .45, w * .53, h * .52), fill=(120, 110, 100))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


def art(**k):
    base = dict(id="x-1", source="The Met", title="Dragon", artist="A", year="1800", license="CC0 1.0",
                license_url=find.CC0[1], page="https://example.org/1", image_url="https://example.org/1.jpg",
                width=3000, height=2000, thumb_url="https://example.org/t.jpg", kind="print")
    return find.Art(**{**base, **k})


# ---- licences

@pytest.mark.parametrize("name,label", [
    ("Public domain", "Public domain"), ("pd", "Public domain"), ("pdm", "Public domain"), ("CC0", "CC0 1.0"),
    ("cc-zero", "CC0 1.0"), ("CC BY 4.0", "CC BY 4.0"), ("cc-by-2.5", "CC BY 2.5"), ("cc-by", "CC BY 4.0")])
def test_licence_accepted(name, label):
    assert find._licence(name)[0] == label


@pytest.mark.parametrize("name", [
    "CC BY-SA 4.0", "cc-by-nc-4.0", "CC BY-ND 2.0", "cc-by-nc-sa", "GFDL", "No restrictions", "Attribution",
    "Copyrighted free use", "In copyright", "", None, "unknown", "CC BY 4.0 or CC BY-SA 4.0", "PD?", "Fair use"])
def test_licence_refused(name):
    assert find._licence(name) is None


@pytest.mark.parametrize("name,parse", [
    ("cleveland", find.parse_cleveland), ("chicago", find.parse_chicago), ("met_object", find.parse_met),
    ("nasa", find.parse_nasa), ("wellcome", find.parse_wellcome), ("commons", find.parse_commons)])
def test_every_source_parses_to_reusable_art(name, parse):
    arts = parse(saved(name))
    assert arts
    for a in arts:
        assert find._allowed(a) and a.license_url.startswith("https://")
        assert a.title and a.page.startswith("https://") and a.license in a.credit and a.source in a.credit
        for u in (a.image_url, a.thumb_url):
            find._check_url(u)


def _set(d, path, value):
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value


@pytest.mark.parametrize("name,parse,path,value", [
    ("cleveland", find.parse_cleveland, ("data", 0, "share_license_status"), "Copyrighted"),
    ("cleveland", find.parse_cleveland, ("data", 0, "share_license_status"), None),
    ("cleveland", find.parse_cleveland, ("data", 0, "copyright"), "© Someone"),
    ("chicago", find.parse_chicago, ("data", 0, "is_public_domain"), False),
    ("chicago", find.parse_chicago, ("data", 0, "is_public_domain"), "true"),
    ("chicago", find.parse_chicago, ("data", 0, "copyright_notice"), "© 2001"),
    ("met_object", find.parse_met, ("isPublicDomain",), False),
    ("met_object", find.parse_met, ("rightsAndReproduction",), "© Estate"),
    ("wellcome", find.parse_wellcome, ("results", 0, "locations", 0, "license", "id"), "cc-by-nc"),
    ("wellcome", find.parse_wellcome, ("results", 0, "locations", 0, "license"), None),
    ("commons", find.parse_commons, ("query", "pages", 0, "imageinfo", 0, "extmetadata", "LicenseShortName", "value"), "CC BY-SA 4.0"),
    ("commons", find.parse_commons, ("query", "pages", 0, "imageinfo", 0, "extmetadata", "License", "value"), "cc-by-sa-4.0"),
    ("commons", find.parse_commons, ("query", "pages", 0, "imageinfo", 0, "extmetadata", "Restrictions"), {"value": "trademarked"}),
    ("commons", find.parse_commons, ("query", "pages", 0, "imageinfo", 0, "extmetadata", "DateTimeOriginal"), {"value": "2012-06-23"}),
    ("nasa", find.parse_nasa, ("collection", "items", 0, "data", 0, "description"), "Lovely. Credit: NASA/Jane Doe Photography"),
    ("nasa", find.parse_nasa, ("collection", "items", 0, "data", 0, "secondary_creator"), "ESO/NASA"),
    ("nasa", find.parse_nasa, ("collection", "items", 0, "data", 0, "description"), "Copyright 2009 A. Person"),
    ("nasa", find.parse_nasa, ("collection", "items", 0, "data", 0, "photographer"), "Jane Doe")])
def test_unclear_rights_are_dropped(name, parse, path, value):
    d = saved(name)
    before = {a.id for a in parse(copy.deepcopy(d))}
    _set(d, path, value)
    assert len(parse(d)) == len(before) - 1


def test_commons_fixture_holds_a_share_alike_file_and_it_is_dropped():
    d = saved("commons")
    assert "SA" in json.dumps(d) and len(find.parse_commons(d)) < len(d["query"]["pages"])


def test_fetch_refuses_a_licence_we_do_not_accept():
    with pytest.raises(ValueError):
        find.fetch(art(license="CC BY-NC 4.0"))


# ---- plain words

@pytest.mark.parametrize("text,subject,moods", [
    ("a dragon in a storm at night", "dragon", ["storm", "night"]),
    ("dragon", "dragon", []),
    ("storm at sea", "storm at sea", ["storm", "sea"]),
    ("northern lights", "northern lights", []),
    ("city at night", "city at night", ["night"]),
    ("samurai fighting a demon", "samurai fighting demon", []),
    ("great white shark", "great white shark", []),
    ("snow leopard in a blizzard", "snow leopard", ["snow", "storm"]),
    ("a castle in the fog", "castle", ["mist"]),
    ("fire breathing dragon", "dragon", ["fire"]),
    ("a burning city", "city", ["fire"]),
    ("golden tiger", "tiger", ["gold"]),
    ("lighthouse in rough seas", "lighthouse", ["storm", "sea"]),
    ("old sailing ship on a stormy ocean", "old sailing ship", ["storm", "sea"]),
    ("phoenix rising from the flames", "phoenix", ["fire"]),
    ("tiger in the snow", "tiger", ["snow"]),
    ("underwater octopus", "octopus", ["sea"]),
    ("wolves howling at the moon", "wolves howling at moon", ["night"]),
    ("red dragon and golden tiger", "red dragon and tiger", ["gold"]),
    ("fire", "fire", ["fire"]),
    ("ocean", "ocean", ["sea"]),
    ("show me a cool picture of a skull on fire please", "skull", ["fire"]),
    ("tower of babel", "tower of babel", []),
    ("Mount Fuji", "mount fuji", []),
    ("quetzalcoatl", "quetzalcoatl", []),
    # slips of the finger
    ("drgaon", "dragon", []), ("samuri in teh snow", "samurai", ["snow"]), ("skul", "skull", []),
    ("elephent in the mist", "elephant", ["mist"]), ("octupus", "octopus", []),
    ("volcanoe erupting at nite", "volcano", ["night", "fire"]),
    # real words that look like slips
    ("stork", "stork", []), ("tower", "tower", []), ("crown", "crown", []), ("horse", "horse", [])])
def test_parse_prompt(text, subject, moods):
    p = find.parse_prompt(text)
    assert (p.subject, list(p.moods), p.original) == (subject, moods, text)
    assert p.terms and len(p.terms) == len(p.weights) and list(p.weights) == sorted(p.weights, reverse=True)


@pytest.mark.parametrize("text,artist,subject", [
    ("van gogh wheat field", "vincent van gogh", "wheat field"),
    ("the great wave by Hokusai", "katsushika hokusai", "great wave"),
    ("hokusai", "katsushika hokusai", "hokusai"),
    ("monet water lilies", "claude monet", "water lilies"),
    ("Albrecht Dürer rhinoceros", "albrecht durer", "rhinoceros")])
def test_artists(text, artist, subject):
    p = find.parse_prompt(text)
    assert (p.artist, p.subject) == (artist, subject)


def test_terms_go_from_exact_to_broad():
    assert find.parse_prompt("great white shark").terms[:2] == ("great white shark", "shark")
    t = find.parse_prompt("samurai fighting a demon").terms
    assert t[0] == "samurai demon" and t[1] == "samurai" and t[-1] == "demon"


def test_a_ship_in_a_storm_is_a_shipwreck():
    assert find.parse_prompt("a sailing ship in a storm").terms[0] == "shipwreck"
    assert "ship" in find.parse_prompt("a sailing ship in a storm").terms


def test_plurals_match():
    assert find.parse_prompt("wolves").terms[0] == "wolves"
    assert find._relevance(art(title="A wolf"), find.parse_prompt("wolves")) > 0.9
    assert find._relevance(art(title="Owls"), find.parse_prompt("owl")) > 0.9


@pytest.mark.parametrize("text", ["", "   ", "!!!", "the", "\x00\x1b[31m", "a" * 5000, "🐉", "龍", "of of of", "-" * 400])
def test_parse_prompt_survives_anything(text):
    p = find.parse_prompt(text)
    assert "\x1b" not in p.original and len(p.original) <= 300
    find._asks(p)


def test_all_moods_are_the_seven():
    assert set(find.MOODS) == {"storm", "fire", "mist", "sea", "night", "gold", "snow"}
    assert set(find._HINT.values()) <= set(find.MOODS)


# ---- ranking

def test_subject_beats_mood():
    p = find.parse_prompt("a dragon in a storm at night")
    dragon, storm = art(title="Dragon"), art(title="Storm at night")
    both = art(title="Dragon in a storm")
    assert find._meta(both, p) > find._meta(dragon, p) > 0
    assert find._meta(storm, p) == 0


def test_metadata_order():
    p = find.parse_prompt("dragon")
    good = find._meta(art(), p)
    assert good > find._meta(art(kind="object"), p) * 3
    assert good > find._meta(art(width=500, height=330), p) * 2
    assert good > find._meta(art(width=9000, height=900), p) * 2
    assert good > find._meta(art(title="Dragon tree in a garden"), p) * 2
    assert good > find._meta(art(title="Bowl with dragon ornament"), p)


def test_picture_order():
    def score(b):
        return find._picture(find.look(np.asarray(find._open(b, 480))))
    assert score(jpeg()) > 2 * score(jpeg(kind="blank"))


def test_margins_are_trimmed():
    im = np.full((200, 300), 235, np.float32)
    rng = np.random.default_rng(1)
    im[40:160, 50:250] = rng.integers(0, 255, (120, 200))
    y0, y1, x0, x1 = find._trim(im)
    assert abs(y0 - 40) < 6 and abs(y1 - 160) < 6 and abs(x0 - 50) < 6 and abs(x1 - 250) < 6


@pytest.mark.parametrize("value", [0, 128, 255])
def test_flat_pictures_do_not_crash(value):
    im = np.full((60, 400, 3), value, np.uint8)
    assert 0 <= find._picture(find.look(im)) <= 1
    find._hash(im)


# ---- search

def fake_net(monkeypatch, broken=()):
    routes = {"openaccess-api.clevelandart.org": "cleveland", "api.artic.edu": "chicago",
              "images-api.nasa.gov": "nasa", "api.wellcomecollection.org": "wellcome",
              "commons.wikimedia.org": "commons"}
    asked = []

    def get(url, types, cap, deadline, head=0):
        host = find._check_url(url)
        asked.append(url)
        if host in broken:
            raise OSError(f"{host} answered 503")
        if host in routes:
            return (FIX / f"{routes[host]}.json").read_bytes()
        if host == "collectionapi.metmuseum.org":
            return (FIX / ("met_object.json" if "/objects/" in url else "met_search.json")).read_bytes()
        if url.endswith("info.json"):
            return b'{"width": 3550, "height": 2030}'
        # A different picture for every address, so none is taken for a copy.
        big = np.random.default_rng(zlib.crc32(url.encode())).integers(0, 255, (5, 7, 3), np.uint8)
        b = io.BytesIO()
        Image.fromarray(big).resize((420, 300)).save(b, "JPEG")
        return b.getvalue()
    monkeypatch.setattr(find, "_get", get)
    return asked


def test_search(monkeypatch):
    fake_net(monkeypatch)
    arts = find.search("a dragon in a storm")
    assert arts and all(find._allowed(a) and "ragon" in a.title for a in arts)
    assert [a.score for a in arts] == sorted((a.score for a in arts), reverse=True)
    assert len({a.id for a in arts}) == len(arts)
    assert len(find.search("dragon", n=2)) == 2
    assert {a.source for a in find.search("dragon", sources=["wellcome"])} == {"Wellcome Collection"}


def test_a_source_that_is_down_is_skipped_with_a_note(monkeypatch):
    fake_net(monkeypatch, broken={"commons.wikimedia.org", "api.artic.edu"})
    monkeypatch.setattr(find, "API_BUDGET", 60)      # a busy computer must not turn "down" into "too slow"
    monkeypatch.setattr(find, "SEARCH_BUDGET", 90)
    assert find.search("dragon")
    assert sum("503" in n for n in find.notes()) == 2


def test_everything_down_gives_nothing_but_notes(monkeypatch):
    def get(*a, **k):
        raise OSError("down")
    monkeypatch.setattr(find, "_get", get)
    assert find.search("zeppelin") == []
    assert find.notes()
    assert all(find.on_shelf(a) for a in find.search("nebula"))
    assert len(find.notes()) == len(find.SOURCES)


def test_a_hanging_source_does_not_hold_up_the_search(monkeypatch):
    fake_net(monkeypatch)
    monkeypatch.setattr(find, "API_BUDGET", 0.5)
    monkeypatch.setattr(find, "SEARCH_BUDGET", 1.5)
    monkeypatch.setitem(find.SOURCES, "nasa", lambda t, d: time.sleep(4))
    t = time.monotonic()
    find.search("moon dragon", n=2)
    assert time.monotonic() - t < 3.5
    assert any("nasa" in n and "time" in n for n in find.notes())


def test_nasa_is_asked_only_about_space(monkeypatch):
    asked = fake_net(monkeypatch)
    find.search("dragon")
    assert not any("nasa.gov" in u for u in asked)
    find.search("a nebula")
    assert any("nasa.gov" in u for u in asked)


def test_search_input():
    assert find.search("") == [] and find.search("dragon", n=0) == []
    with pytest.raises(ValueError):
        find.search("dragon", sources=["flickr"])


def test_requests_carry_nothing_about_the_user(monkeypatch):
    import getpass
    asked = fake_net(monkeypatch)
    find.search("dragon")
    assert find.USER_AGENT == "glyphflight/0.1"
    who = getpass.getuser().lower()
    assert not any(who in u.lower() or socket.gethostname().lower() in u.lower() for u in asked)


# ---- downloads

@pytest.mark.parametrize("url", [
    "http://example.org/a.jpg", "file:///etc/passwd", "ftp://example.org/a", "https://u:p@example.org/a",
    "https://example.org:8443/a", "https:///a", "data:image/png;base64,AA", "https://example.org/a\r\nX: y", ""])
def test_bad_addresses_are_refused(url):
    with pytest.raises((find.Blocked, ValueError)):
        find._get(url, find.IMAGE_TYPES, 1000, time.monotonic() + 1)


@pytest.mark.parametrize("ip,ok", [
    ("93.184.216.34", True), ("127.0.0.1", False), ("10.0.0.5", False), ("192.168.1.1", False),
    ("169.254.169.254", False), ("100.64.0.1", False), ("::1", False), ("fe80::1%eth0", False),
    ("::ffff:127.0.0.1", False), ("0.0.0.0", False), ("224.0.0.1", False), ("2606:4700::1111", True)])
def test_only_public_addresses(ip, ok):
    assert find._public(ip) is ok


def test_a_name_that_points_inside_is_not_connected_to(monkeypatch):
    monkeypatch.undo()
    find._names.clear()
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(find.Blocked):
        find._connect(("innocent.example", 443), 1)
    find._names.clear()


class Reply:
    """Stands in for http.client's response."""

    def __init__(self, status=200, body=b"", **headers):
        self.status, self.reason, self.will_close = status, "x", True
        self.headers, self._b = {k.replace("_", "-"): v for k, v in headers.items()}, io.BytesIO(body)

    def read1(self, n):
        return self._b.read(n)

    def isclosed(self):
        return True


class Conn:
    def close(self):
        pass


def reply(monkeypatch, *replies):
    left = list(replies)
    monkeypatch.setattr(find, "_ask", lambda *a: (Conn(), left.pop(0)))


@pytest.mark.parametrize("r", [
    Reply(302, Location="http://example.org/x"), Reply(302, Location="file:///etc/passwd"),
    Reply(200, b"<html>", Content_Type="text/html"), Reply(200, b"x"),
    Reply(200, b"x" * 2000, Content_Type="image/jpeg"),
    Reply(200, b"x", Content_Type="image/jpeg", Content_Length="999999"),
    Reply(200, b"xx", Content_Type="image/jpeg", Content_Length="10"), Reply(500)])
def test_bad_replies_are_refused(monkeypatch, r):
    reply(monkeypatch, r)
    with pytest.raises(OSError):
        find._get("https://example.org/a", find.IMAGE_TYPES, 1000, time.monotonic() + 5)


def test_redirects_are_followed_but_not_forever(monkeypatch):
    reply(monkeypatch, Reply(302, Location="/b"), Reply(200, b"ok", Content_Type="image/jpeg"))
    assert find._get("https://example.org/a", find.IMAGE_TYPES, 1000, time.monotonic() + 5) == b"ok"
    reply(monkeypatch, *[Reply(302, Location="/b") for _ in range(9)])
    with pytest.raises(find.Blocked):
        find._get("https://example.org/a", find.IMAGE_TYPES, 1000, time.monotonic() + 5)


def test_a_host_that_says_slow_down_is_left_alone(monkeypatch):
    reply(monkeypatch, Reply(429, Retry_After="40"))
    for _ in range(2):                  # the second call must not reach the (now empty) reply list
        with pytest.raises(OSError):
            find._get("https://slow.example/a", find.IMAGE_TYPES, 1000, time.monotonic() + 5)
    assert find._closed["slow.example"] > time.monotonic() + 30


def test_fetch(monkeypatch):
    calls = []
    monkeypatch.setattr(find, "_get", lambda *a, **k: calls.append(1) or jpeg(1600, 1000))
    a = art(title="../../Évil/ name\x00: <b>Dragon</b>", credit="Dragon. The Met (CC0 1.0)")
    p = find.fetch(a, max_side=800)
    assert p.parent.name == "art" and p.name.startswith("evil-name")
    assert Image.open(p).size == (800, 500)
    info = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    assert info["license"] == "CC0 1.0" and info["credit"] and info["page"] and info["saved_width"] == 800
    assert find.fetch(a, max_side=800) == p and len(calls) == 1
    assert find.fetch(a, max_side=400) != p
    assert not list(p.parent.glob(".part-*"))


def test_fetch_leaves_nothing_behind_when_it_fails(monkeypatch):
    monkeypatch.setattr(find, "_get", lambda *a, **k: b"not a picture")
    with pytest.raises(OSError):
        find.fetch(art())
    assert not list(find._cache("art").iterdir())


def test_oversized_pictures_are_refused_before_decoding(monkeypatch):
    b = io.BytesIO()
    Image.new("1", (3000, 3000)).save(b, "PNG")
    monkeypatch.setattr(find, "MAX_PIXELS_NOT_JPEG", 8_000_000)
    with pytest.raises(find.Blocked):
        find._open(b.getvalue(), 500)


def test_only_known_formats_are_decoded():
    b = io.BytesIO()
    Image.new("RGB", (50, 50)).save(b, "GIF")
    with pytest.raises(OSError):
        find._open(b.getvalue(), 500)


def test_api_errors_are_not_saved(monkeypatch):
    monkeypatch.setattr(find, "_get", lambda *a, **k: b'{"error": {"code": "busy"}}')
    assert "error" in find._json("https://example.org/api", {}, LATER)
    assert not list(find._cache("replies").iterdir())


# ---- contact sheet

def test_contact_sheet(monkeypatch, tmp_path):
    def get(url, *a, **k):
        if "gone" in url:
            raise OSError("404")
        return jpeg()
    monkeypatch.setattr(find, "_get", get)
    arts = [art(title="龍 Dragon " * 20)] + [art(thumb_url=f"https://example.org/{i}.jpg") for i in range(4)]
    arts.append(replace(arts[0], thumb_url="https://example.org/gone.jpg"))
    for name in ("s.jpg", "deep/s.png"):
        out = find.contact_sheet(arts, tmp_path / name)
        assert Image.open(out).size == (1600, 724)
    with pytest.raises(ValueError):
        find.contact_sheet([], tmp_path / "x.jpg")


# ---- the real thing

@pytest.mark.net
@pytest.mark.parametrize("name", list(find.SOURCES))
def test_live_source(name):
    word = "nebula" if name == "nasa" else "dragon"
    arts = find.SOURCES[name]([word], time.monotonic() + 20)
    assert arts and all(find._allowed(a) for a in arts)


@pytest.mark.net
def test_live_search_and_fetch(tmp_path):
    arts = find.search("a dragon in a storm at night")
    assert len(arts) >= 6
    assert Image.open(find.fetch(arts[0], 1500)).width > 700
    assert find.contact_sheet(arts, tmp_path / "s.jpg").stat().st_size > 50_000


# ---------------------------------------------------------------- the shelf


@pytest.fixture
def shelf(monkeypatch):
    def row(name, *keys, artist=""):
        return tuple(frozenset(find._gist(k)) for k in keys), art(id=name, title=name, artist=artist)
    rows = (row("wolf", "wolf"), row("wave", "great wave", artist="Katsushika Hokusai"), row("starry", "starry night"),
            row("shipwreck", "ship storm"), row("ship", "ship"), row("stgeorge", "knight dragon"), row("babel", "tower of babel"),
            row("dragon", "dragon"), row("shark", "shark"), row("moon", "moon"))
    monkeypatch.setattr(find, "_shelf", lambda: rows)


@pytest.mark.parametrize("words, first", [
    ("a wolf howling at the moon", "wolf"), ("wolves in the snow", "wolf"), ("the great wave", "wave"),
    ("starry night", "starry"), ("a ship in a storm", "shipwreck"), ("a pirate ship", "ship"), ("tower of babel", "babel"),
    ("a knight fighting a dragon", "stgeorge"), ("great white shark", "shark"), ("a dragon in a storm at night", "dragon"),
    ("show me a cool picture of the moon", "moon"), ("the great wave by hokusai", "wave"),
])
def test_shelf_answers_common_wishes(shelf, words, first):
    assert find.from_shelf(find.parse_prompt(words))[0][0].id == first


@pytest.mark.parametrize("words", ["dragon fruit", "a tower", "a teapot", "a wave by monet", "ship of theseus", ""])
def test_shelf_stays_out_of_the_way(shelf, words):
    assert find.from_shelf(find.parse_prompt(words))[0] == []


def test_shelf_goes_first_but_a_fuller_match_beats_a_partial_one(shelf):
    live = [art(id="a", title="A pirate ship at anchor", score=0.6), art(id="b", title="A ship", score=0.7)]
    assert [a.id for a in find._with_shelf(live, find.parse_prompt("pirate ship"))] == ["a", "ship", "b"]
    assert [a.id for a in find._with_shelf(live, find.parse_prompt("ship"))][0] == "ship"


def test_a_slow_line_gets_a_second_more_patient_try(monkeypatch):
    tries = []

    def once(query, n, sources, patience):
        tries.append(patience)
        find._notes[:] = ["met: skipped, no reply in time"] if patience == 1 else []
        return [] if patience == 1 else [art()]
    monkeypatch.setattr(find, "_search", once)
    assert find.search("angel") and tries == [1, 2.5]


def test_a_refused_original_is_fetched_as_a_scaled_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("GLYPHFLIGHT_CACHE", str(tmp_path))
    art = next(a for _k, a in find._shelf() if "//upload.wikimedia.org" in a.image_url and a.width > 1000)
    asked, data = [], io.BytesIO()
    Image.new("RGB", (960, 1200), (200, 90, 20)).save(data, "JPEG")

    def get(url, *a, **k):
        asked.append(url)
        if "//upload." in url:
            raise OSError("429")
        return data.getvalue()

    monkeypatch.setattr(find, "_get", get)
    assert find.fetch(art).is_file()
    assert "/thumb/" in asked[1] and "px-" in asked[1]


def test_words_on_the_shelf_are_never_respelt():
    for phrase in ("the scream", "plane", "starry night", "yin"):
        find.parse_prompt(phrase)
    assert find.from_shelf(find.parse_prompt("the scream"))[0][0].title == "The Scream"


def test_shelf_is_complete():
    import json
    from pathlib import Path

    rows = json.loads(Path(find.__file__).with_name("shelf.json").read_text(encoding="utf-8"))
    for row in rows:
        assert row["for"] and row["title"] and row["page"].startswith("https://") and find._allowed(find.Art(**{k: v for k, v in row.items() if k not in ("for", "aim", "ground")}))
        assert row.get("ground", "dark") in ("dark", "paper", "line")
        assert "aim" not in row or all(0 < v < 1 for v in row["aim"])
        for name in row["for"]:
            assert find.from_shelf(find.parse_prompt(name))[0], name


@pytest.mark.parametrize("word", "flamingo money glass sail surprise cannon godzilla poker heat chill beatles grape bone tokyo".split())
def test_ordinary_words_are_left_alone(word):
    p = find.parse_prompt(word)
    assert p.subject == word and not p.artist


@pytest.mark.parametrize("typed, title", [("samuri", "Musashi"), ("octapus", "Octopus"), ("ligthouse", "Lighthouse"), ("jelly fish", "Discomedusae"), ("monet water lillies", "Water Lilies")])
def test_a_slip_still_reaches_the_shelf(typed, title):
    assert title in find.from_shelf(find.parse_prompt(typed))[0][0].title


@pytest.mark.parametrize("name", ["monet", "van gogh", "hokusai", "hieronymus bosch"])
def test_a_painters_name_alone_gives_their_pictures(name):
    p = find.parse_prompt(name)
    works = find.from_shelf(p)[0]
    assert works and all(find._by(a, p) for a in works)
    assert name != "van gogh" or works[0].title == "Starry Night"


@pytest.mark.parametrize(("words", "title", "good"), [
    ("pinball machine", "A tyre-expanding machine", False),
    ("pinball machine", "Pinball machine in a cafe", True),
    ("racing car", "The funeral car of Napoleon", False),
    ("sailing ship", "A ship at sea", True),
])
def test_a_vague_word_alone_is_not_enough(words, title, good):
    a = find.Art(id="x", source="museum", title=title, artist="", year="", license="CC0", license_url="", page="", image_url="", width=9, height=9, thumb_url="", credit="")
    assert find.shows(a, find.parse_prompt(words)) is good


@pytest.mark.parametrize(("words", "title"), [("raven", "crow"), ("steam train at night", "locomotive"), ("motorcycle", "motorcycle"), ("sailboat at sunset", "Ships")])
def test_the_first_choice_shows_the_thing_itself(words, title):
    assert title in find.from_shelf(find.parse_prompt(words))[0][0].title
