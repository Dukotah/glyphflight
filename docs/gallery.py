"""Builds docs/index.html from docs/gallery.json. Run: python docs/gallery.py"""
import html
import json
from pathlib import Path

here = Path(__file__).parent
items = [i for i in json.loads((here / "gallery.json").read_text("utf-8")) if (here / "media" / f"{i['name']}.jpg").exists()]
e = lambda s: html.escape(str(s), quote=True)


def piece(i, n):
    links = ", ".join(f'<a href="{e(s["page"])}">{e(s["license"])}</a>' for s in i["sources"])
    return f"""<article id="{e(i['name'])}">
<video muted loop playsinline preload="none" poster="media/{e(i['name'])}.jpg" data-src="media/{e(i['name'])}.mp4" width="960" height="600" aria-label="{e(i['title'])}"></video>
<div class="cap"><h2>{e(i['title'])}</h2><p>{e(i['desc'])}</p><p class="credit">{e(i['credit'])} ({links})</p></div>
</article>"""


page = (here / "template.html").read_text("utf-8")
page = page.replace("{{pieces}}", "\n".join(piece(i, n) for n, i in enumerate(items))).replace("{{count}}", str(len(items)))
(here / "index.html").write_text(page, "utf-8")
print(len(items), "pieces")
