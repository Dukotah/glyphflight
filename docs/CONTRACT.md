# Internal contract (build night)
Python >= 3.10. Deps: numpy, opencv-python-headless, pillow, moderngl, platformdirs, tomli (py<3.11), imageio-ffmpeg (fallback when ffmpeg is not on PATH). No other deps. No torch.
MIT licence for code. Package `glyphflight/`. No personal paths, names or emails anywhere. Tests in tests/, fast, no network (network ones marked `net`).

| Module | Owner | Public API |
|---|---|---|
| engine.py | CORE | `Look(...)` (all S_ knobs), `Texture`, `Shader`, `COMMON`, `Lettering(size=(1920,1200), cell=(6,12), font=None)` with `.draw(rgb, n, look, over=None) -> uint8 HxWx3` and `.reset()`. Any screen size; scene is rendered at output size |
| flow.py, mesh.py, video.py | CORE | same as ~/fineascii |
| scene.py | CORE | `Scene` protocol: attributes `name, loop (s), fps, look, credit`; method `frame(n) -> HxWx3`. `load(path_or_name)` loads recipe.toml or a scene.py |
| render.py | CORE | `still(scene, sec, out)`, `render(scene, out, parts, jobs, progress)` resumable, `check(video_or_scene)` |
| install.py | CORE | `install(mp4, title, credit)`, `uninstall()`: Windows Lively Wallpaper if present (command line utility or library folder), else print clear steps; Linux mpvpaper/xwinwrap if present; macOS prints steps (untested) |
| find.py | FIND | `search(query, n=12, sources=None) -> list[Art]`; `Art(id, source, title, artist, year, license, license_url, page, image_url, width, height, thumb_url, score)`; `fetch(art, max_side=6000) -> Path` (cached, writes sidecar credit json); `contact_sheet(arts, out)`; only PD/CC0/CC BY ever returned |
| animate.py | ANIMATE | `analyse(img) -> Analysis` (ground colour, masks, focus, horizon, mood); `ArtScene(recipe, size)` implements Scene; `suggest(img, art, mood=None) -> recipe dict` |
| cli.py | CORE | `glyphflight make "dragon"|picture.jpg|recipe.toml|video.mp4 [--pick N] [--mood storm|fire|mist|sea|night|gold|auto] [--size] [--seconds] [--install] [--preview]`, `search`, `still`, `render`, `install`, `list`, `check`, `doctor` |

Recipe (recipe.toml): `[art] url/file/title/artist/year/license/credit`, `[look]` Look knobs + `palette`, `[motion] seconds fps mood`, `[[layer]] type="flow|mist|rain|snow|embers|lightning|glow|water|pulse|breathe" strength area (mask name or polygon in 0..1) ...`, `[[camera]] at (0..1 of loop) x y zoom` closed path.
Rule for all motion: whole cycles per loop, frame(n) depends on n only.
