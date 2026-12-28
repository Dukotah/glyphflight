# Glyphflight

**Type what you want to see. Get a living wallpaper made of letters.**

```
glyphflight "a ship in a storm"
```

[![A samurai mask, a kraken, Medusa and a volcano, all moving, all drawn in coloured letters](docs/media/banner.webp)](https://dukotah.github.io/glyphflight/)

**[See 22 of them moving](https://dukotah.github.io/glyphflight/)**. Those were directed by hand with this engine. The six below came straight from one command each, using artworks from its hand-picked shelf:

![Automatic results: a lion, a stag, Medusa, a ship in a storm, a frog and a steam train](docs/media/automatic.jpg)

- **Real art, not generated.** Every picture started as a painting, print, photo or scan that is free to use, and the credit is saved next to your video.
- **It moves.** Rain, mist, embers, water, a breathing subject and a slow camera, in a loop without a visible join.
- **Your own pictures work too.** `glyphflight my-dog.jpg --mood storm`
- **It is only a video once made.** Nothing is computed while your wallpaper plays.
- **No account, no key, no AI service.** It runs on your computer and only goes online to look for art.

About 190 common wishes, from "the great wave" to "black hole", are answered from a hand-picked shelf of famous works. For anything else Glyphflight searches open museum and space collections, and says so when nothing really fits. On Windows it can hand the result to [Lively Wallpaper](https://github.com/rocksdanister/lively).

## Install

You need Python 3.10 or newer and a graphics chip with OpenGL 3.3 (almost any from the last ten years).

```
pip install https://github.com/Dukotah/glyphflight/releases/download/v0.1.0/glyphflight-0.1.0-py3-none-any.whl
glyphflight doctor
```

`doctor` tells you whether your graphics, video encoder and wallpaper program are ready. If you have no ffmpeg, a bundled one is used.

## Use

| You type | You get |
|---|---|
| `glyphflight` | It asks what you want to see |
| `glyphflight "tiger in the snow"` | Finds art, animates it, renders the loop |
| `glyphflight make photo.jpg --mood storm` | The same from your own picture |
| `glyphflight make clip.mp4` | A video turned into letters |
| `glyphflight search octopus` | The candidates, with licences |
| `glyphflight make octopus --pick 3` | Your choice from that search |
| `glyphflight make "dragon" --preview` | Four still moments, six seconds of movement and the recipe. About a minute |
| `glyphflight make "dragon" --quick` | A 15-second loop, for a fast look |
| `glyphflight make "dragon" --size 4k` | Another size; without it, the size of your screen |
| `glyphflight make "dragon" --install` | Sets it as your wallpaper when done |

Moods, for pictures: storm, fire, mist, sea, night, gold, snow. Leave `--mood` out and it goes by your words and the picture.

Results go to a `Glyphflight` folder in your home folder, or where `--out` says. Type the same words again to use the same picture; add `--fresh` to start over. Pictures can be JPEG, PNG, WebP, TIFF or BMP. If the `glyphflight` command is not found, `python -m glyphflight` does the same.

Rendering uses your processor and graphics chip hard for several minutes. You can stop it with Ctrl+C and run the same command later; it continues where it was. After that you are only playing a video.

## When the automatic result is not quite right

When you start from words or your own picture, a `recipe.toml` is saved beside the video. It holds the colours, where the subject is (found automatically, or an outline you draw), the layers of movement and the camera path, with comments. Change a line and render again:

```
glyphflight make recipe.toml
```

Finished examples are in [`glyphflight/recipes`](glyphflight/recipes). A good recipe makes a good pull request.

For full control, write a Python scene: `frame(n)` returns a picture and Glyphflight does the rest. Scenes are programs, so only run ones you trust.

## What to expect

- One clear subject works best. "Octopus" and "ship in a storm" do well; scenes with two subjects ("a knight fighting a dragon") often show only one.
- Search in English, and expect old things: museums have dragons, storms and saints, but few racing cars. If nothing fits, use your own picture.
- The gallery pieces were directed by hand. Automatic ones are simpler.
- Tested on Windows 11 and on Linux (under WSL). macOS is untested. Setting the wallpaper is automatic only through Lively on Windows; mpvpaper and xwinwrap support on Linux is untested.

## Join in

- Made something good? Post it, with its recipe, in the [show and tell thread](https://github.com/Dukotah/glyphflight/discussions).
- Know a free picture that beats the one you got? [Suggest it](https://github.com/Dukotah/glyphflight/issues/new/choose). Better art for robot, tornado, wizard, lobster and Mars is wanted most.
- To work on the code: clone the repository, `pip install -e ".[dev]"`, then `pytest`.

Want still art, a README banner or a text diagram instead? See [ASCII Art Toolbox](https://github.com/Dukotah/ascii-art-toolbox), which AI agents can use too.

## Licences

The code is MIT. The bundled font is DejaVu Sans Mono Bold ([licence](glyphflight/fonts/LICENSE-DejaVu.txt)). Search only returns works marked public domain, CC0 or CC BY by their source. If you share a CC BY piece, keep the credit file with it. Sources for every gallery piece are in [`docs/gallery.json`](docs/gallery.json).
