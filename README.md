<div align="center">

# TTMC: Text To Minecraft

**Type a sentence. Get a build. It runs on your own PC, for free.**

<img src="docs/images/village.jpg" width="100%" alt="A snowy village of cabins, trees, an ice palace and a carousel around a large Christmas tree, all made of Minecraft blocks">

*Every building here started as one line of text. Made with Obsidian, laid out by a script.*

</div>

```
/ttmc obsidian a medieval stone castle with towers
```

TTMC is a Fabric mod for Minecraft Java 26.2. Type a prompt in chat and the build appears in front of you. There's no
account, no API key and no cost per build, and after the download it works offline.

## Made with Obsidian

<img src="docs/images/showcase.jpg" width="100%" alt="A stone castle, a purple dragon, a floating island, a pirate ship, a pagoda, a steam locomotive, a mushroom house, a wizard tower and a knight on a horse, all made of blocks">

*Hand-picked: the better of two tries per prompt, 96 blocks on the longest side. These are renders of the blocks, not game screenshots.
[See all 24 test prompts](docs/COMPARISON.md), including the misses.*

## Pick a model

| | Cobble | Quartz | Obsidian |
|---|---|---|---|
| **Best for** | any PC | bigger, smoother shapes | the most detail |
| **You need** | a CPU | a CPU | Windows, an NVIDIA card with 8 GB, 16 GB of RAM |
| **Time per build** | about 20 seconds | about 35 seconds | about 2 minutes |
| **Download** | 1 GB | 1 GB, plus Cobble | about 14 GB |
| **Builds with** | full blocks | full blocks | blocks, stairs, slabs and lights |

<img src="docs/images/models.jpg" width="100%" alt="The same castle prompt built by Cobble, Quartz and Obsidian">

*The same prompt in all three: "a medieval stone castle with towers". Times are from a Ryzen 5 5600X and an RTX 3070.*

Cobble is my own model, trained from scratch on 527,000 3D objects for about $36. Quartz is a fine-tuned Cobble plus an
upscaler I trained. Obsidian uses two models by other people, SDXL-Lightning and TRELLIS, to turn your prompt into a 3D
object. My converter then rebuilds that object out of blocks.
[More on how they work](docs/TRAINING.md).

## Install

1. Install [Fabric Loader](https://fabricmc.net/use/) for Minecraft 26.2 and put
   [Fabric API](https://modrinth.com/mod/fabric-api) in your `mods` folder.
2. From the [latest release](../../releases/latest), download `ttmc-1.1.0.jar` and put it in `mods` too.
3. Start a world with commands turned on.

Then add the models you want:

- **Cobble:** download `ttmc-model-1.0.zip` and unzip it into `.minecraft/config/ttmc/`.
- **Quartz:** do the Cobble step, then unzip `ttmc-quartz-1.0.zip` into the same folder.
- **Obsidian:** type `/ttmc setup obsidian` in the game. It needs 25 GB of free disk space. You can keep playing while
  it downloads.

## Commands

| Type this | To do this |
|---|---|
| `/ttmc a red barn` | build with Cobble |
| `/ttmc quartz a red barn` | build with Quartz |
| `/ttmc obsidian a red barn` | build with Obsidian |
| `/ttmc obsidian a red barn, 96 blocks` | choose the size: up to 128 with Obsidian, 256 with the others |
| `/ttmc undo` | remove your last build and put back what was there |

Short prompts work best: a thing, plus a color or a material. Each try comes out different, so if you don't like one, run
it again.

## What it gets wrong

- Faces, text and thin parts come out rough.
- Colors drift. Quartz can look dull or patchy.
- Obsidian sometimes builds two of what you asked for, and can use nearly all of 16 GB of RAM while it works.
- Rooms aren't designed. Most builds are for looking at, not living in.
- Obsidian is new and has only been run on one PC so far. If it breaks on yours, please
  [open an issue](../../issues).

## License and credits

The code and the Cobble weights are [MIT](LICENSE). The Quartz weights are free to use, with the use restrictions of the
[SDXL license](docs/licenses/SDXL_OPENRAIL.md). Obsidian downloads its models from their authors, under
[their own licenses](ATTRIBUTION.md).

Thanks to the authors behind [Objaverse](https://objaverse.allenai.org/),
[Cap3D](https://huggingface.co/datasets/tiange/Cap3D), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32),
[TRELLIS](https://github.com/microsoft/TRELLIS) and
[SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning). [Full credits](ATTRIBUTION.md).

TTMC is not affiliated with Mojang or Microsoft, and includes no Minecraft assets.
