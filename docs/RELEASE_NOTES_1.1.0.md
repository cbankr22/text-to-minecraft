# TTMC 1.1.0

Two new models, next to the original one, now called Cobble.

- **Quartz 2.0** (`/ttmc quartz <prompt>`): builds at 64×64×64, twice Cobble's resolution, inside the mod.
- **Obsidian 1.0** (`/ttmc obsidian <prompt>`): the most detailed builds, shaped with stairs, slabs and corner pieces, plus lights. Needs an NVIDIA
  GPU and a one-time setup, described in the README.
- Builds can now be up to 256 blocks. Before, the limit was 64.
- `/ttmc load <name>` places a saved build.

Pictures of all three: [model comparison](https://github.com/cbankr22/text-to-minecraft/blob/main/docs/COMPARISON.md).

## Files

| File | Needed for |
|---|---|
| `ttmc-1.1.0.jar` | everything (Minecraft 26.2, Fabric) |
| `ttmc-model-1.0.zip` | Cobble and Quartz |
| `ttmc-quartz-2.0.zip` | Quartz |
| `ttmc-attribution-1.1.zip` | credits for the training data |
| `SHA256SUMS.txt` | checking your downloads |

## Good to know

- Quartz is much slower on a CPU than on a GPU, and the released jar uses the CPU.
- The Quartz weights carry the use restrictions of the SDXL license. See the
  [Quartz card](https://github.com/cbankr22/text-to-minecraft/blob/main/docs/QUARTZ_CARD.md#license).
