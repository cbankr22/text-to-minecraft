# CraftGVT 1.1.0

CraftGVT turns text into Minecraft builds. It used to be called TTMC, and the command is still `/ttmc`.

This version adds two models next to the original one, now called Cobble.

- **Quartz 1.0** (`/ttmc quartz <prompt>`): builds at 64×64×64, twice Cobble's resolution, inside the mod.
- **Obsidian 1.0** (`/ttmc obsidian <prompt>`): the most detailed builds, shaped with stairs, slabs and corner pieces, plus lights. Run
  `/ttmc setup obsidian` once to download it (about 14 GB). Needs 64-bit Windows, an NVIDIA card with 8 GB, 16 GB of
  RAM and 25 GB of free disk space.
- Builds can now be up to 256 blocks. Before, the limit was 64.
- `/ttmc load <name>` places a saved build.

Pictures of all three: [model comparison](https://github.com/cbankr22/CraftGVT/blob/main/docs/COMPARISON.md).

## Files

| File | Needed for |
|---|---|
| `craftgvt-1.1.0.jar` | everything (Minecraft 26.2, Fabric) |
| `craftgvt-cobble-1.0.zip` | Cobble and Quartz |
| `craftgvt-quartz-1.0.zip` | Quartz |
| `craftgvt-attribution-1.1.zip` | credits for the training data |
| `SHA256SUMS.txt` | checking your downloads |

## Good to know

- Obsidian takes about 2 minutes per build on an RTX 3070 and can use nearly all of 16 GB of RAM.
- Obsidian is new. It has only been run on one PC, and not on a dedicated server.
- Quartz takes about 35 seconds per build on a 6-core CPU. The released jar uses the CPU.
- The Quartz weights carry the use restrictions of the SDXL license. See the
  [Quartz card](https://github.com/cbankr22/CraftGVT/blob/main/docs/QUARTZ_CARD.md#license).
