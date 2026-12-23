# Model comparison

All 24 test prompts, each built once by every model with the same seed. Nothing was picked or retried.
Blocks are drawn in their average color, without textures. In the game, Obsidian also places stairs, slabs
and lights, which these pictures leave out.

Obsidian's pictures use the current block converter.

![Prompts 1 to 8](images/models_1.png)
![Prompts 9 to 16](images/models_2.png)
![Prompts 17 to 24](images/models_3.png)

## Scores

A vision model (SigLIP) looked at pictures of each build and scored how well they match the prompt. "Right
prompt first" is how often it picked the correct prompt out of all 24.

| | Cobble 1.0 | Quartz 2.0 | Obsidian 1.0 |
|---|---|---|---|
| Prompt match (higher is better) | 0.065 | 0.084 | 0.097 |
| Right prompt first | 71% | 75% | 96% |

This is a small test: 24 prompts, one try each, so small gaps mean little. For example, 71% and 75% differ by a
single prompt. Obsidian was scored with an earlier version of its block converter. The exact test prompts were left
out of Quartz's training, but similar subjects were not.

To redraw the pictures: `python scripts/make_comparison_images.py` (needs the saved test builds).
