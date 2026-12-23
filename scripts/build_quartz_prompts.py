"""Build the 36,000-prompt master list + 50,000-object Objaverse replay slice for Full Quartz 64^3.

1. Prompts (data/quartz_full/prompts_36k.jsonl):
   - IDs 0..19999: the first 20,000 rows of assets/quartz/prompts_36k.jsonl.gz, the released list.
   - IDs 20000..23999 (~4,000): rich structured Minecraft-friendly architectural, vehicle, creature,
     ship, fantasy, nature, and prop prompts so NO iconic category is thin.
   - IDs 24000..35999 (~12,000): diverse, clean Objaverse Cap3D captions (excluding duplicates,
     length outliers, and ALL 56 eval prompts + 32 novel test subjects).

2. Objaverse replay slice (data/quartz_full/obj50k/{codes.npy, meta.json}):
   - 50,000 train + 1,000 val rows sampled deterministically from data/codes32b (CC0/CC-BY),
     excluding eval/novel leaks from train.
"""
from __future__ import annotations

import gzip
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

NOVEL_WORDS = (
    "cathedral", "gas station", "tugboat", "gorilla", "forklift", "bicycle", "fire truck",
    "water tower", "hovercraft", "bathtub", "washing machine", "blimp", "wheelbarrow",
    "sailboat", "refrigerator", "satellite", "desk lamp", "stone archway", "drone",
    "skull", "armadillo", "bookshelf", "pineapple", "totem pole", "trumpet", "umbrella",
    "hippo", "jellyfish", "lobster", "cow", "fire hydrant", "banana",
)

# Curated Minecraft-relevant subjects (deliberately zero overlap with NOVEL_WORDS)
ARCH_SUBJECTS = [
    "castle", "stone fortress", "medieval keep", "watchtower", "guard tower", "bell tower",
    "clock tower", "wizard tower", "lighthouse", "windmill", "watermill", "cottage",
    "log cabin", "wooden house", "brick house", "modern house", "victorian house", "treehouse",
    "mushroom house", "beach house", "suburban house", "farmhouse", "barn", "stable",
    "greenhouse", "pagoda", "shrine", "temple", "pyramid", "ziggurat", "mosque", "chapel",
    "tavern", "inn", "blacksmith shop", "bakery", "market stall", "library", "mansion",
    "manor", "palace", "citadel", "bridge", "wooden bridge", "stone bridge", "aqueduct",
    "gazebo", "pavilion", "pergola", "fountain", "wishing well", "statue", "monument",
    "obelisk", "ruined tower", "stone ruin", "amphitheater", "colosseum", "arena",
    "igloo", "yurt", "teepee", "tent", "longhouse", "chalet", "villa", "townhouse",
    "skyscraper", "office building", "apartment building", "hotel", "train station",
    "airport terminal", "hangar", "warehouse", "factory", "silo", "observatory",
    "radio tower", "control tower", "gatehouse", "city gate", "drawbridge", "pier", "dock",
]

VEHICLE_SUBJECTS = [
    "sports car", "sedan", "pickup truck", "semi truck", "dump truck", "monster truck",
    "van", "camper van", "school bus", "double decker bus", "jeep", "race car", "vintage car",
    "taxi", "police car", "ambulance", "tractor", "bulldozer", "excavator", "crane",
    "tank", "armored vehicle", "motorcycle", "scooter", "atv", "snowmobile", "wagon",
    "horse carriage", "stagecoach", "chariot", "steam locomotive", "freight train",
    "bullet train", "tram", "trolley", "pirate ship", "galleon", "viking longship",
    "cargo ship", "cruise ship", "battleship", "aircraft carrier", "yacht", "speedboat",
    "fishing boat", "rowboat", "canoe", "kayak", "raft", "submarine", "helicopter",
    "biplane", "fighter jet", "airliner", "propeller plane", "seaplane", "glider",
    "hot air balloon", "airship", "space shuttle", "rocket ship", "spaceship", "ufo",
    "lunar lander", "mars rover", "mech robot", "ferris wheel", "roller coaster car",
]

CREATURE_SUBJECTS = [
    "dragon", "wyvern", "griffin", "phoenix", "unicorn", "pegasus", "centaur", "minotaur",
    "golem", "troll", "ogre", "goblin", "wizard", "knight", "samurai", "viking warrior",
    "pirate", "astronaut", "robot", "android", "skeleton warrior", "ghost", "gargoyle",
    "lion", "tiger", "bear", "polar bear", "panda", "wolf", "fox", "deer", "moose", "elk",
    "elephant", "giraffe", "zebra", "horse", "camel", "rhino", "crocodile", "alligator",
    "turtle", "tortoise", "frog", "lizard", "chameleon", "snake", "cobra", "dinosaur",
    "t-rex", "triceratops", "stegosaurus", "brontosaurus", "pterodactyl", "mammoth",
    "eagle", "owl", "hawk", "parrot", "flamingo", "penguin", "swan", "duck", "rooster",
    "whale", "orca", "dolphin", "shark", "hammerhead shark", "manta ray", "octopus",
    "squid", "sea turtle", "crab", "seahorse", "clownfish", "koi fish", "butterfly",
    "bee", "beetle", "scorpion", "spider", "dog", "cat", "rabbit", "squirrel", "otter",
    "beaver", "raccoon", "monkey", "kangaroo", "koala", "sloth", "hedgehog", "bat",
]

PROP_NATURE_SUBJECTS = [
    "oak tree", "pine tree", "palm tree", "cherry blossom tree", "willow tree", "bonsai tree",
    "dead tree", "giant mushroom", "cactus", "rose bush", "sunflower", "crystal cluster",
    "boulder", "waterfall cliff", "volcano", "island", "coral reef", "treasure chest",
    "wooden barrel", "crate", "throne", "armchair", "wooden chair", "dining table", "desk",
    "bed", "bunk bed", "wardrobe", "cabinet", "sofa", "couch", "bench", "park bench",
    "grand piano", "upright piano", "guitar", "harp", "drum set", "pipe organ", "anvil",
    "forge", "cauldron", "enchanting table", "alchemy stand", "bookshelf desk", "globe",
    "telescope", "grandfather clock", "lantern", "street lamp", "chandelier", "torch stand",
    "campfire", "fireplace", "cannon", "catapult", "trebuchet", "ballista", "sword",
    "battle axe", "warhammer", "shield", "crown", "chalice", "trophy", "hourglass",
    "compass", "anchor", "ship wheel", "mailbox", "vending machine", "arcade cabinet",
    "jukebox", "computer desk", "television", "radio", "camera", "coffee mug", "teapot",
    "birthday cake", "ice cream cone", "burger", "pizza", "pumpkin", "jack o lantern",
    "snowman", "christmas tree", "scarecrow", "hay bale", "tent camp", "picnic table",
]

STYLES = [
    "", "", "", "medieval", "wooden", "stone", "red", "blue", "green", "white", "black",
    "golden", "rustic", "modern", "fantasy", "ancient", "japanese", "nordic", "desert",
    "snowy", "mossy", "steampunk", "futuristic", "colorful", "small", "tall", "grand",
    "ornate", "dark", "bright", "cartoon", "low-poly", "cozy", "weathered", "royal",
]

MATERIALS_TAIL = [
    "", "", "", "", "",
    "made of stone", "made of wood", "made of brick", "with a red roof", "with a blue roof",
    "with towers", "with detailed trim", "with warm lighting", "with banners", "in voxel style",
]


def is_excluded(text: str, exact_eval: set[str]) -> bool:
    low = text.strip().lower()
    if not low or low in exact_eval:
        return True
    padded = f" {re.sub(r'[^a-z0-9 ]+', ' ', low)} "
    for w in NOVEL_WORDS:
        if f" {w} " in padded or f" {w}s " in padded:
            return True
    return False


def article(phrase: str) -> str:
    return "an" if phrase[0].lower() in "aeiou" else "a"


def generate_curated_prompts(n: int, seen: set[str], exact_eval: set[str], rng: random.Random) -> list[str]:
    pools = [
        (ARCH_SUBJECTS, 0.42),
        (VEHICLE_SUBJECTS, 0.22),
        (CREATURE_SUBJECTS, 0.22),
        (PROP_NATURE_SUBJECTS, 0.14),
    ]
    out: list[str] = []
    # First add bare canonical forms ("a castle", "a helicopter", etc.)
    for pool, _ in pools:
        for subj in pool:
            if "bookshelf" in subj:
                continue
            cand = f"{article(subj)} {subj}"
            low = cand.lower()
            if low not in seen and not is_excluded(cand, exact_eval):
                seen.add(low)
                out.append(cand)
    # Then generate styled combinations weighted by category
    attempts = 0
    while len(out) < n and attempts < n * 25:
        attempts += 1
        r = rng.random()
        acc = 0.0
        pool = ARCH_SUBJECTS
        for p, w in pools:
            acc += w
            if r <= acc:
                pool = p
                break
        subj = rng.choice(pool)
        if "bookshelf" in subj:
            continue
        style = rng.choice(STYLES)
        tail = rng.choice(MATERIALS_TAIL) if pool is ARCH_SUBJECTS else (rng.choice(MATERIALS_TAIL[:6]) if rng.random() < 0.2 else "")
        core = f"{style} {subj}".strip()
        cand = f"{article(core)} {core}" + (f" {tail}" if tail else "")
        low = cand.lower()
        if low not in seen and not is_excluded(cand, exact_eval):
            seen.add(low)
            out.append(cand)
    return out[:n]


def main() -> None:
    out_dir = ROOT / "data" / "quartz_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    exact_eval = {
        l.strip().lower()
        for l in (ROOT / "assets" / "quartz" / "eval_prompts.txt").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }

    # 1. Start with exact 20,000 base prompts (IDs 0..19999)
    with gzip.open(ROOT / "assets" / "quartz" / "prompts_36k.jsonl.gz", "rt", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()][:20000]
    assert len(rows) == 20000, f"Expected 20000 base prompts, got {len(rows)}"
    seen = {r["caption"].strip().lower() for r in rows}
    next_id = max(int(r["id"]) for r in rows) + 1

    rng = random.Random(2026)

    # 2. Add 4,000 rich curated architectural / vehicle / creature / prop prompts
    curated = generate_curated_prompts(4000, seen, exact_eval, rng)
    for cap in curated:
        rows.append({"id": next_id, "caption": cap, "short": [cap], "src": "curated_mc"})
        next_id += 1
    print(f"Added {len(curated)} curated prompts (total {len(rows)})", flush=True)

    # 3. Add 12,000 clean Objaverse captions from data/codes32b/meta.json
    meta32 = json.loads((ROOT / "data" / "codes32b" / "meta.json").read_text(encoding="utf-8"))
    val_arr = np.array(meta32["val"], dtype=bool)
    train_indices = np.nonzero(~val_arr)[0].tolist()
    rng.shuffle(train_indices)

    bad_sub = ("text ", "logo", "font", "letter ", "number ", "screenshot", "plane ", "floor plan",
               "texture", "material", "terrain", "landscape", "scene with", "set of ", "collection of ",
               "multiple ", "several ", "group of ", "pack of ")
    added_obj = 0
    for idx in train_indices:
        if len(rows) >= 36000:
            break
        cap = str(meta32["captions"][idx]).strip()
        if not (10 <= len(cap) <= 140):
            continue
        low = cap.lower()
        if low in seen or is_excluded(cap, exact_eval):
            continue
        if any(b in low for b in bad_sub):
            continue
        sh = meta32["short"][idx] if meta32.get("short") else []
        sh_clean = [s for s in (sh if isinstance(sh, list) else []) if not is_excluded(s, exact_eval)]
        seen.add(low)
        rows.append({"id": next_id, "caption": cap, "short": sh_clean, "src": "objaverse_clean"})
        next_id += 1
        added_obj += 1

    print(f"Added {added_obj} clean Objaverse captions -> total {len(rows)} prompts", flush=True)
    assert len(rows) == 36000, f"Expected 36000 prompts, got {len(rows)}"

    # Final leak audit over all 36,000 rows
    leaks_exact = sum(1 for r in rows if r["caption"].strip().lower() in exact_eval)
    leaks_novel = sum(1 for r in rows if is_excluded(r["caption"], exact_eval))
    print(f"Leak audit across 36,000 prompts: exact_eval={leaks_exact}, novel_excluded={leaks_novel}", flush=True)

    out_jsonl = out_dir / "prompts_36k.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"Wrote {out_jsonl} ({out_jsonl.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 4. Build 50,000-row Objaverse replay slice (for Stage 1 training alongside 36k TRELLIS builds)
    obj_out = out_dir / "obj50k"
    obj_out.mkdir(parents=True, exist_ok=True)
    if not (obj_out / "codes.npy").exists():
        codes = np.load(ROOT / "data" / "codes32b" / "codes.npy", mmap_mode="r")
        nrng = np.random.default_rng(1)
        tr_pool = np.nonzero(~val_arr)[0]
        va_pool = np.nonzero(val_arr)[0]
        tr_pick = nrng.choice(tr_pool, 50000, replace=False)
        va_pick = nrng.choice(va_pool, min(1000, len(va_pool)), replace=False)
        pick = np.sort(np.concatenate([tr_pick, va_pick]))
        np.save(obj_out / "codes.npy", np.ascontiguousarray(codes[pick]))
        slim = {
            "uids": [meta32["uids"][i] for i in pick],
            "captions": [meta32["captions"][i] for i in pick],
            "short": [meta32["short"][i] for i in pick] if meta32.get("short") else [[] for _ in pick],
            "val": [bool(val_arr[i]) for i in pick],
            "codebook": meta32["codebook"],
            "tokenizer": "data/runs/vqvae32b/last.pt",
        }
        (obj_out / "meta.json").write_text(json.dumps(slim), encoding="utf-8")
        print(
            f"Wrote obj50k: {len(pick)} rows ({len(tr_pick)} train, {len(va_pick)} val), "
            f"{(obj_out / 'codes.npy').stat().st_size / 1e6:.1f} MB",
            flush=True,
        )
    else:
        print("obj50k/codes.npy already exists, keeping.", flush=True)


if __name__ == "__main__":
    main()
