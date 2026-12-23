"""Prompt list for teacher data generation (distillation): ~400 Minecraft-relevant subjects
x styles / materials / colors, sampled without duplicates and balanced per subject.

    .venv/Scripts/python scripts/teacher_prompts.py --n 20000 --out data/teacher/prompts_big.txt
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

# subject -> which modifier pools make sense for it
BUILDINGS = """house; cottage; cabin; farmhouse; barn; windmill; watermill; lighthouse; castle; fortress;
keep; watchtower; wizard tower; tower; church; cathedral; chapel; temple; pagoda; shrine; mosque; palace;
manor; mansion; villa; townhouse; tavern; inn; blacksmith forge; bakery; market stall; shop; library;
school; town hall; clock tower; bell tower; city gate; castle gate; drawbridge; bridge; covered bridge;
well; fountain; gazebo; greenhouse; treehouse; hut; igloo; yurt; tent; teepee; longhouse; log cabin;
treetop house; mushroom house; pumpkin house; gingerbread house; hobbit hole; dwarven hall; elven house;
witch hut; haunted house; ruined tower; ancient ruins; colosseum; pyramid; ziggurat; aztec temple;
greek temple; roman villa; japanese house; chinese pavilion; tudor house; victorian house; log fort;
pirate hideout; observatory; airship dock; train station; skyscraper; apartment building; modern house;
beach house; stilt house; boathouse; harbor; dock; stable; chicken coop; silo; granary; storage shed;
garage; gas station; diner; fire station; police station; hospital; factory; power plant; space station;
moon base; dome habitat; bunker; arena; stadium; amphitheater; mausoleum; tomb; crypt; obelisk;
monument; statue plinth; ruined castle; floating castle; ice palace; desert fort; jungle temple;
underwater dome; volcano lair; dragon lair""".replace("\n", " ")
VEHICLES = """car; sports car; race car; pickup truck; truck; bus; van; jeep; motorcycle; bicycle; tractor;
steam locomotive; train; tram; tank; submarine; sailing ship; pirate ship; galleon; viking ship;
rowboat; canoe; yacht; steamboat; battleship; aircraft carrier; fighter jet; biplane; airliner;
helicopter; hot air balloon; airship; zeppelin; rocket; space shuttle; spaceship; ufo; mech;
wagon; horse carriage; covered wagon; cart; sled; snowmobile; bulldozer; excavator; crane; fire truck;
ambulance; ice cream truck; go kart; skateboard; tricycle""".replace("\n", " ")
CREATURES = """dragon; turtle; tortoise; frog; snail; elephant; giraffe; lion; tiger; bear; panda; polar bear;
wolf; fox; deer; moose; horse; unicorn; cow; pig; sheep; goat; chicken; duck; swan; owl; eagle; parrot;
penguin; flamingo; peacock; whale; shark; dolphin; octopus; squid; crab; lobster; jellyfish; fish;
seahorse; starfish; snake; crocodile; lizard; dinosaur; t-rex; triceratops; stegosaurus; mammoth;
rhinoceros; hippo; gorilla; monkey; kangaroo; koala; rabbit; squirrel; hedgehog; mouse; cat; dog;
camel; bee; butterfly; ladybug; beetle; spider; scorpion; ant; griffin; phoenix; kraken; hydra;
golem; giant; troll; ogre; goblin; knight; wizard; king; queen; samurai; ninja; viking warrior;
pirate captain; astronaut; robot; scarecrow; snowman; skeleton; zombie; mermaid; centaur; minotaur;
sphinx; gargoyle""".replace("\n", " ")
OBJECTS = """chair; armchair; throne; sofa; bench; table; dining table; desk; bed; bunk bed; wardrobe; bookshelf;
cabinet; chest; treasure chest; barrel; crate; lamp; lantern; street lamp; candle; chandelier;
fireplace; stove; oven; anvil; cauldron; well bucket; clock; grandfather clock; globe; telescope;
piano; guitar; drum; harp; jukebox; radio; television; computer; vase; flower pot; teapot; mug;
cup; bowl; plate of food; cake; birthday cake; hamburger; pizza; ice cream cone; donut; apple;
banana; strawberry; watermelon; pineapple; carrot; mushroom; pumpkin; sword; axe; shield; bow;
crossbow; spear; hammer; pickaxe; shovel; helmet; crown; trophy; gem; crystal; potion bottle;
magic staff; book; scroll; map; key; bell; anchor; cannon; catapult; ballista; trebuchet; windmill
toy; rocking horse; teddy bear; sandcastle; snow globe; music box; hourglass; compass; mailbox;
fire hydrant; phone booth; vending machine; arcade machine; fountain pen; umbrella; hat; boot""".replace("\n", " ")
NATURE = """oak tree; pine tree; birch tree; palm tree; willow tree; cherry blossom tree; maple tree; baobab tree;
dead tree; giant tree; bonsai tree; cactus; giant mushroom; bush; flower bed; sunflower; rose bush;
bamboo; rock formation; boulder; mountain; volcano; waterfall; floating island; small island; coral reef;
cave entrance; crystal cluster; iceberg; hill; canyon; oasis""".replace("\n", " ")

STYLE_ARCH = ["medieval", "fantasy", "rustic", "gothic", "japanese", "chinese", "nordic", "desert",
              "tropical", "steampunk", "futuristic", "modern", "victorian", "elven", "dwarven",
              "abandoned", "snowy", "spooky", "cozy", "grand", "small", "tall", "ancient", "cartoon"]
MATERIAL_ARCH = ["stone", "wooden", "brick", "sandstone", "marble", "log", "cobblestone", "white",
                 "red-roofed", "blue-roofed", "mossy", "golden", "glass", "dark oak", "spruce"]
COLORS = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "white", "black", "brown",
          "gray", "golden", "teal", "silver"]
STYLE_THING = ["cute", "cartoon", "realistic", "giant", "small", "ancient", "futuristic", "steampunk",
               "medieval", "fantasy", "robotic", "crystal", "wooden", "stone", "pixel-art style", "low-poly"]
STYLE_NATURE = ["autumn", "snowy", "giant", "tiny", "magical", "glowing", "tropical", "spooky", "lush"]


def article(s: str) -> str:
    return ("an " if s[0] in "aeiou" else "a ") + s


def subjects(block: str) -> list[str]:
    return [s.strip() for s in block.split(";") if s.strip()]


def variants(subject: str, kind: str, rng: random.Random) -> str:
    r = rng.random()
    if kind == "building":
        if r < 0.15:
            return article(subject)
        if r < 0.5:
            return article(f"{rng.choice(STYLE_ARCH)} {subject}")
        if r < 0.8:
            return article(f"{rng.choice(MATERIAL_ARCH)} {subject}")
        return article(f"{rng.choice(STYLE_ARCH)} {rng.choice(MATERIAL_ARCH)} {subject}")
    if kind == "nature":
        return article(subject) if r < 0.3 else article(f"{rng.choice(STYLE_NATURE)} {subject}")
    if r < 0.2:
        return article(subject)
    if r < 0.55:
        return article(f"{rng.choice(COLORS)} {subject}")
    if r < 0.85:
        return article(f"{rng.choice(STYLE_THING)} {subject}")
    return article(f"{rng.choice(STYLE_THING)} {rng.choice(COLORS)} {subject}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", type=Path, default=Path("data/teacher/prompts_big.txt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pools = ([(s, "building") for s in subjects(BUILDINGS)] + [(s, "thing") for s in subjects(VEHICLES)]
             + [(s, "thing") for s in subjects(CREATURES)] + [(s, "thing") for s in subjects(OBJECTS)]
             + [(s, "nature") for s in subjects(NATURE)])
    # buildings are what players ask for most: weight them 2x
    weights = [2.0 if k == "building" else 1.0 for _, k in pools]
    seen: set[str] = set()
    out: list[str] = []
    tries = 0
    while len(out) < args.n and tries < args.n * 50:
        tries += 1
        s, k = rng.choices(pools, weights)[0]
        p = variants(s, k, rng)
        if p not in seen:
            seen.add(p)
            out.append(p)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(pools)} subjects, {len(out)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
