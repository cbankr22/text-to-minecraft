"""Pack the release files into data/release/ and write SHA256SUMS.txt.

    .venv/Scripts/python scripts/pack_release.py --onnx data/onnx_quartz2 --cobble data/release/craftgvt-cobble-1.0.zip

Quartz shares the text encoder, tokenizer files and decoder of the Cobble download, so its zip holds only its own
two models. It unzips into .minecraft/config/ttmc/, next to Cobble.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, default=ROOT / "data/onnx_quartz2")
    ap.add_argument("--cobble", type=Path, default=ROOT / "data/release/craftgvt-cobble-1.0.zip")
    ap.add_argument("--attribution", type=Path, default=ROOT / "data/release/attribution.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/release")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.onnx / "quartz.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(args.cobble) as z:
        names = {Path(n).name: n for n in z.namelist()}
        missing = {"clip_text.onnx", "decoder.onnx", "vocab.json", "merges.txt", "ttmc.json"} - set(names)
        assert not missing, f"Quartz needs these from the Cobble download: {missing}"
        cobble = json.loads(z.read(names["ttmc.json"]))
    assert meta["kind"] == "quartz_cascade_64"
    assert meta["blocks"] == cobble["blocks"], "Quartz and Cobble must share one block list"
    meta["version"] = "1.0"

    quartz = args.out / "craftgvt-quartz-1.0.zip"
    with zipfile.ZipFile(quartz, "w", zipfile.ZIP_STORED) as z:
        z.writestr("quartz/quartz.json", json.dumps(meta, indent=2))
        for f in ("flow.onnx", "refiner64.onnx"):
            z.write(args.onnx / f, f"quartz/{f}")
        z.write(ROOT / "docs/QUARTZ_CARD.md", "quartz/README.md")
        z.write(ROOT / "docs/licenses/SDXL_OPENRAIL.md", "quartz/SDXL_OPENRAIL.md")
    with zipfile.ZipFile(quartz) as z:
        assert z.testzip() is None

    credits = args.out / "craftgvt-attribution-1.1.zip"
    with zipfile.ZipFile(credits, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(args.attribution, "attribution.csv")
        z.write(ROOT / "ATTRIBUTION.md", "ATTRIBUTION.md")

    version = next(line.split("=")[1].strip() for line in (ROOT / "mod/gradle.properties").read_text(encoding="utf-8").splitlines()
                   if line.startswith("version="))
    jar = args.out / f"craftgvt-{version}.jar"
    shutil.copy2(ROOT / "mod/build/libs" / jar.name, jar)
    files = [jar, args.cobble, quartz, credits]
    (args.out / "SHA256SUMS.txt").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files), encoding="utf-8",
                                             newline="\n")
    for f in files:
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
