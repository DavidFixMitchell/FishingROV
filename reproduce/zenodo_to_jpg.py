#!/usr/bin/env python3
"""Rebuild the JPG source tree that every bundled model and metric uses.

The Zenodo record (doi:10.5281/zenodo.10156830) publishes the frames as PNG.
All FishingROV training data, and every image-based metric in this bundle,
were produced from a JPG copy of those PNGs made with exactly these settings:

    Pillow  Image.convert("RGB").save(format="JPEG", quality=98,
                                      subsampling=0, optimize=True)

Frames are not resized. Non-image files (VIAME CSVs) are copied unchanged.
Run it on the extracted Zenodo folders, then verify the result with
``--verify data/source_jpg_sha256.txt``. Byte-identical output was confirmed
with Pillow 12.1/12.2 and libjpeg-turbo 2.1.5 and 3.1.4.

Example (Test split only, about 5,642 frames):

    python tools/zenodo_to_jpg.py \
      --source-root data/source/zenodo_scallop \
      --output-root data/source/zenodo_scallop_JPG \
      --splits "Test files" \
      --verify data/source_jpg_sha256.txt
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, features

QUALITY = 98
IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
SPLITS = ("Training files", "Test files")


def convert_image(src: Path, dst: Path, quality: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as image:
        image.convert("RGB").save(dst, format="JPEG", quality=quality, subsampling=0, optimize=True)


def process(task: tuple[Path, Path, int]) -> str:
    src, dst, quality = task
    for attempt in range(3):
        try:
            if src.suffix.lower() in IMAGE_EXTS:
                convert_image(src, dst.with_suffix(".jpg"), quality)
                return "image"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return "copied"
        except OSError as exc:
            if attempt == 2:
                print(f"[warn] skipping {src}: {exc}", file=sys.stderr)
    return "skipped"


def verify(output_root: Path, checksum_file: Path, splits: tuple[str, ...]) -> int:
    expected = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            if rel.split("/", 1)[0] in splits:
                expected[rel] = digest
    missing = mismatched = 0
    for rel, digest in expected.items():
        path = output_root / rel
        if not path.is_file():
            missing += 1
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            mismatched += 1
    print(f"Verified {len(expected) - missing - mismatched}/{len(expected)} JPGs byte-identical "
          f"(missing {missing}, different {mismatched})")
    return 0 if missing == mismatched == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Folder holding the extracted Zenodo 'Training files/' and/or 'Test files/'")
    parser.add_argument("--output-root", type=Path, required=True, help="New folder for the JPG tree")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--quality", type=int, default=QUALITY,
                        help="Keep at 98 to reproduce the bundle; other values give different inputs")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 12))
    parser.add_argument("--verify", type=Path, help="sha256 list to check the output against")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_root, output_root = args.source_root.resolve(), args.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output root already exists and is not empty: {output_root} (use --overwrite)")

    tasks = []
    for split in args.splits:
        src_split = source_root / split
        if not src_split.is_dir():
            raise SystemExit(f"Missing split directory: {src_split}")
        for src in sorted(src_split.rglob("*")):
            if src.is_file():
                tasks.append((src, output_root / src.relative_to(source_root), args.quality))

    counts = {"image": 0, "copied": 0, "skipped": 0}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for outcome in pool.map(process, tasks):
            counts[outcome] += 1

    print(f"Wrote {output_root}")
    print(f"  JPGs written: {counts['image']}; other files copied: {counts['copied']}; skipped: {counts['skipped']}")
    print(f"  quality={args.quality} subsampling=0 optimize=True; Pillow {Image.__version__}, "
          f"libjpeg-turbo {features.version('libjpeg_turbo')}")
    if args.quality != QUALITY:
        print("  WARNING: quality differs from the bundle's 98; results will not match the reported metrics.")
    if args.verify:
        return verify(output_root, args.verify, tuple(args.splits))
    return 0 if counts["skipped"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
