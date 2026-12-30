"""
Render the figures used on the project page (docs/).

For a few test frames from HIT-UAV this writes the clean frame, the same frame
with the labelled people outlined, and the snow and fog versions produced by
scripts/augmentations.py, the same code used to train Model B.

Usage: python scripts/make_site_figures.py
"""
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from augmentations import apply_smoke, apply_snow  # noqa: E402

DATA = ROOT / "data" / "raw" / "hit-uav"
OUT = ROOT / "docs" / "assets"
FRAMES = ["1_60_80_0_00707", "1_110_30_0_02555", "1_60_30_0_00007"]
BOX = (60, 200, 255)  # BGR


def people(stem: str, w: int, h: int):
    for line in (DATA / "labels" / "test" / f"{stem}.txt").read_text().splitlines():
        cls, cx, cy, bw, bh = line.split()
        if cls != "0":
            continue
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        yield int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for i, stem in enumerate(FRAMES, 1):
        img = cv2.imread(str(DATA / "images" / "test" / f"{stem}.jpg"))
        h, w = img.shape[:2]
        boxed = img.copy()
        n = 0
        for x1, y1, x2, y2 in people(stem, w, h):
            cv2.rectangle(boxed, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), BOX, 2)
            n += 1
        np.random.seed(7 + i)
        variants = {"clean": img, "labels": boxed, "snow": apply_snow(img), "fog": apply_smoke(img)}
        for name, frame in variants.items():
            cv2.imwrite(str(OUT / f"frame{i}-{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(f"frame{i}: {stem}  {w}x{h}  {n} people")


if __name__ == "__main__":
    main()
