from __future__ import annotations

import os
from typing import Dict, List, Optional

from PIL import Image

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp")


def index_images(folders: List[str], base: str) -> Dict[str, str]:
    """basename without extension -> path relative to base."""
    index = {}
    for folder in folders:
        if not os.path.isdir(folder):
            raise SystemExit(f"image folder not found: {folder}")
        for dirpath, dirs, files in os.walk(folder):
            dirs.sort()
            for name in sorted(files):
                stem, ext = os.path.splitext(name)
                if ext.lower() in IMAGE_EXT and not name.startswith("."):
                    index.setdefault(stem, os.path.relpath(os.path.join(dirpath, name), base))
    return index


def readable(path: str) -> bool:
    try:
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def first_readable(keys: List[str], index: Dict[str, str], base: str) -> Optional[str]:
    for key in keys:
        rel = index.get(key)
        if rel is not None and readable(os.path.join(base, rel)):
            return rel
    return None


def report(name: str, records: List[dict], expected: Dict[str, Dict[int, int]]) -> None:
    print(f"{name}: posts written vs Supplementary Table S1")
    for split in ("train", "test"):
        for label, label_name in ((1, "fake"), (0, "real")):
            n = sum(r["split"] == split and r["label"] == label for r in records)
            want = expected[split][label]
            print(f"  {split:5s} {label_name}: {n:6d}  (S1: {want}, diff {n - want:+d})")
