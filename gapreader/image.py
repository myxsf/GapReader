"""Decode a binned scalar field PNG into its class grid (row 0 at bottom)."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

NO_DATA = -2
UNREADABLE = -1
GREY = (200, 200, 200)


def decode(img, layout):
    """Class grid of an RGB image (H x W x 3 array) under a layout."""
    a = np.asarray(img)[..., :3]
    left, top = layout["origin"]
    H, W = layout["shape"]
    s = layout["s"]
    c = a[top + s // 2 : top + H * s : s, left + s // 2 : left + W * s : s].astype(int)[::-1]
    K = np.full((H, W), UNREADABLE)
    for k, col in enumerate(layout["colours"]):
        K[(c == col).all(-1)] = k
    K[(c == GREY).all(-1)] = NO_DATA
    return K


def load(png_path, layout):
    """Class grid of a PNG file."""
    return decode(Image.open(png_path).convert("RGB"), layout)


def load_item(json_path, which="coarse"):
    """A question with its published image, as stored in examples/data: (item, layout, class grid)."""
    json_path = Path(json_path)
    item = json.loads(json_path.read_text(encoding="utf-8"))
    layout = item[which]
    return item, layout, load(json_path.parent / layout["image"], layout)
