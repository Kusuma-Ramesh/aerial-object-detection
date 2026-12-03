"""Small shared helpers (JSON io, image overlays, formatting)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Not JSON serialisable: {type(o)}")

    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")


def load_json(path: Path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def overlay_heatmap(image: Image.Image, heat: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend a 2-D heat array (0..1, any size) over a PIL image using the 'inferno' colormap."""
    from matplotlib import colormaps

    image = image.convert("RGB")
    h = np.asarray(heat, dtype=np.float32)
    h = (h - h.min()) / (h.max() - h.min() + 1e-8)
    h_img = Image.fromarray(h).resize(image.size, Image.BICUBIC)
    h = np.clip(np.asarray(h_img, dtype=np.float32), 0, 1)
    colored = (colormaps["inferno"](h)[..., :3] * 255).astype(np.uint8)
    base = np.asarray(image, dtype=np.float32)
    mix = (1 - alpha * h[..., None]) * base + alpha * h[..., None] * colored
    return Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8))


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"
