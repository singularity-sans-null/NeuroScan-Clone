import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "streamlit_app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def make_phantom(size=256, tumor=True, seed=0):
    """Grayscale RGB 'head' phantom: bright ellipse on black, optional bright blob."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    cy = cx = size / 2
    head = ((xx - cx) / (size * 0.38)) ** 2 + ((yy - cy) / (size * 0.45)) ** 2 <= 1
    gray = np.zeros((size, size), np.float32)
    gray[head] = 110 + rng.normal(0, 12, head.sum())
    if tumor:
        blob = (xx - cx * 1.2) ** 2 + (yy - cy * 0.8) ** 2 <= (size * 0.08) ** 2
        gray[blob] = 220
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


@pytest.fixture
def phantom():
    return make_phantom()
