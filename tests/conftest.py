from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
REAL_ZIP = REPO / "data" / "raw" / "imagedatabase.zip"
REAL_MODEL = REPO / "models" / "kyberge"


def _texture(kind: str, rng: np.random.Generator, size: int = 48) -> np.ndarray:
    """Synthetic, clearly separable textures: horizontal stripes, vertical stripes, blobs."""
    yy, xx = np.mgrid[0:size, 0:size]
    phase = rng.uniform(0, 2 * np.pi)
    if kind == "hstripes":
        img = np.sin(yy * 0.8 + phase)
    elif kind == "vstripes":
        img = np.sin(xx * 0.8 + phase)
    else:
        img = cv2.GaussianBlur(rng.normal(size=(size, size)), (0, 0), 3)
    img = img + rng.normal(0, 0.15, img.shape)
    img = (img - img.min()) / (img.max() - img.min() + 1e-9)
    return np.round(img * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def synthetic_zip(tmp_path_factory) -> Path:
    """A tiny archive with the same layout as the real one: <dataset>/<class>/<file>."""
    path = tmp_path_factory.mktemp("data") / "synthetic.zip"
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w") as zf:
        for cls in ("hstripes", "vstripes", "blobs"):
            for i in range(12):
                ok, buf = cv2.imencode(".png", _texture(cls, rng))
                assert ok
                zf.writestr(f"toy/{cls}/{i:02d}.png", buf.tobytes())
        ok, buf = cv2.imencode(".png", _texture("blobs", rng))
        zf.writestr("other/blobs/00.png", buf.tobytes())
        zf.writestr("toy/readme.txt", b"not an image")
    return path


@pytest.fixture(scope="session")
def synthetic_config(synthetic_zip, tmp_path_factory):
    from wst4ml.config import Config

    out = tmp_path_factory.mktemp("run")
    return Config.from_dict(
        {
            "output_dir": str(out / "model"),
            "reports_dir": str(out / "reports"),
            "cache_dir": str(out / "cache"),
            "data": {"zip_path": str(synthetic_zip), "dataset": "toy", "image_size": 32, "test_size": 0.25, "seed": 0},
            "scattering": {"J": 2, "L": 4, "max_order": 2},
            "model": {"n_components": 10, "k": 1, "ood_quantile": 0.95, "calibration_folds": 3},
        }
    ).validate()


def png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return io.BytesIO(buf.tobytes()).getvalue()
