"""Image decoding and normalisation shared by training and inference.

A single function, :func:`preprocess`, defines the input contract of the model so
that training (images read from the zip) and inference (uploaded files, paths)
can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class ImageDecodeError(ValueError):
    """Raised when bytes cannot be decoded as an image."""


def decode_grayscale(data: bytes) -> np.ndarray:
    """Decode encoded image bytes (JPEG/PNG/...) into a uint8 grayscale array."""
    if not data:
        raise ImageDecodeError("Empty image payload")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ImageDecodeError("Could not decode image (unsupported or corrupt file)")
    return img


def preprocess(img: np.ndarray, size: int) -> np.ndarray:
    """Grayscale uint8/float image -> float32 array in [0, 1] of shape (size, size).

    Mirrors the original pipeline: grayscale, ``cv2.resize`` (bilinear) to a square,
    divide by 255.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY if img.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if img.ndim != 2:
        raise ImageDecodeError(f"Expected a 2-D grayscale image, got shape {img.shape}")
    if img.shape != (size, size):
        img = cv2.resize(img, (size, size))
    if img.dtype == np.uint8:
        out = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        out = img.astype(np.float32) / 65535.0
    else:  # floats are assumed to already be in [0, 1]
        out = img.astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def load_image(source: str | Path | bytes, size: int) -> np.ndarray:
    """Load an image from a path or raw bytes and apply :func:`preprocess`."""
    data = source if isinstance(source, bytes | bytearray) else Path(source).read_bytes()
    return preprocess(decode_grayscale(bytes(data)), size)


def thumbnail(img: np.ndarray, size: int = 96) -> np.ndarray:
    """float [0,1] image -> small uint8 thumbnail (stored inside model artifacts)."""
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.round(small * 255.0).astype(np.uint8)


def dihedral(img: np.ndarray, k: int) -> np.ndarray:
    """k-th element (0..7) of the dihedral group D4: rotation by k*90° (mod 4), flipped if k >= 4."""
    out = np.rot90(img, k % 4)
    return (out[:, ::-1] if k >= 4 else out).copy()


NORMALIZATIONS = ("none", "per_image")


def normalize(images: np.ndarray, mode: str) -> np.ndarray:
    """Photometric normalisation applied right before the scattering transform.

    ``per_image`` standardises every image to zero mean / unit variance, which makes
    the features invariant to global affine intensity changes (brightness, contrast).
    """
    if mode == "none":
        return images
    if mode == "per_image":
        x = np.asarray(images, dtype=np.float32)
        axes = (-2, -1)
        mean = x.mean(axis=axes, keepdims=True)
        std = np.maximum(x.std(axis=axes, keepdims=True), 1e-6)
        return ((x - mean) / std).astype(np.float32)
    raise ValueError(f"Unknown normalisation {mode!r}; expected one of {NORMALIZATIONS}")
