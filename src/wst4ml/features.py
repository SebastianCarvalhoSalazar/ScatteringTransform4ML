"""2-D wavelet scattering feature extraction (kymatio, NumPy backend) with disk caching.

The scattering transform has no trainable parameters, so its coefficients can be
computed once per (image, configuration) and cached safely: caching cannot leak
information between train and test because nothing is fitted at this stage.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from .config import ScatteringConfig

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]


def n_scattering_channels(J: int, L: int, max_order: int) -> int:
    """Number of scattering channels: 1 + J*L (+ L^2 * J(J-1)/2 for order 2)."""
    n = 1 + J * L
    if max_order >= 2:
        n += L * L * J * (J - 1) // 2
    return n


class ScatteringExtractor:
    """Compute flattened 2-D scattering coefficients for batches of square images."""

    def __init__(self, cfg: ScatteringConfig, image_size: int, batch_size: int = 16):
        self.cfg = cfg
        self.image_size = image_size
        self.batch_size = batch_size

    @cached_property
    def _scattering(self):
        from kymatio.numpy import Scattering2D  # imported lazily: building filters takes time

        return Scattering2D(
            J=self.cfg.J, shape=(self.image_size, self.image_size), L=self.cfg.L, max_order=self.cfg.max_order
        )

    @property
    def n_features(self) -> int:
        spatial = (self.image_size // 2**self.cfg.J) ** 2  # kymatio output is floor(N / 2**J)
        return n_scattering_channels(self.cfg.J, self.cfg.L, self.cfg.max_order) * spatial

    def transform(self, images: np.ndarray, progress: ProgressFn | None = None) -> np.ndarray:
        """``images``: float32 (N, H, W) in [0, 1] -> float32 (N, n_features)."""
        images = np.asarray(images, dtype=np.float32)
        if images.ndim == 2:
            images = images[None]
        if images.shape[1:] != (self.image_size, self.image_size):
            raise ValueError(f"Expected images of shape (N, {self.image_size}, {self.image_size}), got {images.shape}")
        out = []
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            sx = self._scattering(batch)
            out.append(sx.reshape(len(batch), -1).astype(np.float32))
            if progress:
                progress(min(start + self.batch_size, len(images)), len(images))
        return np.concatenate(out, axis=0) if out else np.empty((0, self.n_features), np.float32)


@lru_cache(maxsize=8)
def get_extractor(cfg: ScatteringConfig, image_size: int) -> ScatteringExtractor:
    """Per-process extractor cache: building kymatio's filter bank takes ~14 s for
    200x200 / J=6, so it must not be rebuilt for every chunk or call (joblib's loky
    workers are reused across calls, so the cache survives between them)."""
    return ScatteringExtractor(cfg, image_size)


def _transform_chunk(cfg: ScatteringConfig, image_size: int, images: np.ndarray) -> np.ndarray:
    return get_extractor(cfg, image_size).transform(images)


def extract_features(
    images: np.ndarray,
    cfg: ScatteringConfig,
    image_size: int,
    n_jobs: int = 1,
    progress: ProgressFn | None = None,
) -> np.ndarray:
    """Scattering features for ``images``; ``n_jobs > 1`` splits the batch across processes."""
    if n_jobs == 1 or len(images) < 2 * n_jobs:
        return get_extractor(cfg, image_size).transform(images, progress=progress)
    from joblib import Parallel, delayed

    chunks = np.array_split(images, n_jobs)
    parts = Parallel(n_jobs=n_jobs)(delayed(_transform_chunk)(cfg, image_size, c) for c in chunks if len(c))
    if progress:
        progress(len(images), len(images))
    return np.concatenate(parts, axis=0)


def cache_key(data_sha256: str, members: Sequence[str], cfg: ScatteringConfig, image_size: int, tag: str = "") -> str:
    payload = json.dumps(
        {"data": data_sha256, "members": list(members), "cfg": vars(cfg), "size": image_size, "tag": tag},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def cached_features(
    cache_dir: str | Path | None,
    key: str,
    compute: Callable[[], np.ndarray],
) -> np.ndarray:
    """Return features from ``cache_dir/<key>.npy`` or compute and store them."""
    if cache_dir is None:
        return compute()
    path = Path(cache_dir) / f"scattering_{key}.npy"
    if path.exists():
        log.info("Loading cached scattering features from %s", path)
        return np.load(path, allow_pickle=False)
    feats = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats, allow_pickle=False)
    log.info("Cached scattering features at %s", path)
    return feats
