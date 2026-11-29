"""Dataset access: images are read straight from the versioned zip archive.

The original code extracted the zip to ``extracted_images/``, re-encoded every
image as JPEG into ``processed_data/`` and trained from those files (an extra
lossy step and OS-dependent paths). Here a dataset is just a table of
``(member, label)`` rows that point inside the zip; splits are stratified and
seeded, and therefore reproducible.
"""

from __future__ import annotations

import hashlib
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .preprocessing import SUPPORTED_EXTENSIONS, decode_grayscale, preprocess


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def list_datasets(zip_path: str | Path) -> dict[str, list[str]]:
    """Return ``{dataset_folder: [class, ...]}`` found in the archive."""
    out: dict[str, set[str]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) >= 3 and parts[2] and parts[2].lower().endswith(SUPPORTED_EXTENSIONS):
                out.setdefault(parts[0], set()).add(parts[1])
    return {k: sorted(v) for k, v in sorted(out.items())}


def build_index(zip_path: str | Path, dataset: str, classes: Iterable[str] = ()) -> pd.DataFrame:
    """List the images of ``dataset`` as a DataFrame with columns ``member`` and ``label``.

    Rows are sorted, so the index is identical on every OS / run.
    """
    wanted = set(classes)
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) != 3 or parts[0] != dataset or not parts[2]:
                continue
            if not parts[2].lower().endswith(SUPPORTED_EXTENSIONS):
                continue
            if wanted and parts[1] not in wanted:
                continue
            rows.append({"member": name, "label": parts[1]})
    df = pd.DataFrame(rows, columns=["member", "label"])
    if df.empty:
        raise ValueError(f"No images found for dataset={dataset!r} classes={sorted(wanted)} in {zip_path}")
    missing = wanted - set(df["label"])
    if missing:
        raise ValueError(f"Classes not found in archive: {sorted(missing)}")
    return df.sort_values(["label", "member"]).reset_index(drop=True)


def split_index(df: pd.DataFrame, test_size: float, seed: int) -> pd.DataFrame:
    """Add a ``split`` column (train/test) using a seeded, stratified split."""
    train_idx, test_idx = train_test_split(
        df.index.to_numpy(), test_size=test_size, random_state=seed, stratify=df["label"]
    )
    out = df.copy()
    out["split"] = "train"
    out.loc[test_idx, "split"] = "test"
    return out


def read_member(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    return decode_grayscale(zf.read(member))


def load_images(zip_path: str | Path, members: Iterable[str], size: int) -> np.ndarray:
    """Decode + preprocess the given members -> float32 array (N, size, size)."""
    members = list(members)
    out = np.empty((len(members), size, size), dtype=np.float32)
    with zipfile.ZipFile(zip_path) as zf:
        for i, m in enumerate(members):
            out[i] = preprocess(read_member(zf, m), size)
    return out


def read_member_bytes(zip_path: str | Path, member: str) -> bytes:
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(member)
