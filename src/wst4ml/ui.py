"""Helpers shared by the Streamlit apps (paths, plotting palette)."""

from __future__ import annotations

import os
from pathlib import Path

MODELS_DIR = Path("models")  # relative to the project root (see use_repo_root)
DEFAULT_ZIP = "data/raw/imagedatabase.zip"

# Reference categorical palette (fixed order) + text inks; markers add a second encoding.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def use_repo_root(app_file: str) -> Path:
    """Configs and model manifests store paths relative to the project root (the parent of
    ``apps/``); chdir there so they resolve whatever directory Streamlit was launched from."""
    root = Path(app_file).resolve().parents[1]
    os.chdir(root)
    return root


def available_models() -> list[str]:
    if not MODELS_DIR.exists():
        return []
    return sorted(p.parent.as_posix() for p in MODELS_DIR.glob("*/metadata.json"))


def style_axes(ax, xlabel: str = "", ylabel: str = "") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
