"""Shared building blocks for the Streamlit front-end (``apps/``).

The UI is a single multipage app (``st.navigation``): every entry point
(``apps/app.py``, ``apps/predict_app.py``, ``apps/train_app.py``) calls
:func:`run_app`, which sets the page config, the shared sidebar (model selector
+ model status) and the navigation, then runs the selected page.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODELS_DIR = Path("models")  # relative to the project root (see use_repo_root)
DEFAULT_ZIP = "data/raw/imagedatabase.zip"
DEFAULT_MODEL = "models/kyberge"

# Reference categorical palette (fixed order) + text inks; markers add a second encoding.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

PAGES = {
    "predict": ("views/predict.py", "Clasificar imágenes", ":material/image_search:", "clasificar"),
    "model": ("views/model.py", "Modelo y evaluación", ":material/monitoring:", "modelo"),
    "train": ("views/train.py", "Entrenar modelo", ":material/model_training:", "entrenar"),
}

CSS = """
<style>
/* tighter, calmer layout */
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}
h1 {font-size: 1.85rem !important; font-weight: 700 !important; padding-bottom: .1rem !important;}
h2 {font-size: 1.3rem !important; font-weight: 650 !important;}
h3 {font-size: 1.08rem !important; font-weight: 650 !important;}
[data-testid="stMetric"] {padding: .55rem .85rem;}
[data-testid="stMetricLabel"] p {font-size: .82rem; color: #5f6368;}
[data-testid="stMetricValue"] {font-size: 1.55rem;}
[data-testid="stCaptionContainer"] {color: #5f6368;}
.wst-label {font-size: 1.45rem; font-weight: 700; line-height: 1.2; margin: .1rem 0 .2rem 0;}
.wst-chip {display:inline-block; padding: .12rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.wst-ok {background: #e6f4ea; color: #137333;}
.wst-warn {background: #fef7e0; color: #8a5a00;}
.wst-muted {color: #5f6368; font-size: .85rem;}
/* phones: KPI cards in a 2-column grid instead of a tall stack */
@media (max-width: 640px) {
  .block-container {padding-top: 1.2rem;}
  h1 {font-size: 1.5rem !important;}
  /* descendant selectors only (the markdown renderer escapes the child combinator) */
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {gap: .5rem !important;}
  div[data-testid="stColumn"]:has(div[data-testid="stMetric"]) {
      min-width: calc(50% - .5rem) !important; flex: 1 1 calc(50% - .5rem) !important; width: calc(50% - .5rem) !important;}
  [data-testid="stMetricValue"] {font-size: 1.2rem;}
  [data-testid="stMetric"] {padding: .4rem .6rem;}
}
.wst-section {font-size: .78rem; letter-spacing: .06em; text-transform: uppercase; color: #5f6368;
              font-weight: 650; margin: .4rem 0 .2rem 0;}
</style>
"""


# ------------------------------------------------------------------- paths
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


def read_json(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------- formatting
def chip(text: str, ok: bool) -> str:
    return f'<span class="wst-chip {"wst-ok" if ok else "wst-warn"}">{text}</span>'


def section(text: str) -> None:
    import streamlit as st

    st.markdown(f'<div class="wst-section">{text}</div>', unsafe_allow_html=True)


def thumb_data_uri(img: np.ndarray, size: int = 72) -> str:
    """float [0,1] or uint8 grayscale -> PNG data URI (for st.column_config.ImageColumn)."""
    if img.dtype != np.uint8:
        img = np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", small)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def review_table(preds):
    """Test predictions that need attention (errors or OOD alarms), with Spanish column names.

    Returns ``(dataframe, column_config)`` ready for ``st.dataframe``.
    """
    import pandas as pd
    import streamlit as st

    wrong = preds["label"] != preds["predicted"]
    mask = wrong | preds["is_out_of_distribution"]
    sub, w = preds[mask], wrong[mask]
    df = pd.DataFrame(
        {
            "Imagen": sub["member"].str.rsplit("/", n=1).str[-1].to_numpy(),
            "Clase real": sub["label"].to_numpy(),
            "Predicción": sub["predicted"].to_numpy(),
            "Tipo": ["✗ Error de clasificación" if x else "⚠️ Alerta OOD (predicción correcta)" for x in w],
            "Probabilidad": (sub["probability"] * 100).to_numpy(),
            "Score OOD": sub["ood_score"].to_numpy(),
            "Referencia más parecida": sub["nearest_reference"].str.replace("/", " / ", regex=False).to_numpy(),
        }
    ).sort_values("Tipo", kind="stable")
    cfg = {
        "Probabilidad": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100),
        "Score OOD": st.column_config.NumberColumn(format="%.1f"),
    }
    return df, cfg


def config_to_toml(cfg: dict[str, Any]) -> str:
    """Minimal TOML writer for the flat 2-level config dict used by :class:`wst4ml.config.Config`."""

    def fmt(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list | tuple):
            return "[" + ", ".join(fmt(x) for x in v) + "]"
        return repr(v)

    lines = [f"{k} = {fmt(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {fmt(vv)}" for kk, vv in v.items()]
    return "\n".join(lines) + "\n"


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


# ------------------------------------------------------------ cached data
def _st():
    import streamlit as st

    return st


def load_predictor(model_dir: str):
    return _cached_predictor(model_dir, _mtime(Path(model_dir) / "model.npz"))


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


def _cache_resource(fn):
    return _st().cache_resource(show_spinner="Cargando modelo y banco de filtros wavelet (solo la primera vez)…")(fn)


@_cache_resource
def _cached_predictor(model_dir: str, version: float):  # version = artifact mtime -> reload after retraining
    from .pipeline import Predictor

    pr = Predictor(model_dir)
    pr.features(np.zeros((1, pr.image_size, pr.image_size), np.float32))  # warm-up: builds the filter bank
    return pr


# ------------------------------------------------------------- app shell
def run_app(app_file: str, default: str = "predict") -> None:
    """Page config + shared sidebar + navigation. Called by every entry point."""
    st = _st()
    root = use_repo_root(app_file)
    st.set_page_config(
        page_title="WST4ML · Texturas",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="auto",  # collapsed on phones, open on desktop
        menu_items={"About": "WST4ML — clasificación de texturas con Wavelet Scattering Transform."},
    )
    st.markdown(CSS, unsafe_allow_html=True)

    apps_dir = root / "apps"
    pages = {
        key: st.Page(apps_dir / path, title=title, icon=icon, url_path=url, default=(key == default))
        for key, (path, title, icon, url) in PAGES.items()
    }
    nav = st.navigation(
        {"Uso": [pages["predict"], pages["model"]], "Desarrollo": [pages["train"]]},
        expanded=True,
    )
    _sidebar_model_selector()
    nav.run()


def _sidebar_model_selector() -> None:
    st = _st()
    models = available_models()
    with st.sidebar:
        st.markdown("### 🔬 WST4ML")
        st.caption("Clasificación de texturas con Wavelet Scattering Transform")
        if not models:
            st.error("No hay modelos en `models/`. Entrena uno en **Entrenar modelo**.", icon=":material/error:")
            st.session_state["model_dir"] = None
            return
        if st.session_state.get("model_dir") not in models:  # set before the widget exists (no index= conflict)
            st.session_state["model_dir"] = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
        st.selectbox(
            "Modelo activo",
            models,
            key="model_dir",
            help="Artefactos disponibles en `models/`. El modelo elegido se usa en todas las páginas.",
        )
        meta = read_json(Path(st.session_state["model_dir"]) / "metadata.json") or {}
        tm = meta.get("test_metrics", {})
        acc = tm.get("accuracy")
        st.markdown(
            f"`{meta.get('head', '?')}` · {len(meta.get('classes', []))} clases · "
            f"dataset `{meta.get('data', {}).get('dataset', '?')}`  \n"
            + (f"Exactitud en test: **{acc:.1%}** (n={tm.get('n')})" if acc is not None else "Sin métricas de test")
        )
