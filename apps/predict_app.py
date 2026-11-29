"""Streamlit inference app: upload texture images and get a label, probabilities,
an out-of-distribution warning and the most similar reference images.

Run from the repository root:  streamlit run apps/predict_app.py
"""

from __future__ import annotations

import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from wst4ml.pipeline import SPLIT_FILE, Predictor
from wst4ml.preprocessing import SUPPORTED_EXTENSIONS, ImageDecodeError
from wst4ml.ui import INK, MARKERS, SERIES, available_models, style_axes, use_repo_root

use_repo_root(__file__)
st.set_page_config(page_title="WST4ML · Clasificador de texturas", layout="wide", page_icon="🔬")


@st.cache_resource(show_spinner="Cargando modelo y construyendo el banco de filtros wavelet…")
def load_predictor(model_dir: str) -> Predictor:
    pr = Predictor(model_dir)
    pr.extractor.transform(np.zeros((1, pr.image_size, pr.image_size), np.float32))  # warm-up (filter bank)
    return pr


@st.cache_data(show_spinner=False)
def sample_images(model_dir: str, zip_path: str, n_per_class: int = 1) -> list[tuple[str, bytes]]:
    """A few held-out test images (never seen during training) to try the app without uploads."""
    split = pd.read_csv(f"{model_dir}/{SPLIT_FILE}")
    test = split[split["split"] == "test"].groupby("label").head(n_per_class)
    with zipfile.ZipFile(zip_path) as zf:
        return [(f"{row.label} · {row.member.rsplit('/', 1)[-1]}", zf.read(row.member)) for row in test.itertuples()]


# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.header("Modelo")
models = available_models()
if not models:
    st.error("No hay modelos entrenados en `models/`. Ejecuta `wst4ml train --config configs/kyberge.toml`.")
    st.stop()
model_dir = st.sidebar.selectbox("Artefacto", models, index=models.index("models/kyberge") if "models/kyberge" in models else 0)
predictor = load_predictor(model_dir)
model, meta = predictor.model, predictor.model.metadata

tm = meta.get("test_metrics", {})
st.sidebar.markdown(
    "\n".join(
        [
            f"- **Cabeza:** `{meta['head']}` · **clases:** {len(meta['classes'])}",
            f"- **Scattering:** J={predictor.config.scattering.J}, L={predictor.config.scattering.L} "
            f"→ {meta['n_scattering_features']} coeficientes",
            f"- **Normalización:** `{predictor.config.data.normalize}`",
            f"- **PCA:** {meta['n_components']} comp. ({meta['explained_variance']:.1%} de varianza)",
            f"- **Test (n={tm.get('n', '–')}):** accuracy {tm.get('accuracy', float('nan')):.3f}",
            f"- **Umbral OOD:** {meta['ood_threshold']:.2f} (cuantil {meta['ood_quantile']:.0%})",
        ]
    )
)

st.sidebar.header("Imágenes")
uploads = st.sidebar.file_uploader(
    "📤 Sube una o más imágenes", type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS], accept_multiple_files=True
)
use_samples = st.sidebar.toggle("Usar ejemplos del split de test", value=not uploads)
n_neigh = st.sidebar.slider("Vecinos similares a mostrar", 1, 5, 3)

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🔬 Clasificador de texturas con Wavelet Scattering Transform")
st.markdown(
    "Cada imagen se convierte a escala de grises, se redimensiona a "
    f"{predictor.image_size}×{predictor.image_size}, se transforma con **scattering 2D** (kymatio), "
    "se proyecta con **StandardScaler + PCA** y se clasifica. Además se muestran las imágenes de referencia "
    "más parecidas (distancia coseno) y una alerta si la imagen **no se parece a ninguna clase conocida** "
    "(distancia de Mahalanobis por encima del umbral calibrado)."
)

inputs: list[tuple[str, bytes]] = []
if uploads:
    inputs += [(f.name, f.getvalue()) for f in uploads]
if use_samples:
    inputs += sample_images(model_dir, meta["data"]["zip_path"])

if "history" not in st.session_state:
    st.session_state.history = []

results = []
if inputs:
    progress = st.progress(0.0, text="Calculando coeficientes scattering…")
    for i, (name, data) in enumerate(inputs, start=1):
        try:
            preds, imgs, feats = predictor.predict([data], n_neighbours=n_neigh)
            results.append((name, imgs[0], preds[0], feats[0]))
        except ImageDecodeError as exc:
            st.error(f"**{name}**: {exc}")
        progress.progress(i / len(inputs), text=f"Procesada {i}/{len(inputs)}: {name}")
    progress.empty()
    for name, _, p, _ in results:
        key = (name, p.label, round(p.probability, 4))
        if key not in {(h["Imagen"], h["Predicción"], h["Probabilidad"]) for h in st.session_state.history}:
            st.session_state.history.append(
                {"Imagen": name, "Predicción": p.label, "Probabilidad": round(p.probability, 4),
                 "Fuera de distribución": p.is_out_of_distribution, "Score OOD": round(p.ood_score, 2)}
            )
else:
    st.info("Sube imágenes desde la barra lateral o activa **Usar ejemplos del split de test**.")

# ─── Results gallery ─────────────────────────────────────────────────────────
if results:
    st.subheader("Predicciones")
    for name, img, p, _ in results:
        with st.container(border=True):
            cols = st.columns([1.1, 1.6, 2.6])
            cols[0].image(img, caption=name, clamp=True, use_container_width=True)
            with cols[1]:
                st.markdown(f"### {p.label}")
                st.metric("Probabilidad", f"{p.probability:.1%}")
                if p.is_out_of_distribution:
                    st.warning(
                        f"⚠️ Fuera de distribución (score {p.ood_score:.1f} > {model.ood_threshold_:.1f}). "
                        "La imagen no se parece a las texturas de entrenamiento: la etiqueta no es fiable."
                    )
                else:
                    st.success(f"✅ Dentro de distribución (score {p.ood_score:.1f} ≤ {model.ood_threshold_:.1f})")
                probs = pd.DataFrame({"clase": list(p.probabilities), "probabilidad": list(p.probabilities.values())})
                st.dataframe(
                    probs.sort_values("probabilidad", ascending=False),
                    hide_index=True,
                    column_config={"probabilidad": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)},
                    use_container_width=True,
                )
            with cols[2]:
                st.markdown("**Referencias más similares** (distancia coseno en el espacio PCA)")
                ncols = st.columns(len(p.neighbours))
                for c, nb in zip(ncols, p.neighbours, strict=True):
                    c.image(model.thumbnails_[nb.index], caption=f"{nb.label}\nd={nb.distance:.3f}", use_container_width=True)

    # ─── PCA map (kept from the original app) ────────────────────────────────
    st.subheader("🔎 Mapa PCA (PC1 vs PC2) de las referencias y de las imágenes actuales")
    emb = model.embeddings_
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, cls in enumerate(model.classes_):
        m = model.labels_ == cls
        ax.scatter(emb[m, 0], emb[m, 1], s=28, alpha=0.75, color=SERIES[i % len(SERIES)],
                   marker=MARKERS[i % len(MARKERS)], edgecolors="white", linewidths=0.6, label=cls)
    q = model.project(np.stack([r[3] for r in results]))  # reuse the features computed above
    ax.scatter(q[:, 0], q[:, 1], s=260, marker="*", color=INK, edgecolors="white", linewidths=1.2, label="imagen actual", zorder=5)
    for (name, *_), (x, y) in zip(results, q[:, :2], strict=True):
        ax.annotate(name.split(" · ")[0][:18], (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color=INK)
    style_axes(ax, "PC1", "PC2")
    ax.legend(frameon=False, fontsize=9, loc="best")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ─── Session history ─────────────────────────────────────────────────────────
with st.expander(f"Historial de la sesión ({len(st.session_state.history)})"):
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, use_container_width=True)
        if st.button("Limpiar historial"):
            st.session_state.history = []
            st.rerun()
    else:
        st.write("Sin predicciones todavía.")
