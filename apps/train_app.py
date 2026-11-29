"""Streamlit training app: pick a dataset/classes/hyper-parameters, train, inspect
held-out metrics and save a versioned model that the prediction app can load.

Run from the repository root:  streamlit run apps/train_app.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd
import streamlit as st

from wst4ml.config import Config
from wst4ml.data import list_datasets
from wst4ml.evaluation import plot_confusion_matrix
from wst4ml.pipeline import train
from wst4ml.ui import DEFAULT_ZIP, use_repo_root

use_repo_root(__file__)
st.set_page_config(page_title="WST4ML · Entrenamiento", layout="wide", page_icon="🧪")
st.title("🧪 Entrenamiento del clasificador WST")
st.markdown(
    "Entrena el pipeline **scattering 2D → StandardScaler → PCA → cabeza** sobre una carpeta del ZIP, "
    "con un split estratificado y con semilla (reproducible). Las métricas se calculan sobre el split "
    "de test, que no se usa para ajustar nada."
)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
st.sidebar.header("Datos")
zip_path = st.sidebar.text_input("ZIP de imágenes", value=DEFAULT_ZIP)
if not Path(zip_path).exists():
    st.error(f"No existe `{zip_path}`.")
    st.stop()
datasets = list_datasets(zip_path)
dataset = st.sidebar.selectbox(
    "Carpeta (dataset)", list(datasets), index=list(datasets).index("kyberge") if "kyberge" in datasets else 0
)
classes = st.sidebar.multiselect("Clases", datasets[dataset], default=datasets[dataset])
test_size = st.sidebar.slider("Proporción de test", 0.1, 0.5, 0.2, 0.05)
seed = st.sidebar.number_input("Semilla", 0, 10_000, 42)

st.sidebar.header("Modelo")
head = st.sidebar.radio(
    "Cabeza", ["logreg", "knn"], horizontal=True,
    help="logreg: regresión logística multinomial (recomendada). knn: regla original 1-NN coseno.",
)
c1, c2 = st.sidebar.columns(2)
J = c1.number_input("J (escalas)", 2, 7, 6)
L = c2.number_input("L (orientaciones)", 2, 12, 6)
n_components = st.sidebar.number_input("Componentes PCA", 2, 400, 200)
C = st.sidebar.number_input("C (logreg)", 0.001, 100.0, 1.0, format="%.3f", disabled=head != "logreg")
k = st.sidebar.number_input("k (knn)", 1, 15, 1, disabled=head != "knn")
augment = st.sidebar.toggle("Aumento diédrico (×8, lento)", value=False)

st.sidebar.header("Salida")
default_name = f"{dataset}-{head}-J{J}L{L}"
name = st.sidebar.text_input("Nombre del modelo (models/<nombre>)", value=default_name)
overwrite = st.sidebar.checkbox("Permitir sobrescribir un modelo existente", value=False)

if not re.fullmatch(r"[A-Za-z0-9_.-]+", name or ""):
    st.sidebar.error("Nombre inválido: usa letras, números, '-', '_' o '.'.")
    st.stop()
out_dir = Path("models") / name
exists = (out_dir / "metadata.json").exists()
if exists and not overwrite:
    st.sidebar.warning(f"`{out_dir}` ya existe; marca la casilla para sobrescribirlo.")

cfg = Config.from_dict(
    {
        "output_dir": str(out_dir),
        "reports_dir": f"reports/{name}",
        "cache_dir": "data/processed",
        "data": {"zip_path": zip_path, "dataset": dataset, "classes": classes, "test_size": test_size,
                 "seed": int(seed), "augment": "dihedral" if augment else "none"},
        "scattering": {"J": int(J), "L": int(L)},
        "model": {"head": head, "n_components": int(n_components), "C": float(C), "k": int(k)},
    }
)

with st.expander("Configuración efectiva (equivalente TOML para la CLI)"):
    st.json(cfg.to_dict())

can_train = len(classes) >= 2 and (overwrite or not exists)
if len(classes) < 2:
    st.warning("Selecciona al menos dos clases.")

if st.button("🚀 Entrenar", type="primary", disabled=not can_train):
    try:
        cfg.validate()
    except ValueError as exc:
        st.error(f"Configuración inválida: {exc}")
        st.stop()
    bar = st.progress(0.0, text="Calculando coeficientes scattering (se cachean en data/processed)…")
    with st.spinner("Entrenando…"):
        res = train(cfg, progress=lambda i, n: bar.progress(i / n, text=f"Scattering {i}/{n}"))
    bar.empty()
    m = res.metrics
    st.success(f"Modelo guardado en `{out_dir}` · reportes en `reports/{name}`")

    cols = st.columns(5)
    cols[0].metric("Accuracy (test)", f"{m['accuracy']:.3f}")
    cols[1].metric("IC 95 % (Wilson)", f"{m['accuracy_ci95_wilson'][0]:.2f}–{m['accuracy_ci95_wilson'][1]:.2f}")
    cols[2].metric("Macro-F1", f"{m['macro_f1']:.3f}")
    cols[3].metric("ECE", f"{m['calibration']['ece']:.3f}")
    cols[4].metric("Tiempo", f"{sum(m['timing_seconds'].values()):.1f} s")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Matriz de confusión (test)")
        st.pyplot(plot_confusion_matrix(m["confusion_matrix"], m["labels"], title=f"n={m['n']}"))
    with right:
        st.subheader("Métricas por clase")
        per = pd.DataFrame({c: m["per_class"][c] for c in m["labels"]}).T
        st.dataframe(per.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}))
    st.subheader("Predicciones de test")
    st.dataframe(res.predictions, hide_index=True, use_container_width=True)
    st.info(
        "Usa este modelo en la app de predicción (selector **Artefacto**) o desde la CLI: "
        f"`wst4ml predict --model {out_dir} imagen.jpg`"
    )
