"""Página «Entrenar modelo»: configuración guiada en 4 bloques → entrenamiento → resultados persistentes."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from wst4ml.config import Config
from wst4ml.data import build_index, file_sha256, list_datasets
from wst4ml.evaluation import plot_confusion_matrix
from wst4ml.features import n_scattering_channels
from wst4ml.pipeline import features_cached, train
from wst4ml.ui import DEFAULT_ZIP, config_to_toml, review_table, section


@st.cache_data(show_spinner=False)
def zip_info(zip_path: str, mtime: float) -> tuple[dict, str]:
    return list_datasets(zip_path), file_sha256(zip_path)


@st.cache_data(show_spinner=False)
def class_counts(zip_path: str, mtime: float, dataset: str) -> dict[str, int]:
    return build_index(zip_path, dataset)["label"].value_counts().sort_index().to_dict()


st.title("Entrenar modelo")
st.caption(
    "Entrena el pipeline *scattering 2D → StandardScaler → PCA → clasificador* sobre una carpeta del ZIP de imágenes. "
    "El split es estratificado y con semilla (reproducible); las métricas se calculan sobre el split de test."
)

zip_path = DEFAULT_ZIP
if not Path(zip_path).exists():
    st.error(f"No existe `{zip_path}`.", icon=":material/folder_off:")
    st.stop()
mtime = Path(zip_path).stat().st_mtime
datasets, data_sha = zip_info(zip_path, mtime)

# ─── Configuración (2×2 bloques) ─────────────────────────────────────────────
row1 = st.columns(2, gap="medium")
with row1[0].container(border=True):
    section("1 · Datos")
    names = list(datasets)
    dataset = st.selectbox("Carpeta del ZIP", names, index=names.index("kyberge") if "kyberge" in names else 0)
    counts = class_counts(zip_path, mtime, dataset)
    classes = st.multiselect("Clases", datasets[dataset], default=datasets[dataset],
                             help="Se necesitan al menos 2 clases.")
    c1, c2 = st.columns(2)
    test_size = c1.slider("Proporción de test", 0.1, 0.5, 0.2, 0.05)
    seed = c2.number_input("Semilla", 0, 10_000, 42)
    n_img = sum(counts.get(c, 0) for c in classes)
    st.caption(f"{n_img} imágenes · ≈{round(n_img * (1 - test_size))} train / ≈{round(n_img * test_size)} test")

with row1[1].container(border=True):
    section("2 · Representación (scattering 2D)")
    c1, c2 = st.columns(2)
    J = c1.number_input("Escalas J", 2, 7, 6, help="Invariancia a traslaciones de hasta 2^J píxeles.")
    L = c2.number_input("Orientaciones L", 2, 12, 6)
    normalize = st.toggle("Normalización por imagen", value=True,
                          help="Media 0 y varianza 1 por imagen: invariancia a brillo y contraste (recomendado).")
    augment = st.toggle("Aumento por rotaciones y espejos (×8, lento)", value=False,
                        help="Añade 7 vistas rotadas/espejadas por imagen de entrenamiento.")
    n_feat = n_scattering_channels(int(J), int(L), 2) * (200 // 2 ** int(J)) ** 2
    st.caption(f"{n_feat:,} coeficientes por imagen".replace(",", "."))

row2 = st.columns(2, gap="medium")
with row2[0].container(border=True):
    section("3 · Clasificador")
    head_label = st.radio(
        "Tipo", ["Regresión logística", "1-NN coseno (original)"], horizontal=True,
        help="La regresión logística es más precisa y da probabilidades calibradas (ver Modelo y evaluación).",
    )
    head = "logreg" if head_label.startswith("Regresión") else "knn"
    c1, c2 = st.columns(2)
    n_components = c1.number_input("Componentes PCA", 2, 400, 200)
    if head == "logreg":
        C = c2.number_input("Regularización C", 0.001, 100.0, 1.0, format="%.3f", help="Menor C = más regularización.")
        k = 1
    else:
        k = c2.number_input("Vecinos k", 1, 15, 1)
        C = 1.0

with row2[1].container(border=True):
    section("4 · Salida")
    default_name = f"{dataset}-{head}-J{J}L{L}"
    name = st.text_input("Nombre del modelo", value=default_name, help="Se guardará en models/<nombre>.")
    valid = bool(re.fullmatch(r"[A-Za-z0-9_.-]+", name or ""))
    out_dir = Path("models") / (name or "_")
    exists = valid and (out_dir / "metadata.json").exists()
    overwrite = st.checkbox("Sobrescribir si ya existe", value=False, disabled=not exists)
    if not valid:
        st.error("Usa solo letras, números, «-», «_» o «.».", icon=":material/error:")
    elif exists and not overwrite:
        st.warning(f"`{out_dir}` ya existe.", icon=":material/warning:")
    else:
        st.caption(f"Destino: `{out_dir}` · reportes en `reports/{name}`")

cfg = Config.from_dict(
    {
        "output_dir": str(out_dir),
        "reports_dir": f"reports/{name}",
        "cache_dir": "data/processed",
        "data": {"zip_path": zip_path, "dataset": dataset, "classes": classes, "test_size": float(test_size),
                 "seed": int(seed), "normalize": "per_image" if normalize else "none",
                 "augment": "dihedral" if augment else "none"},
        "scattering": {"J": int(J), "L": int(L)},
        "model": {"head": head, "n_components": int(n_components), "C": float(C), "k": int(k)},
    }
)

# ─── Acción ──────────────────────────────────────────────────────────────────
problems = []
if len(classes) < 2:
    problems.append("selecciona al menos dos clases")
if not valid:
    problems.append("corrige el nombre del modelo")
if exists and not overwrite:
    problems.append("elige otro nombre o permite sobrescribir")
cached = len(classes) >= 2 and features_cached(cfg, data_sha)

a1, a2 = st.columns([3, 1.2], vertical_alignment="center")
if problems:
    a1.warning("Para entrenar: " + "; ".join(problems) + ".", icon=":material/rule:")
else:
    eta = "unos segundos (coeficientes en caché)" if cached else (
        f"≈{max(1, round(n_img * (8 if augment else 1) * 0.17 / 60))} min (hay que calcular los coeficientes)")
    a1.info(f"Listo para entrenar con {n_img} imágenes · tiempo estimado: {eta}.", icon=":material/schedule:")
go = a2.button("Entrenar modelo", type="primary", icon=":material/play_arrow:", disabled=bool(problems),
               use_container_width=True)

if go:
    try:
        cfg.validate()
    except ValueError as exc:
        st.error(f"Configuración inválida: {exc}", icon=":material/error:")
        st.stop()
    with st.status("Entrenando…", expanded=True) as status:
        bar = st.progress(0.0, text="Coeficientes scattering")
        res = train(cfg, progress=lambda i, n: bar.progress(i / n, text=f"Coeficientes scattering {i}/{n}"))
        status.update(label="Entrenamiento completado", state="complete", expanded=False)
    st.session_state["last_run"] = {
        "metrics": res.metrics, "predictions": res.predictions, "out_dir": str(out_dir), "config": cfg.to_dict(),
    }
    st.session_state["toast"] = f"Modelo guardado en {out_dir}"
    st.rerun()  # refresh the action bar (the model name now exists) while keeping the results below

if msg := st.session_state.pop("toast", None):
    st.toast(msg, icon=":material/check_circle:")

# ─── Resultados del último entrenamiento (persisten entre interacciones) ─────
run = st.session_state.get("last_run")
if run:
    m, preds = run["metrics"], run["predictions"]
    st.divider()
    r1, r2 = st.columns([3, 1.2], vertical_alignment="center")
    r1.subheader("Resultado del último entrenamiento")
    r1.caption(f"Guardado en `{run['out_dir']}` · reportes en `{run['config']['reports_dir']}`")

    def _activate(path=run["out_dir"]):
        st.session_state["model_dir"] = path

    if r2.button("Usar este modelo", icon=":material/arrow_forward:", on_click=_activate, use_container_width=True):
        st.switch_page("views/predict.py")

    lo, hi = m["accuracy_ci95_wilson"]
    k = st.columns(5)
    k[0].metric("Exactitud (test)", f"{m['accuracy']:.1%}", border=True)
    k[1].metric("IC 95 % (Wilson)", f"{lo:.0%} – {hi:.0%}", border=True)
    k[2].metric("Macro-F1", f"{m['macro_f1']:.3f}", border=True)
    k[3].metric("Calibración (ECE)", f"{m['calibration']['ece']:.3f}", border=True)
    k[4].metric("Tiempo", f"{sum(m['timing_seconds'].values()):.0f} s", border=True)

    errors, err_cfg = review_table(preds)
    t1, t2, t3, t4 = st.tabs(["Matriz y métricas por clase", f"Errores y alertas ({len(errors)})",
                              "Todas las predicciones", "Configuración"])
    with t1:
        c1, c2 = st.columns([1.05, 1], gap="large")
        fig = plot_confusion_matrix(m["confusion_matrix"], m["labels"], title="", xlabel="Predicción",
                                    ylabel="Clase real", colorbar=False, figsize=(5.4, 4.4))
        c1.pyplot(fig, use_container_width=True)
        plt.close(fig)
        per = pd.DataFrame({c: m["per_class"][c] for c in m["labels"]}).T
        per.columns = ["Precisión", "Exhaustividad", "F1", "Imágenes"]
        c2.dataframe(per.style.format({"Precisión": "{:.3f}", "Exhaustividad": "{:.3f}", "F1": "{:.3f}",
                                       "Imágenes": "{:.0f}"}), use_container_width=True)
    with t2:
        if errors.empty:
            st.success("Sin errores ni alertas de fuera de distribución en test.", icon=":material/check_circle:")
        else:
            st.dataframe(errors, hide_index=True, use_container_width=True, column_config=err_cfg)
    with t3:
        st.dataframe(preds, hide_index=True, use_container_width=True, height=320)
        st.download_button("Descargar predicciones (CSV)", preds.to_csv(index=False).encode(),
                           "test_predictions.csv", "text/csv", icon=":material/download:")
    with t4:
        toml_text = config_to_toml(run["config"])
        st.code(toml_text, language="toml")
        st.download_button("Descargar config.toml", toml_text.encode(), "config.toml", "text/plain",
                           icon=":material/download:")
        st.caption("Reproduce este entrenamiento desde la CLI con `wst4ml train --config config.toml`.")
