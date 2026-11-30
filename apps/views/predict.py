"""Página «Clasificar imágenes»: resumen del lote → tabla de decisión → detalle → mapa → historial."""

from __future__ import annotations

import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from wst4ml.pipeline import SPLIT_FILE
from wst4ml.preprocessing import SUPPORTED_EXTENSIONS, ImageDecodeError
from wst4ml.ui import INK, MARKERS, SERIES, chip, load_predictor, section, style_axes, thumb_data_uri

model_dir = st.session_state.get("model_dir")
if not model_dir:
    st.stop()
predictor = load_predictor(model_dir)
model, meta = predictor.model, predictor.model.metadata
classes = meta["classes"]
threshold = float(model.ood_threshold_)
version = (Path(model_dir) / "model.npz").stat().st_mtime


@st.cache_data(show_spinner=False)
def sample_images(model_dir: str, zip_path: str, n_per_class: int) -> list[dict]:
    """Held-out test images (never used for training) to try the app without uploads."""
    split = pd.read_csv(Path(model_dir) / SPLIT_FILE)
    test = split[split["split"] == "test"].groupby("label").head(n_per_class)
    with zipfile.ZipFile(zip_path) as zf:
        return [
            {"name": f"{r.label} · {r.member.rsplit('/', 1)[-1]}", "data": zf.read(r.member), "true": r.label}
            for r in test.itertuples()
        ]


@st.cache_data(show_spinner=False, max_entries=512)
def analyse(model_dir: str, version: float, data: bytes, n_neighbours: int) -> dict:
    preds, imgs, feats = load_predictor(model_dir).predict([data], n_neighbours=n_neighbours)
    return {"pred": preds[0], "image": imgs[0], "feat": feats[0]}


# ─── Encabezado ──────────────────────────────────────────────────────────────
head_l, head_r = st.columns([5, 1], vertical_alignment="center")
head_l.title("Clasificar imágenes")
head_l.caption(
    f"Identifica la textura entre **{len(classes)} clases** ({', '.join(classes)}), muestra las imágenes de "
    "referencia más parecidas y avisa cuando una imagen no se parece a nada de lo aprendido."
)
with head_r.popover("Guía", icon=":material/help:", use_container_width=True):
    st.markdown(
        f"""
- **Predicción y probabilidad**: salida de la regresión logística sobre los coeficientes *scattering*.
- **Estado** · {chip("Fiable", True)} la imagen se parece a las de entrenamiento ·
  {chip("Revisar", False)} el *score OOD* (distancia de Mahalanobis) supera el umbral **{threshold:.1f}**:
  la imagen es atípica y **la etiqueta no es fiable aunque la probabilidad sea alta**.
- **Referencias más parecidas**: imágenes de entrenamiento con menor distancia coseno (0 = idéntica).
- **Espacio de características**: proyección de las dos primeras componentes PCA.
""",
        unsafe_allow_html=True,
    )

# ─── Entrada ─────────────────────────────────────────────────────────────────
c_src, c_n, c_opt = st.columns([2.2, 1.4, 1], vertical_alignment="bottom")
source = c_src.segmented_control(
    "Origen de las imágenes", ["Ejemplos de test", "Mis imágenes"], default="Ejemplos de test", key="source"
) or "Ejemplos de test"
with c_opt.popover("Opciones", icon=":material/tune:", use_container_width=True):
    n_neigh = st.slider("Referencias similares a mostrar", 1, 5, 3)

inputs: list[dict] = []
if source == "Ejemplos de test":
    n_per_class = c_n.selectbox("Ejemplos por clase", [1, 2, 3, 4], index=0)
    zip_path = meta["data"]["zip_path"]
    if Path(zip_path).exists():
        inputs = sample_images(model_dir, zip_path, n_per_class)
    else:
        st.warning(f"No se encuentra `{zip_path}`: usa **Mis imágenes**.", icon=":material/folder_off:")
else:
    uploads = st.file_uploader(
        "Imágenes a clasificar",
        type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS],
        accept_multiple_files=True,
    )
    inputs = [{"name": f.name, "data": f.getvalue(), "true": None} for f in uploads or []]

if not inputs:
    st.info(
        "Sube una o varias imágenes (JPG, PNG, BMP o TIFF) para clasificarlas, o elige **Ejemplos de test**.",
        icon=":material/upload:",
    )
    st.stop()

# ─── Inferencia (cacheada por contenido de archivo) ──────────────────────────
results, failed = [], []
with st.spinner(f"Analizando {len(inputs)} imagen(es)…"):
    for item in inputs:
        try:
            results.append(item | analyse(model_dir, version, item["data"], n_neigh))
        except ImageDecodeError as exc:
            failed.append((item["name"], str(exc)))
for name, err in failed:
    st.error(f"**{name}** no se pudo leer: {err}", icon=":material/broken_image:")
if not results:
    st.stop()

history = st.session_state.setdefault("history", [])
seen = {(h["Imagen"], h["Predicción"]) for h in history}
for r in results:
    p = r["pred"]
    if (r["name"], p.label) not in seen:
        history.append({"Imagen": r["name"], "Predicción": p.label, "Probabilidad": round(p.probability, 4),
                        "Estado": "Revisar" if p.is_out_of_distribution else "Fiable",
                        "Score OOD": round(p.ood_score, 2), "Modelo": model_dir})

# ─── Resumen ejecutivo ───────────────────────────────────────────────────────
n = len(results)
n_ood = sum(r["pred"].is_out_of_distribution for r in results)
known = [r for r in results if r["true"]]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Imágenes analizadas", n, border=True)
k2.metric("Requieren revisión", n_ood, help=f"Score OOD > {threshold:.1f}: no se parecen al entrenamiento.", border=True)
in_dist = [r["pred"].probability for r in results if not r["pred"].is_out_of_distribution]
k3.metric("Confianza media (fiables)", f"{np.mean(in_dist):.1%}" if in_dist else "—", border=True)
if known:
    hits = sum(r["pred"].label == r["true"] for r in known)
    k4.metric("Aciertos (etiqueta conocida)", f"{hits}/{len(known)}", border=True)
else:
    reliable = [r["pred"].label for r in results if not r["pred"].is_out_of_distribution]
    top = pd.Series(reliable).value_counts() if reliable else None
    k4.metric("Clase más frecuente (fiables)", top.index[0] if top is not None else "—",
              help=f"{top.iloc[0]} de {len(reliable)} imágenes fiables" if top is not None else None, border=True)

if n_ood:
    st.warning(
        f"**{n_ood} de {n}** imágenes están fuera de distribución: su etiqueta no es fiable. Revísalas en *Detalle*.",
        icon=":material/warning:",
    )
else:
    st.success("Todas las imágenes se parecen a las texturas de entrenamiento.", icon=":material/check_circle:")

tab_sum, tab_det, tab_map, tab_hist = st.tabs(
    ["Resumen", "Detalle por imagen", "Espacio de características", f"Historial ({len(history)})"]
)

# ─── Tabla de decisión ───────────────────────────────────────────────────────
with tab_sum:
    rows = []
    for r in results:
        p = r["pred"]
        row = {
            "Miniatura": thumb_data_uri(r["image"]),
            "Imagen": r["name"],
            "Predicción": p.label,
            "Probabilidad": p.probability * 100,
            "Estado": "⚠️ Revisar" if p.is_out_of_distribution else "✅ Fiable",
            "_review": p.is_out_of_distribution,
            "Score OOD": p.ood_score,
            "Referencia más parecida": f"{p.neighbours[0].label} ({p.neighbours[0].distance:.3f})",
        }
        if known:
            row["Real"] = r["true"] or "—"
            row["Acierto"] = ("✓" if p.label == r["true"] else "✗") if r["true"] else "—"
        rows.append(row)
    # images that need attention first, then the least confident ones
    table = (pd.DataFrame(rows).sort_values(["_review", "Probabilidad"], ascending=[False, True], kind="stable")
             .drop(columns="_review"))
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Miniatura": st.column_config.ImageColumn("", width="small"),
            "Probabilidad": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100),
            "Score OOD": st.column_config.NumberColumn(format="%.1f", help=f"Umbral: {threshold:.1f}"),
        },
    )
    st.download_button(
        "Descargar resultados (CSV)",
        table.drop(columns="Miniatura").to_csv(index=False).encode(),
        "predicciones.csv",
        "text/csv",
        icon=":material/download:",
    )

# ─── Detalle de una imagen ───────────────────────────────────────────────────
with tab_det:
    order = sorted(range(n), key=lambda i: (not results[i]["pred"].is_out_of_distribution, i))
    idx = st.selectbox(
        "Imagen",
        order,
        format_func=lambda i: ("⚠️ " if results[i]["pred"].is_out_of_distribution else "✅ ") + results[i]["name"],
    )
    r, p = results[idx], results[idx]["pred"]
    with st.container(border=True):
        c_img, c_pred, c_ref = st.columns([1, 1.15, 1.6], gap="medium")
        c_img.image(r["image"], caption=r["name"], clamp=True, use_container_width=True)
        with c_pred:
            section("Predicción")
            st.markdown(f'<div class="wst-label">{p.label}</div>', unsafe_allow_html=True)
            status = chip("Fiable", True) if not p.is_out_of_distribution else chip("Revisar · fuera de distribución", False)
            st.markdown(status, unsafe_allow_html=True)
            if r["true"]:
                ok = p.label == r["true"]
                st.markdown(f"Etiqueta real: **{r['true']}** {'✓' if ok else '✗'}")
            top3 = sorted(p.probabilities.items(), key=lambda kv: -kv[1])[:3]
            st.dataframe(
                pd.DataFrame(top3, columns=["Clase", "Probabilidad"]).assign(Probabilidad=lambda d: d.Probabilidad * 100),
                hide_index=True,
                use_container_width=True,
                column_config={"Probabilidad": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100)},
            )
            st.caption(f"Score OOD **{p.ood_score:.1f}** · umbral {threshold:.1f}")
        with c_ref:
            section("Referencias más parecidas")
            st.image(
                [model.thumbnails_[nb.index] for nb in p.neighbours],
                caption=[f"{nb.label} · d={nb.distance:.3f}" for nb in p.neighbours],
                width=118,
            )
            st.caption("Distancia coseno en el espacio PCA (0 = idéntica). Sirven para comprobar visualmente la predicción.")
        if p.is_out_of_distribution:
            st.warning(
                "La imagen es atípica respecto al entrenamiento: la probabilidad no es una garantía. "
                "Compárala con las referencias o añade ejemplos de este tipo y reentrena.",
                icon=":material/report:",
            )

# ─── Mapa PCA ────────────────────────────────────────────────────────────────
with tab_map:
    emb = model.embeddings_
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, cls in enumerate(model.classes_):
        m = model.labels_ == cls
        ax.scatter(emb[m, 0], emb[m, 1], s=26, alpha=0.75, color=SERIES[i % len(SERIES)],
                   marker=MARKERS[i % len(MARKERS)], edgecolors="white", linewidths=0.6, label=cls)
    q = model.project(np.stack([r["feat"] for r in results]))
    ood_mask = np.array([r["pred"].is_out_of_distribution for r in results])
    ax.scatter(q[~ood_mask, 0], q[~ood_mask, 1], s=230, marker="*", color=INK, edgecolors="white", linewidths=1.2,
               label="imagen analizada", zorder=5)
    if ood_mask.any():
        ax.scatter(q[ood_mask, 0], q[ood_mask, 1], s=230, marker="*", color="#f2a600", edgecolors=INK,
                   linewidths=1.0, label="imagen a revisar (OOD)", zorder=6)
    for r_, (x, y) in zip(results, q[:, :2], strict=True):
        ax.annotate(r_["name"].split(" · ")[0][:16], (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8, color=INK)
    style_axes(ax, "Componente principal 1", "Componente principal 2")
    ax.legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(
        "Cada punto es una imagen de referencia; las estrellas son las imágenes analizadas. Dos componentes resumen "
        f"solo parte de la información ({model.explained_variance_ratio_[:2].sum():.0%} de la varianza), así que "
        "una estrella lejos de todos los grupos sugiere una imagen atípica, pero la decisión usa las 200 componentes."
    )

# ─── Historial ───────────────────────────────────────────────────────────────
with tab_hist:
    st.dataframe(pd.DataFrame(history), hide_index=True, use_container_width=True)
    c1, c2, _ = st.columns([1.2, 1, 3])
    c1.download_button("Descargar historial", pd.DataFrame(history).to_csv(index=False).encode(), "historial.csv",
                       "text/csv", icon=":material/download:")
    if c2.button("Limpiar historial", icon=":material/delete:"):
        st.session_state["history"] = []
        st.rerun()
