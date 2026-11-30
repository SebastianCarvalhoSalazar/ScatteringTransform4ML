"""Página «Modelo y evaluación»: estado del modelo activo, rendimiento y ficha técnica."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from wst4ml.evaluation import plot_confusion_matrix
from wst4ml.ui import chip, config_to_toml, load_predictor, read_json, review_table, section

model_dir = st.session_state.get("model_dir")
if not model_dir:
    st.stop()
predictor = load_predictor(model_dir)  # loading verifies the SHA-256 of model.npz
model, meta, cfg = predictor.model, predictor.model.metadata, predictor.config
report = read_json(Path(cfg.reports_dir) / "test_metrics.json")
tm = meta.get("test_metrics", {})

st.title("Modelo y evaluación")
st.caption(
    f"`{model_dir}` · entrenado el {meta['created_utc'].replace('T', ' ').rstrip('Z')} UTC · "
    f"dataset `{meta['data']['dataset']}` · wst4ml {meta.get('wst4ml_version', '?')}"
)
st.markdown(chip("Integridad verificada (SHA-256)", True), unsafe_allow_html=True)

# ─── Indicadores clave ───────────────────────────────────────────────────────
k = st.columns(5)
lo, hi = tm.get("accuracy_ci95_wilson", [None, None])
k[0].metric("Exactitud (test)", f"{tm['accuracy']:.1%}" if tm else "—",
            help=f"IC 95 % (Wilson): {lo:.1%} – {hi:.1%}" if lo is not None else None, border=True)
k[1].metric("Macro-F1", f"{tm['macro_f1']:.3f}" if tm else "—", border=True)
ece = (report or {}).get("calibration", {}).get("ece")
k[2].metric("ECE", f"{ece:.3f}" if ece is not None else "—",
            help="Error de calibración: diferencia media entre confianza y acierto (0 = probabilidades perfectamente "
                 "calibradas).", border=True)
k[3].metric("Umbral OOD", f"{meta['ood_threshold']:.1f}",
            help=f"Cuantil {meta['ood_quantile']:.0%} del score de Mahalanobis en imágenes del dominio (fuera de fold).",
            border=True)
k[4].metric("Referencias", meta["n_references"], help="Imágenes de entrenamiento usadas para buscar similares.",
            border=True)
if lo is not None:
    st.caption(
        f"Test retenido de **{tm['n']} imágenes** nunca usadas en el entrenamiento · IC 95 % de la exactitud: "
        f"**{lo:.1%} – {hi:.1%}**. Con muestras pequeñas, el intervalo es más informativo que el valor puntual."
    )

tab_perf, tab_exp, tab_card = st.tabs(["Rendimiento en test", "Robustez y experimentos", "Ficha técnica"])

# ─── Rendimiento ─────────────────────────────────────────────────────────────
with tab_perf:
    if not report:
        st.info(f"No se encontró `{cfg.reports_dir}/test_metrics.json`. Reentrena el modelo para generarlo.",
                icon=":material/info:")
    else:
        c1, c2 = st.columns([1.05, 1], gap="large")
        with c1:
            section("Matriz de confusión")
            fig = plot_confusion_matrix(report["confusion_matrix"], report["labels"], title="",
                                        xlabel="Predicción", ylabel="Clase real", colorbar=False, figsize=(5.4, 4.4))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with c2:
            section("Métricas por clase")
            per = pd.DataFrame({c: report["per_class"][c] for c in report["labels"]}).T
            per.columns = ["Precisión", "Exhaustividad", "F1", "Imágenes"]
            st.dataframe(
                per.style.format({"Precisión": "{:.3f}", "Exhaustividad": "{:.3f}", "F1": "{:.3f}", "Imágenes": "{:.0f}"}),
                use_container_width=True,
            )
            cal = report.get("calibration", {})
            section("Fiabilidad de las salidas")
            st.markdown(
                f"- Confianza media: **{cal.get('mean_confidence', float('nan')):.1%}** · log-loss "
                f"**{cal.get('log_loss', float('nan')):.3f}** · Brier **{cal.get('brier', float('nan')):.4f}**\n"
                f"- Imágenes de test marcadas como fuera de distribución: "
                f"**{report.get('test_flagged_ood_rate', 0):.1%}** (falsas alarmas; objetivo ≈ "
                f"{1 - meta['ood_quantile']:.0%})"
            )
        pred_csv = Path(cfg.reports_dir) / "test_predictions.csv"
        if pred_csv.exists():
            review, col_cfg = review_table(pd.read_csv(pred_csv))
            section(f"Casos a revisar en test ({len(review)})")
            if review.empty:
                st.success("Ningún error ni alerta en el conjunto de test.", icon=":material/check_circle:")
            else:
                n_err = int(review["Tipo"].str.startswith("✗").sum())
                st.caption(f"{n_err} errores de clasificación · {len(review) - n_err} alertas OOD sobre imágenes "
                           "bien clasificadas (falsas alarmas del detector).")
                st.dataframe(review, hide_index=True, use_container_width=True, column_config=col_cfg)

# ─── Experimentos ────────────────────────────────────────────────────────────
with tab_exp:
    exp_dir = Path("reports/experiments")
    res = read_json(exp_dir / "results.json")
    if not res or res.get("protocol", {}).get("dataset") != meta["data"]["dataset"]:
        st.info("No hay experimentos para este dataset. Ejecútalos con "
                "`wst4ml experiment --config <config> --output reports/experiments`.", icon=":material/science:")
    else:
        st.caption(
            "Estudio reproducible sobre `configs/kyberge.toml`: **v1** = diseño original (1-NN coseno, sin normalizar), "
            "**v2** = configuración actual. Selección de modelo con validación cruzada solo sobre train."
        )
        ho, ood = res["held_out_test"], res["ood"]
        rob = res["robustness"]
        v1n, v2n = [k for k in rob if "v1" in k][0], [k for k in rob if "v2" in k][0]
        summary = pd.DataFrame(
            {
                "Indicador": ["Exactitud en test", "ECE (calibración)", "AUROC detección OOD",
                              "Exactitud con brillo ×0.7", "Exactitud con desenfoque σ=1.5"],
                "v1 original": [ho["v1"]["accuracy"], ho["v1"]["calibration"]["ece"], ood["cosine_nn_v1"]["auroc"],
                                rob[v1n]["brightness ×0.7"]["accuracy"], rob[v1n]["gaussian blur σ=1.5"]["accuracy"]],
                "v2 actual": [ho["v2"]["accuracy"], ho["v2"]["calibration"]["ece"], ood["mahalanobis_v2"]["auroc"],
                              rob[v2n]["brightness ×0.7"]["accuracy"], rob[v2n]["gaussian blur σ=1.5"]["accuracy"]],
            }
        )
        st.dataframe(summary.style.format({"v1 original": "{:.3f}", "v2 actual": "{:.3f}"}), hide_index=True,
                     use_container_width=True)
        figs = {
            "Clasificadores (CV)": ("model_comparison.png",
                                    "Exactitud media e IC 95 % en validación cruzada; azul = v2, naranja = v1."),
            "Robustez": ("robustness.png", "Exactitud en test bajo perturbaciones controladas de las imágenes."),
            "Imágenes ajenas (OOD)": ("ood_distances.png",
                                      "Separación entre imágenes del dominio y de un dataset no visto (KTH-TIPS)."),
            "Curva de aprendizaje": ("learning_curve.png", "Exactitud en CV según el número de imágenes por clase."),
            "Hiperparámetros J, L": ("scattering_configs.png", "Efecto de las escalas y orientaciones del scattering."),
        }
        choice = st.segmented_control("Figura", list(figs), default=list(figs)[0], key="exp_fig") or list(figs)[0]
        fname, note = figs[choice]
        if (exp_dir / fname).exists():
            _, mid, _ = st.columns([0.08, 1, 0.08])
            mid.image(str(exp_dir / fname), use_container_width=True)
            mid.caption(note + " Figuras generadas por `wst4ml experiment` (etiquetas en inglés).")
        st.caption("Detalle completo en `docs/AUDIT.md` y `reports/experiments/results.json`.")

# ─── Ficha técnica ───────────────────────────────────────────────────────────
with tab_card:
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        section("Pipeline")
        card = pd.DataFrame(
            [
                ("Preprocesado", f"gris · {cfg.data.image_size}×{cfg.data.image_size} · [0,1] · normalización "
                                 f"{cfg.data.normalize} · aumento {cfg.data.augment}"),
                ("Scattering 2D", f"J={cfg.scattering.J}, L={cfg.scattering.L}, orden {cfg.scattering.max_order} → "
                                  f"{meta['n_scattering_features']} coeficientes"),
                ("Proyección", f"StandardScaler + PCA {meta['n_components']} comp. "
                               f"({meta['explained_variance']:.1%} de varianza)"),
                ("Clasificador", "regresión logística (C=" + str(meta["C"]) + ")" if meta["head"] == "logreg"
                 else f"{meta['k']}-NN coseno"),
                ("Detector OOD", f"Mahalanobis en PCA · umbral {meta['ood_threshold']:.2f}"),
                ("Split", f"test {cfg.data.test_size:.0%} estratificado · semilla {cfg.data.seed}"),
            ],
            columns=["Etapa", "Detalle"],
        )
        st.dataframe(card, hide_index=True, use_container_width=True)
        section("Clases e imágenes de referencia")
        counts = pd.Series(model.labels_).value_counts().sort_index().rename_axis("Clase").reset_index(name="Imágenes")
        st.dataframe(counts, hide_index=True, use_container_width=True)
    with c2:
        section("Entorno de entrenamiento")
        env = meta.get("environment", {})
        st.dataframe(pd.DataFrame(env.items(), columns=["Paquete", "Versión"]), hide_index=True,
                     use_container_width=True)
        section("Reproducibilidad")
        st.markdown(f"Datos: `{meta['data']['zip_path']}`  \nSHA-256: `{meta['data']['zip_sha256'][:16]}…`")
        toml_text = config_to_toml(meta["config"])
        with st.expander("Configuración (TOML)"):
            st.code(toml_text, language="toml")
        d1, d2 = st.columns(2)
        d1.download_button("config.toml", toml_text.encode(), "config.toml", "text/plain",
                           icon=":material/download:", use_container_width=True)
        d2.download_button("metadata.json", json.dumps(meta, indent=2, ensure_ascii=False).encode(), "metadata.json",
                           "application/json", icon=":material/download:", use_container_width=True)
        st.caption("Reentrenar desde la CLI: `wst4ml train --config config.toml`")
