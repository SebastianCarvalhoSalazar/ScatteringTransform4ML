# ScatteringTransform4ML

Clasificación de texturas con **Wavelet Scattering Transform 2D** (kymatio) + **PCA** + una cabeza lineal,
con recuperación de imágenes similares y detección de entradas fuera de distribución.
El repositorio incluye un paquete Python instalable (`wst4ml`), una CLI, dos apps Streamlit
(inferencia y entrenamiento), una suite de experimentos reproducible, pruebas automatizadas,
CI y una imagen Docker.

> 📋 **Auditoría técnica completa** (diagnóstico inicial, hallazgos con evidencia, experimentos, mejoras
> y roadmap): [`docs/AUDIT.md`](docs/AUDIT.md) · **Arquitectura y diagramas**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

![Interfaz: clasificar imágenes](docs/assets/ui_predict_summary.png)

> 🖥️ Interfaz: [`docs/FRONTEND_AUDIT.md`](docs/FRONTEND_AUDIT.md) documenta la auditoría UX/UI y el rediseño de la app.

<!-- RESULTS-START -->
### Resultados (verificados, `reports/experiments/results.json`)

| Dataset `kyberge` (5 clases, 320 train / 80 test) | v1 original (1-NN coseno) | **v2 actual** |
|---|---|---|
| Exactitud en test retenido (IC 95 % Wilson) | 0.938 [0.862, 0.973] | **1.000 [0.954, 1.000]** |
| Exactitud en CV 5×5 sobre train | 0.936 ± 0.031 | **1.000 ± 0.000** |
| Calibración en test (ECE · log-loss) | 0.063 · 2.159 | **0.002 · 0.002** |
| Detección de texturas ajenas (AUROC, KTH-TIPS) | 0.529 | **0.994** |
| Exactitud con brillo ×0.7 / contraste ×0.5 | 0.20 / 0.20 | **1.00 / 1.00** |
| Exactitud con desenfoque σ=1.5 / ruido σ=0.05 | 0.20 / 0.85 | 0.43 / 0.83 ⚠️ |

| Comparación de cabezas (CV) | Curva de aprendizaje | Robustez |
|---|---|---|
| ![](reports/experiments/model_comparison.png) | ![](reports/experiments/learning_curve.png) | ![](reports/experiments/robustness.png) |
<!-- RESULTS-END -->

---

## Índice

1. [Qué hace y cómo funciona](#1-qué-hace-y-cómo-funciona)
2. [Instalación](#2-instalación)
3. [Uso end-to-end](#3-uso-end-to-end)
4. [La aplicación web](#4-la-aplicación-web)
5. [Estructura del repositorio](#5-estructura-del-repositorio)
6. [Configuración](#6-configuración)
7. [Artefactos del modelo](#7-artefactos-del-modelo)
8. [Pruebas, calidad y CI](#8-pruebas-calidad-y-ci)
9. [Docker](#9-docker)
10. [Datos](#10-datos)
11. [Limitaciones conocidas](#11-limitaciones-conocidas)
12. [Referencias](#12-referencias)

---

## 1. Qué hace y cómo funciona

```mermaid
flowchart LR
    A[Imagen<br/>JPG/PNG/BMP/TIFF] --> B[Escala de grises<br/>resize 200×200 · [0,1]]
    B --> C[Normalización por imagen<br/>media 0 · varianza 1]
    C --> D[Scattering 2D<br/>J=6 · L=6 · orden 2<br/>5193 coeficientes]
    D --> E[StandardScaler + PCA 200<br/>92.5 % de varianza]
    E --> F[Regresión logística<br/>etiqueta + probabilidades]
    E --> G[k vecinos coseno<br/>imágenes de referencia similares]
    E --> H[Distancia de Mahalanobis<br/>alerta fuera de distribución]
```

1. **Preprocesado** (`preprocessing.py`): la imagen se decodifica en memoria, se pasa a escala de grises,
   se redimensiona a 200×200 y se escala a [0, 1]. Luego se normaliza **por imagen** (media 0, varianza 1),
   lo que hace al modelo invariante a cambios globales de brillo y contraste.
2. **Scattering 2D** (`features.py`): cascada de convoluciones wavelet de Morlet + módulo + promediado
   (J = 6 escalas, L = 6 orientaciones, orden 2) → 577 canales × 3×3 = **5193 coeficientes**, estables
   ante pequeñas deformaciones y traslaciones locales. No tiene parámetros entrenables.
3. **Proyección** (`model.py`): `StandardScaler` + `PCA(200)` con SVD exacto (determinista).
4. **Tres salidas por imagen**:
   - **etiqueta y probabilidades**: regresión logística multinomial (cabeza `logreg`, por defecto);
     la regla original **1-NN coseno** sigue disponible (`head = "knn"`);
   - **referencias más similares**: vecinos por distancia coseno en el espacio PCA, con miniaturas
     guardadas en el propio modelo (explicación por casos, como en la app original);
   - **alerta OOD**: distancia de Mahalanobis en el espacio PCA comparada con un umbral calibrado
     (cuantil 95 % de puntuaciones *fuera de fold* de imágenes del dominio).

> ¿Por qué no basta la probabilidad? Una imagen de pana (dataset KTH-TIPS, nunca vista) recibe
> "Pearlsugar" con **100 %** de probabilidad; el detector OOD la marca correctamente como fuera de
> distribución. Ver captura en [§4](#4-la-aplicación-web) y el análisis en [`docs/AUDIT.md`](docs/AUDIT.md).

## 2. Instalación

Requisitos: Python ≥ 3.11 (verificado con 3.13), ~1.5 GB de disco para dependencias.

```bash
git clone <url-del-repo> && cd ScatteringTransform4ML
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install --no-deps -e .     # runtime (versiones fijadas)
pip install -r requirements-dev.txt                              # opcional: pytest, ruff
```

`requirements.txt` fija las versiones del proyecto original (kymatio 0.3.0, numpy 2.2.3,
scikit-learn 1.6.1, streamlit 1.42.2, …); `pyproject.toml` declara rangos compatibles.
Equivalente con Make: `make install` / `make dev`.

## 3. Uso end-to-end

Todos los comandos se ejecutan **desde la raíz del repositorio** (las rutas de `configs/*.toml` son relativas a ella).

```bash
# 0) Ver qué hay en el ZIP de datos
wst4ml datasets
# {"kth_tips": ["aluminium_foil", "corduroy", "cracker", "linen", "sponge"],
#  "kyberge":  ["Lentils", "Oatmeal", "Pearlsugar", "Rice", "Sesameseeds"]}

# 1) Entrenar (split estratificado 80/20 con semilla 42) → models/kyberge + reports/kyberge
wst4ml train --config configs/kyberge.toml --n-jobs 4
#  - la 1.ª vez calcula los coeficientes scattering (~1-2 min con 4 núcleos) y los cachea en data/processed/
#  - escribe model.npz, metadata.json y split.csv; métricas de test, predicciones y matriz de confusión

# 2) Re-evaluar un modelo guardado sobre su split de test (recalcula features desde el ZIP)
wst4ml evaluate --model models/kyberge

# 3) Predecir imágenes (una línea JSON por imagen; código de salida 1 si alguna falla)
wst4ml predict --model models/kyberge foto1.jpg foto2.png
# {"image": "foto1.jpg", "label": "Rice", "probability": 0.9582, "probabilities": {...},
#  "is_out_of_distribution": false, "ood_score": 11.49, "nearest_distance": 0.483,
#  "neighbours": [{"label": "Rice", "reference": "kyberge/Rice/....jpg", "distance": 0.483}, ...]}

# 4) Reproducir todos los experimentos de la auditoría → reports/experiments (~25-40 min, 4 núcleos)
wst4ml experiment --config configs/kyberge.toml --output reports/experiments --n-jobs 4

# 5) Apps
streamlit run apps/app.py              # UI multipágina: clasificar · modelo y evaluación · entrenar
```

Uso como librería:

```python
from wst4ml.pipeline import Predictor

predictor = Predictor("models/kyberge")              # verifica el SHA-256 del artefacto
preds, images, feats = predictor.predict(["foto.jpg"])
p = preds[0]
print(p.label, p.probability, p.is_out_of_distribution, [n.label for n in p.neighbours])
```

Para reproducir el **modelo original (v1)** — 1-NN coseno sobre intensidades sin normalizar, cuyas
predicciones coinciden al 100 % con el código original (ver auditoría):
`wst4ml train --config configs/kyberge_v1_original.toml`.

## 4. La aplicación web

Una sola app Streamlit multipágina: `streamlit run apps/app.py` → <http://localhost:8501>.
La barra lateral contiene la navegación y el **modelo activo**, compartido por todas las páginas
(cualquier carpeta de `models/` con `metadata.json`). `apps/predict_app.py` y `apps/train_app.py`
siguen funcionando como entradas que abren la app en la página correspondiente.

### Clasificar imágenes (`/`)

1. Elige el **origen**: *Ejemplos de test* (imágenes nunca vistas en el entrenamiento, con su etiqueta
   real) o *Mis imágenes* (subida múltiple de JPG/PNG/BMP/TIFF).
2. Lee el **resumen**: imágenes analizadas, cuántas **requieren revisión** (fuera de distribución),
   confianza media de las fiables y aciertos (si hay etiqueta real), más una alerta global.
3. Usa las pestañas:
   - **Resumen**: tabla de decisión (miniatura, predicción, probabilidad, estado, score OOD, referencia
     más parecida), con las imágenes que requieren revisión primero y descarga en CSV.
   - **Detalle por imagen**: predicción, estado *Fiable*/*Revisar*, top-3 de probabilidades y las
     referencias de entrenamiento más parecidas.
   - **Espacio de características**: mapa PCA de las referencias con las imágenes analizadas (★).
   - **Historial** de la sesión (descargable).

| Resumen de un lote | Imagen ajena detectada (detalle) |
|---|---|
| ![resumen](docs/assets/ui_predict_summary.png) | ![ood](docs/assets/ui_predict_ood_detail.png) |

### Modelo y evaluación (`/modelo`)

Estado del modelo activo: integridad verificada (SHA-256), KPIs (exactitud en test con IC 95 %,
macro-F1, calibración ECE, umbral OOD, imágenes de referencia) y tres pestañas: **Rendimiento en
test** (matriz de confusión, métricas por clase, fiabilidad y casos a revisar), **Robustez y
experimentos** (tabla v1 frente a v2 y figuras de la auditoría) y **Ficha técnica** (pipeline, clases,
entorno, descarga de `config.toml` y `metadata.json`).

| Rendimiento | Robustez y experimentos |
|---|---|
| ![modelo](docs/assets/ui_model.png) | ![experimentos](docs/assets/ui_model_experiments.png) |

### Entrenar modelo (`/entrenar`)

Configuración en cuatro bloques (**Datos** · **Representación** · **Clasificador** · **Salida**) con
validación en línea y tiempo estimado (inmediato si los coeficientes scattering ya están en caché).
Tras entrenar, los resultados permanecen en pantalla: KPIs, matriz de confusión, métricas por clase,
errores y alertas, predicciones y la configuración TOML para reproducirlo desde la CLI. El botón
**Usar este modelo** lo activa y abre la página de clasificación. No sobrescribe un modelo existente
salvo que se marque explícitamente.

| Resultados del entrenamiento | Móvil (390 px) |
|---|---|
| ![train](docs/assets/ui_train_results.png) | ![móvil](docs/assets/ui_mobile_predict.png) |

Las capturas se regeneran con `make screenshots` (Playwright; la app debe estar en marcha en `:8501`),
que además recorre los flujos principales como verificación visual end-to-end.

## 5. Estructura del repositorio

```text
├── src/wst4ml/           paquete: config, preprocessing, data, features, model, evaluation,
│                         pipeline, experiments, ui, cli
├── apps/                 app.py (UI multipágina) · views/ (páginas) · predict_app.py · train_app.py
├── .streamlit/           config.toml (tema y opciones del servidor)
├── configs/              kyberge.toml (v2, por defecto) · kyberge_v1_original.toml · kth_tips.toml
├── data/raw/             imagedatabase.zip (datos versionados) — data/processed/ es caché (git-ignored)
├── models/kyberge/       artefacto entrenado: model.npz · metadata.json · split.csv
├── reports/kyberge/      métricas de test, predicciones, matriz de confusión del modelo publicado
├── reports/experiments/  results.json + figuras de la auditoría
├── notebooks/            01 audio 1D (MFCC vs Scattering1D) · 02 texturas 2D · 03 digits (históricos)
├── tests/                pruebas unitarias (datos sintéticos) e integración (marcadas `slow`)
├── scripts/              capture_screenshots.py
├── docs/                 AUDIT.md · ARCHITECTURE.md · FRONTEND_AUDIT.md · assets/
├── Dockerfile · Makefile · .github/workflows/ci.yml
└── pyproject.toml · requirements.txt · requirements-dev.txt
```

Detalle de responsabilidades y diagramas de componentes / flujo de datos en [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 6. Configuración

Los experimentos se describen en TOML y se validan al cargar (claves desconocidas o valores fuera de
rango producen error). `configs/kyberge.toml`:

| Sección | Clave | Valor | Significado |
|---|---|---|---|
| raíz | `output_dir`, `reports_dir`, `cache_dir` | `models/kyberge`, … | salidas |
| `[data]` | `dataset`, `classes` | `kyberge`, 5 clases | carpeta y clases dentro del ZIP |
| | `image_size`, `test_size`, `seed` | 200, 0.2, 42 | preprocesado y split |
| | `normalize` | `per_image` | `none` reproduce el original |
| | `augment` | `none` | `dihedral`: 7 vistas rotadas/espejadas extra por imagen de entrenamiento |
| `[scattering]` | `J`, `L`, `max_order` | 6, 6, 2 | igual que el original |
| `[model]` | `head` | `logreg` | `knn` = regla original 1-NN coseno |
| | `n_components`, `C`, `k` | 200, 1.0, 1 | PCA, regularización logística, vecinos |
| | `ood_quantile`, `calibration_folds` | 0.95, 5 | calibración del umbral OOD |

## 7. Artefactos del modelo

`models/<nombre>/`:

- `model.npz` — solo arrays NumPy (medias/escalas, componentes PCA en float32, coeficientes de la
  cabeza, embeddings y etiquetas de referencia, miniaturas 96×96, puntuaciones de calibración).
  Se carga con `allow_pickle=False`: **no ejecuta código** y no depende de la versión de scikit-learn.
- `metadata.json` — formato, fecha, **SHA-256 de `model.npz`** (se verifica al cargar), configuración
  completa, SHA-256 del ZIP de datos, métricas de test, umbral OOD y versiones de Python/NumPy/sklearn.
- `split.csv` — asignación train/test de cada imagen (trazabilidad y re-evaluación exacta).

## 8. Pruebas, calidad y CI

```bash
pytest -m "not slow"     # 24 pruebas unitarias con datos sintéticos (~3 s)
pytest                   # 30 en total: + integración (modelo publicado, dataset real, interfaz Streamlit)
ruff check src tests apps
```

Las pruebas cubren, entre otras cosas: el contrato de preprocesado, el índice y el split
(determinismo, estratificación, disjunción), la equivalencia de la cabeza `knn` con el bucle original
de `scipy.spatial.distance.cosine`, la equivalencia de la proyección y de la cabeza logística con
scikit-learn (multiclase y binaria), el umbral OOD fuera de fold, la integridad de artefactos
(detección de manipulación), la regresión del bug de etiquetas del `classification_report`, el
entrenamiento end-to-end, la CLI y las dos apps (incluido entrenar desde la app).
El workflow `.github/workflows/ci.yml` ejecuta lint + pruebas en Python 3.11 y 3.13.

## 9. Docker

```bash
docker build -t wst4ml-app .
docker run --rm -p 8501:8501 wst4ml-app          # http://localhost:8501
docker run --rm wst4ml-app wst4ml predict --model models/kyberge <ruta-en-el-contenedor>
```

Imagen `python:3.13-slim`, usuario no-root, healthcheck en `/_stcore/health`. Incluye el modelo y el
ZIP (para el interruptor de ejemplos y para reentrenar).

## 10. Datos

`data/raw/imagedatabase.zip` (42.6 MB, 815 imágenes) contiene dos carpetas:

| Carpeta | Clases | Imágenes | Formato observado | Procedencia |
|---|---|---|---|---|
| `kyberge/` | Lentils, Oatmeal, Pearlsugar, Rice, Sesameseeds | 5 × 80 | JPG gris 331×331 | Los nombres coinciden con clases del *Kylberg Texture Dataset* (G. Kylberg, Universidad de Uppsala, 2011), cuyos parches oficiales son PNG de 576×576; por tanto, esta es una **versión derivada** cuya preparación no está documentada en el repositorio. |
| `kth_tips/` | aluminium_foil, corduroy, cracker, linen, sponge | 5 × 81 | PNG gris, 200×200 (378) y algo menores (27) | Nombres de archivo y clases coinciden con la base *KTH-TIPS* (KTH, CVAP). |

Antes de un uso comercial, revisa las condiciones de cada base en sus páginas oficiales (enlaces en §12).
El notebook `01` usa un dataset externo de sonidos respiratorios que **no está en el repositorio** y cuya
URL de descarga devuelve hoy *403 Forbidden* (ver auditoría).

## 11. Limitaciones conocidas

- **Dataset pequeño y fácil** (400 imágenes, 5 clases): exactitud de 1.000 en test con n = 80 tiene un
  IC 95 % de Wilson de [0.954, 1.000]; no extrapolar a condiciones reales sin datos nuevos.
- **Desenfoque y zoom** siguen degradando el rendimiento (ver tabla de robustez en la auditoría).
- El detector OOD se validó contra **un único** dataset ajeno (KTH-TIPS); otros tipos de entradas
  inesperadas pueden no detectarse.
- La inferencia es **CPU** (~0.13–0.17 s por imagen) y el primer uso construye el banco de filtros
  (~14 s); la app lo hace una vez por proceso.
- Los notebooks son material histórico: no se ejecutan en CI y el `01` no es reproducible sin su dataset.

Roadmap priorizado en [`docs/AUDIT.md`](docs/AUDIT.md#9-roadmap-priorizado).

## 12. Referencias

- M. Andreux *et al.*, "Kymatio: Scattering Transforms in Python", *JMLR* 21(60):1–6, 2020 — <https://jmlr.org/papers/v21/19-047.html>
- G. Kylberg, *The Kylberg Texture Dataset v. 1.0*, Report 35, Uppsala University, septiembre de 2011 — <https://user.it.uu.se/~gusky180/texture/> (documentación: <https://user.it.uu.se/~gusky180/texture/KylbergTextureDocumentation-1.0.pdf>)
- KTH-TIPS / KTH-TIPS2 (KTH, CVAP) — <https://www.csc.kth.se/cvap/databases/kth-tips/index.html>

Licencia: MIT (ver `LICENSE`). Autor: Sebastian Carvalho Salazar.
