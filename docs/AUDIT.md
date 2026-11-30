# Auditoría técnica y evolución de ScatteringTransform4ML

*Fecha: 2026-11-29 · estado auditado: commit `dbf7ca7` · rama de trabajo: `claude/loving-maxwell-sihazl`*

Todas las cifras de este documento salen de ejecuciones reales en este repositorio (Python 3.13,
4 núcleos CPU, versiones fijadas en `requirements.txt`). Los números de los experimentos están en
[`reports/experiments/results.json`](../reports/experiments/results.json) y se regeneran con
`wst4ml experiment --config configs/kyberge.toml --output reports/experiments --n-jobs 4` (39 min).

---

## 0. Resumen ejecutivo

| | Inicial (v1) | Final (v2) |
|---|---|---|
| Exactitud en test (80 imágenes no vistas) | 0.938 · IC95 % [0.862, 0.973] | **1.000** · IC95 % [0.954, 1.000] |
| Exactitud en CV (5×5 folds, solo train) | 0.936 ± 0.031 | **1.000 ± 0.000** |
| Probabilidades calibradas (ECE en test) | no (votos 0/1; log-loss 2.16) | **sí** (ECE 0.002; log-loss 0.002) |
| Detección de entradas ajenas (AUROC vs KTH-TIPS) | 0.529 (azar) | **0.994** (detecta 98.0 %) |
| Brillo ×0.7 / contraste ×0.5 | 0.20 / 0.20 | **1.00 / 1.00** |
| Reproducibilidad | split sin semilla + PCA aleatorizado sin semilla | determinista (verificado por prueba) |
| Métricas por clase | **mal etiquetadas** | correctas (prueba de regresión) |
| App de inferencia en un clon limpio | imagen similar apuntaba a rutas Windows inexistentes | miniaturas embebidas en el modelo |
| Pruebas / CI / empaquetado | ninguno | 30 pruebas · CI · paquete · Docker validado |

Hallazgos críticos corregidos: métricas por clase atribuidas a la clase equivocada (H1), pipeline no
reproducible (H2, H3), la app de inferencia dependía de archivos no versionados (H4) y el notebook de
audio presenta fuga de datos entre train y test (H5, documentado; no reproducible por falta del dataset).

---

## 1. Alcance y método

1. **Exploración** de todo el árbol: código, artefactos, notebooks (celdas y salidas), datos y dependencias.
2. **Reproducción** del estado inicial: instalación de `Scattering2D/requirements.txt` en un venv
   limpio (instaló sin errores en Python 3.13), carga de los pickles publicados y ejecución de `main.py`
   original en una copia aislada (102 s, exit 0).
3. **Verificación de cada sospecha** con una ejecución dirigida (ver evidencias por hallazgo).
4. **Refactorización incremental** con prueba de equivalencia numérica frente al código original.
5. **Experimentos** de selección de modelo (CV solo sobre train), robustez, OOD, curva de aprendizaje,
   duplicados y latencia; el split de test solo lo usan los modelos finales.
6. **Validación final**: 28 pruebas, lint, apps ejecutadas y capturadas con Playwright, imagen Docker
   construida y probada.

---

## 2. Estado inicial: inventario de funcionalidades

| Componente | Estado | Evidencia |
|---|---|---|
| `Scattering2D/main.py` (entrenar + evaluar por consola) | ✅ Funciona, ⚠️ no reproducible, ⚠️ reporte mal etiquetado | ejecución: accuracy 0.89 en esa corrida; H1–H3 |
| `Scattering2D/train_app.py` | ⚠️ Funciona con los mismos defectos; sobrescribe `model/` que usa la app de inferencia | lectura de código (`joblib.dump("./model/...")`) |
| `Scattering2D/predict_app.py` | ⚠️ Predice, pero la "imagen similar" depende de `processed_data/` (git-ignored) con rutas Windows | `train_features.csv`: `processed_data\train\Sesameseeds\73.jpg` |
| `model/{scaler,pca}.pkl` | ✅ Cargan con sklearn 1.6.1 (5193 → 200 comp., 92.3 % var.) | carga directa |
| `Labs/WaveletScatteringTransform2D.ipynb` | 🧪 Experimental (Colab, rutas `/content/…`, imports sin uso `psycopg2`, `sqlalchemy`) | celdas; mismo bug H1 en `evaluate_classification` |
| `Scattering1D/…ipynb` (MFCC vs Scattering1D) | 🧪 Experimental, ❌ no reproducible, ⚠️ fuga de datos | URL de datos → HTTP 403; H5 |
| `Examples/digits.ipynb` | 🧪 Ejemplo didáctico correcto (split sin barajar, sin fuga evidente) | celdas |
| Pruebas, CI, empaquetado, configuración, logging | ❌ Inexistentes | árbol del repo |

---

## 3. Hallazgos (con evidencia)

Severidad: **C** crítico · **A** alto · **M** medio · **B** bajo.

| ID | Sev. | Hallazgo | Evidencia | Resolución |
|---|---|---|---|---|
| H1 | C | `classification_report(..., target_names=df["label"].unique())`: el orden de aparición no coincide con el orden **ordenado** que usa sklearn, así que cada fila de métricas se atribuye a otra clase (en `main.py`, `train_app.py` y el notebook 2D). | Recalculado desde el log de `main.py` original: el reporte mostraba *Rice* recall 0.56 y *Lentils* 1.00; los valores reales son **Oatmeal** 0.56 y **Sesameseeds** 1.00. | `evaluation.classification_metrics` usa `labels=sorted(...)`; prueba `test_metrics_use_sorted_labels`. |
| H2 | A | Split train/test con `random.shuffle` **sin semilla** → resultados distintos en cada ejecución. | `utils.py`; la accuracy de `main.py` cambia entre corridas (0.89 observado frente a 0.9375 con otro split). | `split_index` estratificado con `random_state`; `split.csv` guardado con el modelo. |
| H3 | A | `PCA(n_components=200)` con 320×5193 hace que sklearn elija **SVD aleatorizado sin semilla** → las componentes finales cambian entre ajustes. | `pca._fit_svd_solver == "randomized"`; dos ajustes: diferencia máx. 5.29 en la última componente (1.8·10⁻⁹ en la primera). | `PCA(svd_solver="full")`. |
| H4 | A | La app de inferencia mostraba la "imagen similar" desde rutas `processed_data\train\...` (separador Windows, carpeta no versionada): en un clon limpio esa ruta no existe. | contenido de `train_features.csv` y `.gitignore` (`**/processed_data/`). | Miniaturas 96×96 embebidas en `model.npz`; referencias como miembros del ZIP. |
| H5 | A | Notebook 1D: los audios se trocean en segmentos de 2 s y `train_test_split` se hace **por segmento**, así que segmentos del mismo archivo/paciente (`id`) caen en train y en test. El 95.04 % reportado no estima generalización a pacientes nuevos. | código de `main()` del notebook (`train_test_split(mfcc_df.index, ..., stratify=...)` tras segmentar). | Documentado. Requiere `GroupKFold` por paciente; no ejecutable (dataset no disponible, §8). |
| H6 | M | Artefactos `joblib`/pickle: ejecutan código al cargarse y dependen de la versión de sklearn. | `joblib.load` en `model.py`. | `.npz` con `allow_pickle=False` + manifiesto JSON con SHA-256 verificado al cargar. |
| H7 | M | Re-codificación JPEG intermedia (`cv2.imwrite` a `processed_data/`) antes de entrenar: un paso con pérdida que no existe en inferencia. | `utils.extract_and_process_images`. | Lectura directa del ZIP en memoria. |
| H8 | M | `img.astype(...)` se ejecuta **antes** de comprobar `img is None` → `AttributeError` en vez de omitir la imagen. | `ImageClassifier.fit`. | `ImageDecodeError` explícito; prueba `test_decode_rejects_garbage`. |
| H9 | M | Rutas relativas al directorio de trabajo (`./model`, `imagedatabase.zip`) y efectos secundarios en disco (`extracted_images/`, `processed_data/`). | código. | Configuración TOML; las apps fijan la raíz del proyecto; sin escrituras salvo salidas declaradas. |
| H10 | M | Búsqueda 1-NN con bucle `iterrows()` + `scipy.cosine` (≈50 ms extra por imagen con 320 referencias). | medido: 219 ms/img (original) frente a 0.7 ms de cabeza+recuperación+OOD en v2 (+163 ms de scattering). | Producto matricial vectorizado. |
| H11 | M | Construir el banco de filtros de kymatio cuesta ~14 s; en la ruta paralela nueva se reconstruía por fragmento. | medido: 18.5 s → 5.0 s en la segunda llamada tras la corrección. | `features.get_extractor` con `lru_cache` por proceso; la app lo cachea con `st.cache_resource`. |
| H12 | B | `requirements.txt` era un `pip freeze` (incluía GitPython, pydeck, …) y usaba `opencv-python` con GUI. | archivo. | `pyproject.toml` con rangos + `requirements.txt` con pins directos verificados; `opencv-python-headless`. |
| H13 | B | Notebook 2D de 26 MB (salidas embebidas); la carpeta de datos se llama `kyberge` (los nombres de clase coinciden con el *Kylberg Texture Dataset*). | tamaño del archivo; README §10. | Notebooks movidos sin modificar (se preserva la evidencia histórica); procedencia documentada. |

---

## 4. Validación de equivalencia con el código original

Antes de cambiar el modelo, se verificó que el nuevo paquete **reproduce** el comportamiento original.
Se ejecutaron las clases originales `FeatureExtractor` + `ImageClassifier` (copiadas sin cambios de
`dbf7ca7`) sobre el mismo split (`models/kyberge/split.csv`, imágenes sin re-codificar):

| Comparación (80 imágenes de test) | PCA original (aleatorizado) | PCA exacto en ambos |
|---|---|---|
| Acuerdo de etiquetas | 97.5 % | **100 %** |
| Acuerdo del vecino más cercano | 90.0 % | **100 %** |
| Máx. diferencia de distancia coseno | 1.4·10⁻² | **5.3·10⁻⁷** |

La única fuente de discrepancia era el SVD aleatorizado sin semilla (H3). `configs/kyberge_v1_original.toml`
(`head="knn"`, `normalize="none"`) reproduce el modelo original; la prueba
`test_knn_head_reproduces_original_loop` fija esa equivalencia frente al bucle con `scipy.spatial.distance.cosine`.

---

## 5. Experimentos

Protocolo: 400 imágenes `kyberge` (5 clases × 80) → split estratificado 320/80 (semilla 42).
Selección de modelo con `RepeatedStratifiedKFold(5, 5)` **solo sobre las 320 de train**; StandardScaler
y PCA se ajustan dentro de cada fold (Pipeline). El test se usa una vez, con los modelos finales.

### 5.1 Comparación de cabezas (CV en train)

![model comparison](../reports/experiments/model_comparison.png)

| Modelo (features normalizadas por imagen) | Accuracy CV | log-loss |
|---|---|---|
| **PCA200 + regresión logística (v2)** | **1.000 ± 0.000** | 0.0047 |
| sin PCA + RBF SVM (C=10) | 0.998 ± 0.006 | – |
| sin PCA + regresión logística | 0.997 ± 0.006 | 0.0180 |
| sin PCA + SVM lineal (C=0.01) | 0.994 ± 0.011 | – |
| PCA200 + 1-NN coseno (v1) | 0.929 ± 0.028 | – |
| log-scattering + PCA200 + 1-NN coseno | 0.926 ± 0.026 | – |
| sin PCA + 1-NN coseno | 0.926 ± 0.030 | – |
| PCA200 + 3-NN coseno | 0.922 ± 0.027 | – |
| PCA200 + 5-NN coseno | 0.921 ± 0.034 | – |
| PCA200 + 1-NN euclídea | 0.904 ± 0.031 | – |

Conclusión: la representación scattering es casi linealmente separable para estas clases; el cuello de
botella era la regla 1-NN. Los IC no se solapan.

### 5.2 Normalización por imagen (CV en train)

| Features | v2 (logística) | v1 (1-NN coseno) |
|---|---|---|
| intensidades crudas | 1.000 (log-loss 0.0043) | 0.936 ± 0.031 |
| normalización por imagen | 1.000 (log-loss 0.0047) | 0.929 ± 0.028 |

Sin coste medible en exactitud; el beneficio está en robustez (§5.6).

### 5.3 Hiperparámetros del scattering (CV en train, cabeza v2)

![scattering configs](../reports/experiments/scattering_configs.png)

| (J, L) | nº coeficientes | Accuracy CV | log-loss |
|---|---|---|---|
| **(6, 6)** (original) | 5 193 | **1.000** | **0.0047** |
| (6, 8) | 9 081 | 1.000 | 0.0058 |
| (5, 6) | 14 076 | 0.998 | 0.0065 |
| (5, 8) | 24 516 | 0.997 | 0.0086 |
| (4, 8) | 60 048 | 0.993 | 0.0381 |

Se mantiene (J=6, L=6): el mejor log-loss y la representación más compacta.

### 5.4 Curva de aprendizaje (CV en train)

![learning curve](../reports/experiments/learning_curve.png)

| imágenes/clase | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| v2 logística | 0.939 | 0.981 | 0.995 | 0.999 | 1.000 |
| v1 1-NN coseno | 0.890 | 0.901 | 0.919 | 0.917 | 0.925 |

v2 con 8 imágenes por clase supera a v1 con 64. v1 se estanca: su límite es la regla de decisión, no los datos.

### 5.5 Test retenido (una única evaluación)

| | Accuracy | IC95 % Wilson | Macro-F1 | ECE | Brier | log-loss |
|---|---|---|---|---|---|---|
| v1 | 0.938 (75/80) | [0.862, 0.973] | 0.936 | 0.063 | 0.125 | 2.159 |
| **v2** | **1.000 (80/80)** | **[0.954, 1.000]** | **1.000** | **0.002** | **0.0001** | **0.002** |

Con n = 80, la exactitud de v2 es compatible con una exactitud real ≥ 95.4 % (95 % de confianza).

### 5.6 Robustez a perturbaciones (test retenido, n = 80)

![robustness](../reports/experiments/robustness.png)

| Perturbación | v1 | v2 | % marcado OOD (v2) |
|---|---|---|---|
| ninguna | 0.938 | **1.000** | 8.8 % |
| espejo horizontal | 0.850 | **1.000** | 26.3 % |
| rotación 90° | 0.738 | **0.975** | 31.3 % |
| rotación 30° | 0.788 | **1.000** | 12.5 % |
| brillo ×0.7 | 0.200 | **1.000** | 8.8 % |
| brillo +0.1 | 0.938 | **1.000** | 6.3 % |
| contraste ×0.5 | 0.200 | **1.000** | 8.8 % |
| ruido gaussiano σ=0.05 | **0.850** | 0.825 | 1.3 % |
| desenfoque gaussiano σ=1.5 | 0.200 | **0.425** | 6.3 % |
| JPEG calidad 20 | 0.938 | **1.000** | 15.0 % |
| zoom ×1.25 | 0.375 | **0.838** | 12.5 % |

Lectura honesta: v2 elimina la fragilidad fotométrica y mejora en rotación, espejo y zoom; **empeora
ligeramente con ruido** (−0.025, 2 imágenes) y el **desenfoque sigue siendo un modo de fallo** (0.425)
que el detector OOD **no** señala (6.3 %). Las imágenes rotadas/espejadas se clasifican bien, pero
el 26–31 % se marca como OOD: el detector es conservador ante orientaciones no vistas.
El aumento diédrico (opción `augment = "dihedral"`) se evaluó en una exploración previa con
cabeza logística: rotación 90° 0.975 → 1.000 y zoom 0.762 → 0.825, pero ruido 0.850 → 0.762 (features sin normalizar) y ~9 min
extra de cómputo, por lo que **no** se activó por defecto.

### 5.7 Detección de entradas fuera de distribución

![ood](../reports/experiments/ood_distances.png)

Imágenes del dominio = 80 de test `kyberge`; imágenes ajenas = 405 de `kth_tips` (texturas de
materiales, nunca usadas). Umbral = cuantil 95 % de puntuaciones **fuera de fold** del train.

| Puntuación | AUROC | Ajenas detectadas | Falsas alarmas en test |
|---|---|---|---|
| distancia coseno al vecino más cercano (v1) | 0.529 | 3.0 % | 5.0 % |
| **Mahalanobis en el espacio PCA (v2)** | **0.994** | **98.0 %** | 8.8 % |

La distancia coseno es invariante a la escala y no distingue estas texturas; la probabilidad máxima de
la logística tampoco sirve (AUROC 0.22 en una exploración previa con features sin normalizar: es *más*
confiada con las imágenes ajenas).
La tasa de falsas alarmas observada (8.8 %, 7/80) supera el 5 % nominal: el umbral es aproximado con
320 imágenes de calibración. Solo se validó contra **un** dataset ajeno.

### 5.8 Duplicados y fuga de datos

- 0 grupos de duplicados exactos (SHA-1) en las 400 imágenes.
- Correlación de píxeles máxima entre cada imagen de test y todo el train: media 0.085, máximo 0.144;
  ninguna > 0.90. No hay indicios de casi-duplicados que inflen las métricas.
- Las transformaciones ajustables (StandardScaler, PCA, cabeza) se ajustan solo con train (o dentro de
  cada fold); la caché de coeficientes scattering no introduce fuga porque la transformada no se ajusta.

### 5.9 Latencia y eficiencia (CPU, 4 núcleos, compartidos con otros procesos)

| Etapa | Coste |
|---|---|
| Scattering 2D por imagen | 163 ms |
| Proyección + cabeza + recuperación + OOD | 0.7 ms |
| Arranque en frío (banco de filtros) | 14.3 s, una vez por proceso |
| Original: predicción por imagen (bucle `iterrows`) | 219 ms |
| Tamaño del artefacto | `model.npz` ≈ 7 MB (componentes en float32) |

---

## 6. Mejoras implementadas

1. **Paquete `wst4ml`** con responsabilidades separadas (config, preprocesado, datos, features, modelo,
   evaluación, pipeline, experimentos, UI, CLI) — ver [`ARCHITECTURE.md`](ARCHITECTURE.md).
2. **Corrección de H1–H4, H7–H11** (tabla §3), cada una con prueba o medición.
3. **Modelo v2**: normalización por imagen + cabeza logística (probabilidades calibradas) + recuperación
   coseno (explicación por casos) + detector OOD Mahalanobis con umbral fuera de fold. La regla original
   sigue disponible y reproducible (`head = "knn"`).
4. **Artefactos seguros y trazables**: `.npz` sin pickle, SHA-256 verificado, configuración, hash del
   dataset, métricas y versiones en `metadata.json`; `split.csv` para re-evaluación exacta.
5. **CLI** `wst4ml train | evaluate | predict | experiment | datasets`, con salida JSON y códigos de error.
6. **Apps Streamlit reescritas**: inferencia (probabilidades, OOD, vecinos con miniaturas, mapa PCA,
   ejemplos de test, historial) y entrenamiento (todos los hiperparámetros, IC de Wilson, ECE, sin
   sobrescritura accidental de modelos).
7. **Suite de experimentos reproducible** con figuras y `results.json`.
8. **Ingeniería**: `pyproject.toml`, pins verificados, `ruff`, 28 pruebas `pytest`, workflow de CI,
   `Makefile`, `Dockerfile` (no-root, healthcheck), caché de features, logging estructurado.

---

## 7. Resultados de las pruebas

```text
$ ruff check src tests apps scripts
All checks passed!
$ pytest
28 passed in 55.41s   # (30 tras el rediseño del frontend: ver FRONTEND_AUDIT.md)
```

Cobertura funcional: preprocesado (contrato, escalado por dtype, color, errores), índice y split
(orden determinista, estratificación, disjunción, validación), configuración, scattering (formas y
fórmula de canales), equivalencias con sklearn/scipy (proyección, logística multiclase y binaria, 1-NN
original), desempate de votos, umbral OOD (tasa nominal en datos nuevos), entradas aumentadas,
persistencia y detección de manipulación, bug H1, calibración, entrenamiento end-to-end + determinismo,
predictor (bytes/ruta/array), CLI (éxito y error), modelo publicado (integridad + predicciones) y las
dos apps con `streamlit.testing` (incluido entrenar desde la app).

Bug encontrado por las pruebas y corregido: con **2 clases**, la cabeza logística producía un único
vector de pesos (sigmoide) y el softmax fallaba; se detectó al entrenar desde la app con 2 clases y
quedó cubierto por `test_logreg_binary_problem_matches_sklearn`.

**Docker**: la imagen se construyó y se ejecutó (healthcheck `ok`, usuario `app`, `wst4ml predict`
correcto y error controlado ante un archivo que no es imagen). En este entorno, el `pip` del
contenedor necesitaba la CA del proxy corporativo; la validación usó un Dockerfile derivado que solo
añade esa CA (`COPY` + `PIP_CERT`); el `Dockerfile` publicado no la incluye ni la necesita fuera de este entorno.

**CI**: `.github/workflows/ci.yml` ejecuta los mismos comandos que se corrieron localmente; aún no se ha
ejecutado en GitHub Actions.

---

## 8. Validaciones que no pudieron ejecutarse

| Qué | Por qué | Evidencia alternativa |
|---|---|---|
| Re-ejecutar el notebook 1D (audio) | la URL S3 del dataset devuelve **HTTP 403 Forbidden** y la API pública de Mendeley no respondió desde este entorno | revisión del código del notebook (H5) y de sus salidas guardadas |
| Notebooks 2D y digits completos | dependen de Colab (`/content/...`, `!pip`) y la lógica está reimplementada y probada en el paquete | equivalencia numérica §4 |
| GitHub Actions | requiere un push y su ejecución en GitHub | mismos comandos ejecutados localmente (lint + 28 pruebas) |
| Generalización fuera de este dataset | no hay otras imágenes etiquetadas de estas clases | IC de Wilson, robustez sintética, OOD contra KTH-TIPS |

---

## 9. Roadmap priorizado

| Prioridad | Acción | Motivo |
|---|---|---|
| P0 | Recolectar un **conjunto de test externo** (otra cámara, iluminación, escala) | con 80 imágenes de la misma fuente, 1.000 no garantiza rendimiento real |
| P0 | Notebook 1D: re-evaluar con **`GroupKFold` por paciente** cuando el dataset vuelva a estar disponible y fijar su versión/licencia | H5: la cifra de 95 % no es válida |
| P1 | Robustez a **desenfoque y ruido**: aumento con blur/ruido en el entrenamiento, o un scattering más grueso | únicos modos de fallo restantes (§5.6) |
| P1 | Calibrar el umbral OOD con más datos o con *conformal prediction*; evaluar contra más fuentes ajenas; considerar aumento diédrico para reducir falsas alarmas por orientación | 8.8 % de falsas alarmas frente al 5 % nominal; 26–31 % en imágenes rotadas |
| P1 | Servicio de inferencia (p. ej. API HTTP) reutilizando `Predictor`, con validación de tamaño de archivo y métricas de latencia | separar la UI del servicio |
| P2 | Backend PyTorch de kymatio (GPU) o cachear el banco de filtros en disco | arranque de 14 s e inferencia de 163 ms en CPU |
| P2 | Seguimiento de experimentos (p. ej. MLflow) y registro de modelos versionados | hoy: `results.json` + `metadata.json` |
| P2 | Monitorización en producción: tasa de OOD y deriva de la distribución de puntuaciones | detectar cambios de dominio |
| P3 | Limpiar las salidas del notebook 2D (26 MB) o moverlo a almacenamiento de artefactos | tamaño del repositorio |
| P3 | Documentar formalmente la procedencia y licencia de `imagedatabase.zip` | versión derivada de bases públicas (README §10) |
