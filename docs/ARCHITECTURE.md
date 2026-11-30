# Arquitectura

## 1. Arquitectura inicial (commit `dbf7ca7`)

```text
ScatteringTransform4ML/
├── Scattering1D/WaveletScatteringTransform1D.ipynb   # MFCC vs Scattering1D (audio respiratorio, Colab)
├── Examples/digits.ipynb                             # Scattering2D en sklearn digits
└── Scattering2D/
    ├── imagedatabase.zip          # 815 imágenes: kyberge/ (5×80) + kth_tips/ (5×81)
    ├── utils.py                   # Utils: leer, extraer ZIP, split aleatorio sin semilla, re-encode JPG
    ├── model.py                   # FeatureExtractor (Scattering2D+Scaler+PCA) + ImageClassifier (1-NN coseno)
    ├── main.py                    # script de entrenamiento+evaluación por consola
    ├── train_app.py               # Streamlit: entrena y evalúa (sobrescribe model/)
    ├── predict_app.py             # Streamlit: inferencia con model/*.pkl
    ├── model/{scaler,pca}.pkl, train_features.csv   # artefactos (rutas Windows "processed_data\...")
    ├── requirements.txt           # pip freeze
    └── Labs/WaveletScatteringTransform2D.ipynb        # notebook de investigación (26 MB)
```

```mermaid
flowchart LR
    Z[imagedatabase.zip] -->|extractall| E[extracted_images/]
    E -->|cv2 gris + resize 200 + cv2.imwrite JPG| P[processed_data/train,test]
    P -->|random.shuffle sin semilla| S[DataFrame rutas]
    S --> F[FeatureExtractor.fit<br/>Scattering2D J=6 L=6<br/>StandardScaler + PCA 200<br/>SVD aleatorizado sin semilla]
    F -->|joblib.dump ./model/*.pkl| M[(model/)]
    F -->|to_csv rutas+features| C[(train_features.csv)]
    U[imagen subida] --> T[tempfile] --> PR[ImageClassifier.predict<br/>bucle iterrows + scipy cosine]
    M --> PR
    C --> PR
    PR --> APP[predict_app: etiqueta, distancia,<br/>imagen similar = ruta Windows rota]
```

Problemas estructurales: rutas relativas al directorio de trabajo, efectos secundarios en disco (`extracted_images/`, `processed_data/`, `model/`), la app de entrenamiento sobrescribía el modelo de la app de inferencia, artefactos pickle dependientes de la versión de scikit-learn, ninguna prueba y ninguna configuración versionada.

## 2. Arquitectura propuesta e implementada

```text
ScatteringTransform4ML/
├── src/wst4ml/            # paquete instalable (pip install -e .)
│   ├── config.py          # dataclasses tipadas + TOML (tomllib), validación
│   ├── preprocessing.py   # contrato de entrada único: decode → gris → resize → [0,1] → normalización
│   ├── data.py            # índice del ZIP (sin extraer), split estratificado con semilla, SHA-256
│   ├── features.py        # ScatteringExtractor (kymatio NumPy), paralelismo joblib, caché .npy
│   ├── model.py           # WSTClassifier: proyección, cabeza logreg|knn, recuperación, OOD; .npz + JSON
│   ├── evaluation.py      # métricas (etiquetas ordenadas), IC Wilson, calibración, OOD, figuras
│   ├── pipeline.py        # train / Predictor / evaluate_model (orquestación end-to-end)
│   ├── experiments.py     # suite de experimentos reproducible → reports/experiments
│   ├── ui.py              # utilidades de las apps (raíz del proyecto, paleta)
│   └── cli.py             # wst4ml {train,evaluate,predict,experiment,datasets}
├── apps/                  # Streamlit multipágina: app.py + views/{predict,model,train}.py
├── .streamlit/            # config.toml: tema y opciones del servidor
├── configs/               # kyberge.toml (v2), kyberge_v1_original.toml, kth_tips.toml
├── data/raw/              # imagedatabase.zip (versionado);  data/processed/ = caché (ignorado)
├── models/kyberge/        # model.npz + metadata.json + split.csv (artefacto versionado)
├── reports/               # kyberge/ (métricas de test) · experiments/ (results.json + figuras)
├── notebooks/             # 01 audio 1D · 02 texturas 2D · 03 digits (históricos, sin modificar)
├── tests/                 # pytest: unitarias (sintéticas) + integración (slow)
├── scripts/               # capture_screenshots.py (assets del README)
├── docs/                  # ARCHITECTURE.md, AUDIT.md, FRONTEND_AUDIT.md, assets/
├── Dockerfile, Makefile, .github/workflows/ci.yml
└── pyproject.toml, requirements.txt, requirements-dev.txt
```

### Diagrama de componentes

```mermaid
flowchart TB
    subgraph Interfaces
        CLI[cli.py<br/>wst4ml ...]
        PA[apps/app.py · views/predict<br/>views/model]
        TA[apps/views/train.py]
    end
    subgraph Orquestación
        PL[pipeline.py<br/>train · Predictor · evaluate_model]
        EX[experiments.py]
    end
    subgraph Núcleo
        CF[config.py]
        DA[data.py]
        PP[preprocessing.py]
        FE[features.py]
        MO[model.py]
        EV[evaluation.py]
    end
    CLI --> PL & EX
    TA --> PL
    PA --> PL
    EX --> PL
    PL --> CF & DA & FE & MO & EV
    DA --> PP
    FE -->|kymatio Scattering2D| K[(kymatio)]
    MO -->|fit: sklearn StandardScaler, PCA, LogisticRegression| SK[(scikit-learn)]
```

### Flujo de datos (entrenamiento e inferencia)

```mermaid
flowchart LR
    subgraph Entrenamiento ["wst4ml train / página Entrenar"]
        Z[(data/raw/imagedatabase.zip)] --> I[build_index<br/>member, label]
        I --> SP[split_index<br/>estratificado, seed=42]
        SP --> LI[load_images<br/>decode en memoria → gris → 200×200 → 0..1]
        LI --> NO[normalize per_image<br/>media 0, var 1]
        NO --> SC[Scattering2D J=6 L=6<br/>5193 coeficientes]
        SC <-->|clave = sha256 datos + miembros + config| CA[(data/processed/*.npy)]
        SC --> PJ[StandardScaler + PCA 200<br/>SVD exacto]
        PJ --> HD[LogisticRegression C=1]
        PJ --> RF[embeddings de referencia<br/>+ miniaturas 96×96]
        PJ --> OD[umbral OOD = cuantil 95 %<br/>de Mahalanobis fuera de fold]
        HD & RF & OD --> ART[(models/kyberge<br/>model.npz + metadata.json + split.csv)]
        SP -->|split test| EVA[evaluación única en test] --> REP[(reports/kyberge)]
    end
    subgraph Inferencia ["wst4ml predict / página Clasificar / Docker"]
        UP[bytes / ruta / array] --> PRE[preprocess + normalize] --> SC2[Scattering2D] --> PJ2[proyección NumPy]
        ART -->|np.load allow_pickle=False<br/>+ verificación SHA-256| PJ2
        PJ2 --> L[etiqueta + probabilidades]
        PJ2 --> NN[k referencias más similares<br/>coseno]
        PJ2 --> OOD[score Mahalanobis → alerta OOD]
    end
```

### Decisiones de diseño

| Decisión | Motivo | Evidencia |
|---|---|---|
| Leer del ZIP en memoria, sin extraer | elimina efectos secundarios y el re-encode JPEG con pérdida | `data.py`; pruebas `test_index_*` |
| Split estratificado con semilla, guardado en `split.csv` | reproducibilidad y re-evaluación exacta | `test_split_is_stratified_reproducible_and_disjoint`, `test_train_end_to_end...` |
| `PCA(svd_solver="full")` | el original elegía SVD aleatorizado sin semilla (no determinista) | AUDIT §3 (H3) |
| Cabeza logística por defecto, `knn` disponible | +7 pp de exactitud en CV y probabilidades calibradas | AUDIT §5 |
| Recuperación coseno conservada | mantiene la explicación por casos de la app original | app de predicción |
| OOD por Mahalanobis, umbral fuera de fold | la distancia coseno no separa un dataset no visto | AUDIT §5 (OOD) |
| Normalización por imagen | invariancia a brillo/contraste sin coste en exactitud | AUDIT §5 (robustez) |
| Artefactos `.npz` + JSON + SHA-256 | sin pickle (no ejecuta código al cargar), portables entre versiones de sklearn, verificables | `test_save_load_roundtrip_and_integrity` |
| Caché de coeficientes scattering | la transformada no tiene parámetros entrenables: cachear no puede filtrar información | `features.py` |
| Configuración TOML con validación | experimentos declarativos y versionables | `configs/`, `test_config_roundtrip_and_validation` |

### Correspondencia código antiguo → nuevo

| Original (`dbf7ca7`) | Nuevo |
|---|---|
| `Scattering2D/utils.py::Utils.read_images`, `read_images_bytesio` | `preprocessing.py::decode_grayscale`, `preprocess`, `load_image` |
| `Utils.extract_and_process_images` | `data.py::build_index`, `split_index`, `load_images` |
| `model.py::FeatureExtractor` | `features.py::ScatteringExtractor` + `model.py::WSTClassifier._fit_projection/project` |
| `model.py::ImageClassifier` (1-NN coseno) | `WSTClassifier(head="knn", k=1)`; `configs/kyberge_v1_original.toml` |
| `main.py` | `wst4ml train` / `wst4ml evaluate` |
| `train_app.py`, `predict_app.py` | `apps/app.py` (multipágina) con `apps/views/{train,predict,model}.py`; `apps/{train,predict}_app.py` como entradas compatibles |
| `model/*.pkl`, `train_features.csv` | `models/kyberge/model.npz`, `metadata.json`, `split.csv` |
| `requirements.txt` (pip freeze) | `pyproject.toml` (rangos) + `requirements.txt` (pins verificados) |
| `Scattering1D/…ipynb`, `Labs/…ipynb`, `Examples/digits.ipynb` | `notebooks/01_…`, `02_…`, `03_…` (movidos con `git mv`, sin cambios) |
