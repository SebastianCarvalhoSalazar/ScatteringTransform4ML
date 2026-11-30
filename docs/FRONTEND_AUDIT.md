# Auditoría y rediseño del frontend (Streamlit)

*Fecha: 2026-11-29 · alcance: `apps/` (v1: `predict_app.py` + `train_app.py` de la iteración anterior)*

Validación: cada vista se ejecutó y se capturó en un navegador real (Chromium + Playwright) a
**1440×900** (escritorio) y **390×844** (móvil), recorriendo los flujos principales: ejemplos de test,
subida de imágenes propias (una del dominio y una ajena), cambio de pestañas, entrenamiento de un
modelo y su activación. El script `scripts/capture_screenshots.py` repite ese recorrido y regenera
las capturas de `docs/assets/`.

---

## 1. Diagnóstico del estado anterior

| # | Área | Problema observado | Impacto |
|---|---|---|---|
| F1 | Navegación | Dos apps independientes (dos procesos y dos puertos), sin enlace entre ellas; el modelo se elegía por separado en cada una | Flujo entrenar → usar roto; el estado del modelo no se veía en ningún sitio |
| F2 | Jerarquía | Título de 2–4 líneas con emoji y un párrafo técnico denso antes de cualquier resultado; sin resumen del lote | Había que leer tarjeta por tarjeta para saber si algo requería atención |
| F3 | Sobrecarga | Por imagen: 5 probabilidades (casi todas 0.000), 3 vecinos grandes y un aviso largo; el mapa PCA siempre visible | En móvil la página de predicción superaba los **9000 px** de alto |
| F4 | Controles | En entrenamiento, *todos* los controles estaban en la barra lateral; en móvil la página quedaba vacía con un único botón | Baja descubribilidad; configuración difícil de leer |
| F5 | Controles | Interruptor «usar ejemplos» mezclado con las subidas (ambas fuentes a la vez, con un valor por defecto que cambiaba) | Comportamiento confuso |
| F6 | Estado | Los resultados del entrenamiento desaparecían ante cualquier interacción; cada cambio de un control recalculaba el scattering de todas las imágenes | Pérdida de información y esperas innecesarias |
| F7 | Decisión | Sin KPIs ni alerta global; sin descarga de resultados; tabla de 80 predicciones sin filtrar y con nombres de columna internos | Difícil decidir qué revisar |
| F8 | Consistencia | Color primario rojo por defecto frente a gráficas azules; botón *Deploy* visible; etiquetas en inglés en gráficas de la app; IC de Wilson truncado | Aspecto poco profesional |
| F9 | Responsive | Sin ajustes para pantallas estrechas (KPIs y tarjetas apiladas a ancho completo) | Mucho desplazamiento en móvil |

Capturas del estado anterior: `docs/assets/before/`.

## 2. Arquitectura de información nueva

Una sola app multipágina (`streamlit run apps/app.py`) con navegación lateral agrupada y un **modelo
activo compartido**:

```mermaid
flowchart LR
    SB[Barra lateral<br/>navegación + modelo activo + estado] --> P1
    SB --> P2
    SB --> P3
    subgraph Uso
        P1[Clasificar imágenes<br/>/]
        P2[Modelo y evaluación<br/>/modelo]
    end
    subgraph Desarrollo
        P3[Entrenar modelo<br/>/entrenar]
    end
    P3 -- "Usar este modelo" --> P1
```

| Página | Pregunta que responde | Estructura (de lo general a lo particular) |
|---|---|---|
| **Clasificar imágenes** | ¿Qué son estas imágenes y puedo fiarme? | origen de imágenes → 4 KPIs → alerta global → pestañas *Resumen* (tabla de decisión ordenada por «requiere revisión», descarga CSV) · *Detalle por imagen* (predicción, estado, top-3, referencias) · *Espacio de características* · *Historial* |
| **Modelo y evaluación** | ¿Qué tan bueno y fiable es el modelo activo? | integridad verificada → 5 KPIs (exactitud con IC, macro-F1, ECE, umbral OOD, referencias) → pestañas *Rendimiento en test* (matriz, métricas por clase, fiabilidad, casos a revisar) · *Robustez y experimentos* (tabla v1 frente a v2 + selector de figura) · *Ficha técnica* (pipeline, clases, entorno, descargas TOML/JSON) |
| **Entrenar modelo** | ¿Cómo creo un modelo nuevo y cómo sale? | 4 bloques numerados (Datos · Representación · Clasificador · Salida) → barra de acción con validación y tiempo estimado (¿coeficientes en caché?) → resultados persistentes con KPIs, «Usar este modelo», errores/alertas, predicciones y configuración reproducible |

## 3. Cambios implementados (por hallazgo)

| # | Cambio | Archivo |
|---|---|---|
| F1 | `st.navigation` con grupos *Uso* / *Desarrollo*; selector de modelo único en la barra lateral (`session_state["model_dir"]`); botón **Usar este modelo** que activa el modelo recién entrenado y abre la página de clasificación; `predict_app.py` y `train_app.py` se conservan como entradas compatibles | `src/wst4ml/ui.py`, `apps/*.py` |
| F2 | Encabezado compacto (título + subtítulo de una línea) y la explicación en un *popover* «Guía»; resumen ejecutivo con KPIs y una alerta global verde o ámbar | `apps/views/predict.py` |
| F3 | Detalle de **una** imagen cada vez (selector que pone primero las que requieren revisión), top-3 de probabilidades, referencias en miniatura y mapa PCA en su propia pestaña con una nota de lectura | `apps/views/predict.py` |
| F4 | Configuración de entrenamiento en el área principal, en una cuadrícula 2×2 de bloques numerados con ayudas contextuales; los parámetros de cada clasificador solo aparecen si aplican | `apps/views/train.py` |
| F5 | Control segmentado excluyente *Ejemplos de test* / *Mis imágenes* | `apps/views/predict.py` |
| F6 | Resultados del entrenamiento en `session_state`; inferencia cacheada por contenido de archivo (`st.cache_data`); predictor y banco de filtros cacheados por modelo (`st.cache_resource`), invalidados al reentrenar | `apps/views/*.py`, `src/wst4ml/ui.py` |
| F7 | KPIs orientados a decisión (*Requieren revisión*, *Confianza media (fiables)*, *Aciertos* cuando hay etiqueta); tabla con miniatura, barra de probabilidad y estado; descargas CSV; tabla de «casos a revisar» con columnas en español y tipo de caso (error frente a falsa alarma) | vistas + `ui.review_table` |
| F8 | Tema propio (`.streamlit/config.toml`: primario `#257de0`, mismo azul que las gráficas; barra de herramientas en modo *viewer*, sin *Deploy*); chips de estado coherentes (verde *Fiable*, ámbar *Revisar*); iconos Material consistentes; etiquetas de las gráficas de la app en español; métricas con formato corto | `.streamlit/config.toml`, `src/wst4ml/ui.py` |
| F9 | Barra lateral `auto` (cerrada en móvil); *media query* que pasa los KPIs a una cuadrícula 2×2 por debajo de 640 px | `src/wst4ml/ui.py` (CSS) |

Funcionalidad conservada: subida múltiple, ejemplos de test, probabilidades, alerta OOD, referencias
similares, mapa PCA, historial de sesión, entrenamiento con todos los hiperparámetros (incluido el
aumento diédrico), matriz de confusión y métricas por clase. Añadido: página de estado del modelo,
descargas, estimación de tiempo, validaciones en línea y activación del modelo entrenado.

## 4. Resultado medido

| Indicador | Antes | Después |
|---|---|---|
| Alto de la página de predicción en móvil (5 ejemplos) | > 9000 px | ≈ 1140 px (resumen; el detalle va bajo demanda) |
| Clics para saber si algo del lote requiere revisión | recorrer todas las tarjetas | 0 (KPI + alerta global) |
| Entrenar → clasificar con el modelo nuevo | cambiar de app/puerto y elegir el modelo a mano | 1 clic («Usar este modelo», verificado en el navegador) |
| Controles de entrenamiento visibles en móvil | 0 (barra lateral oculta) | todos, en el área principal |
| Recalcular scattering al mover un control | sí, todas las imágenes | no (caché por contenido) |

## 5. Pruebas automáticas de la interfaz

`tests/test_apps.py` (5 pruebas, `pytest -m slow`): la barra lateral y el selector de modelo de las
tres entradas; la página de clasificación (KPIs, aciertos 5/5, alerta, 4 pestañas); la página del
modelo (KPIs y pestañas); los controles de entrenamiento; y un entrenamiento completo desde la UI
(guarda el modelo, mantiene los resultados y la barra de acción avisa de que el nombre ya existe).

Limitación conocida: `streamlit.testing.AppTest` 1.42 no ejecuta páginas registradas con
`st.navigation` y falla al serializar un `segmented_control` tras interactuar con él. Por eso las
páginas se prueban directamente (`apps/views/*.py`) y la navegación entre páginas se valida en el
navegador real con `scripts/capture_screenshots.py`.

Problemas encontrados y corregidos durante la validación visual:
- un comentario CSS que contenía la etiqueta de cierre de estilo anulaba todo el CSS inyectado;
- la página por defecto solo se sirve en `/` (Streamlit ignora su `url_path`), así que `/clasificar` daba «Page not found»;
- el orden por emoji dejaba al final las imágenes que requieren revisión;
- un *delta* de `st.metric` mostraba una flecha engañosa en «Clase más frecuente».

## 6. Pendiente

- Textos internos de Streamlit (*Drag and drop files here*, *Browse files*) en inglés: Streamlit 1.42 no permite traducirlos.
- Las figuras de `reports/experiments` conservan etiquetas en inglés (se generan para la auditoría técnica).
- Modo oscuro: el tema se fija en claro para que coincida con las figuras PNG de fondo blanco; un modo oscuro requeriría figuras con dos variantes.
- Las tablas anchas se desplazan horizontalmente en móvil (comportamiento nativo de `st.dataframe`).
- Enlace directo (`/modelo`, `/entrenar`) en la **primera** sesión tras arrancar el servidor: Streamlit 1.42 muestra un aviso transitorio «Page not found» porque las páginas se registran al ejecutarse el script; la página correcta se carga igualmente y las sesiones siguientes no lo muestran (verificado).
