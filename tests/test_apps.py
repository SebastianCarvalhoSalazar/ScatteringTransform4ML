"""Smoke / flow tests of the Streamlit front-end with ``streamlit.testing`` (headless).

``AppTest`` in Streamlit 1.42 does not execute pages registered with ``st.navigation``, so
each page script (``apps/views/*.py``) is tested directly with the shared state that the
app shell would provide (``model_dir``); the shell itself (sidebar + selector) is tested
through the real entry points. Navigation between pages is validated in a real browser
with ``scripts/capture_screenshots.py``.
"""

import shutil

import pytest
from conftest import REAL_MODEL, REPO

st_testing = pytest.importorskip("streamlit.testing.v1")
needs_model = pytest.mark.skipif(not (REAL_MODEL / "metadata.json").exists(), reason="trained model not present")


def _app(entry: str, timeout: int = 240, model_dir: str | None = "models/kyberge"):
    at = st_testing.AppTest.from_file(str(REPO / "apps" / entry), default_timeout=timeout)
    if model_dir:
        at.session_state["model_dir"] = model_dir
    return at


def _metric(at, label):
    return next(m for m in at.metric if m.label == label)


@pytest.mark.slow
@needs_model
def test_app_shell_sidebar_and_model_selector():
    for entry in ("app.py", "predict_app.py", "train_app.py"):
        at = _app(entry, model_dir=None)
        at.run()
        assert not at.exception, at.exception
        sel = at.sidebar.selectbox[0]
        assert sel.label == "Modelo activo" and sel.value == "models/kyberge"


@pytest.mark.slow
@needs_model
def test_predict_page_summarises_test_samples():
    at = _app("views/predict.py")
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Clasificar imágenes"
    assert _metric(at, "Imágenes analizadas").value == "5"
    assert _metric(at, "Aciertos (etiqueta conocida)").value == "5/5"
    assert at.success or at.warning  # global in/out-of-distribution status is always shown
    assert len(at.tabs) == 4 and len(at.dataframe) >= 1


@pytest.mark.slow
@needs_model
def test_model_page_shows_kpis_and_tabs():
    at = _app("views/model.py")
    at.run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Modelo y evaluación"
    assert _metric(at, "Exactitud (test)").value.endswith("%")
    assert [t.label for t in at.tabs] == ["Rendimiento en test", "Robustez y experimentos", "Ficha técnica"]


@pytest.mark.slow
def test_train_page_renders_controls():
    at = _app("views/train.py", 120)
    at.run()
    assert not at.exception, at.exception
    assert next(s for s in at.selectbox if s.label == "Carpeta del ZIP").value == "kyberge"
    assert any(b.label == "Entrenar modelo" for b in at.button)


@pytest.mark.slow
def test_train_page_trains_saves_and_keeps_results():
    name = "pytest-train-app"
    try:
        at = _app("views/train.py", 900)
        at.run()
        next(m for m in at.multiselect if m.label == "Clases").set_value(["Lentils", "Rice"]).run()
        next(t for t in at.text_input if t.label == "Nombre del modelo").set_value(name).run()
        next(b for b in at.button if b.label == "Entrenar modelo").click().run()
        assert not at.exception, at.exception
        assert (REPO / "models" / name / "metadata.json").exists()
        assert any(s.value == "Resultado del último entrenamiento" for s in at.subheader)
        assert _metric(at, "Exactitud (test)").value.endswith("%")
        # the model name now exists -> the action bar asks for another name instead of retraining
        assert any("ya existe" in w.value for w in at.warning)
    finally:
        shutil.rmtree(REPO / "models" / name, ignore_errors=True)
        shutil.rmtree(REPO / "reports" / name, ignore_errors=True)
