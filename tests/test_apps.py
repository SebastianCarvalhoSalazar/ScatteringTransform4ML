"""Smoke tests of the Streamlit apps with ``streamlit.testing`` (headless, no browser)."""

import pytest
from conftest import REAL_MODEL, REPO

st_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_MODEL / "metadata.json").exists(), reason="trained model not present")
def test_predict_app_runs_on_test_samples():
    at = st_testing.AppTest.from_file(str(REPO / "apps" / "predict_app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    headings = [m.value for m in at.markdown]
    assert any(h.startswith("### ") for h in headings)  # at least one predicted label rendered
    assert len(at.success) + len(at.warning) >= 5  # one in/out-of-distribution badge per sample


@pytest.mark.slow
def test_train_app_renders_controls():
    at = st_testing.AppTest.from_file(str(REPO / "apps" / "train_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox[0].value == "kyberge"  # datasets listed from the zip, default dataset preselected
    assert at.button[0].label.endswith("Entrenar")


@pytest.mark.slow
def test_train_app_trains_and_saves_a_model():
    import shutil

    name = "pytest-train-app"
    try:
        at = st_testing.AppTest.from_file(str(REPO / "apps" / "train_app.py"), default_timeout=900)
        at.run()
        at.multiselect[0].set_value(["Lentils", "Rice"]).run()
        [t for t in at.text_input if t.label.startswith("Nombre")][0].set_value(name).run()
        at.button[0].click().run()
        assert not at.exception, at.exception
        assert any("Modelo guardado" in s.value for s in at.success)
        assert (REPO / "models" / name / "metadata.json").exists()
    finally:
        shutil.rmtree(REPO / "models" / name, ignore_errors=True)
        shutil.rmtree(REPO / "reports" / name, ignore_errors=True)
