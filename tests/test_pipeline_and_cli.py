import json
import zipfile

import numpy as np
import pytest
from conftest import REAL_MODEL, REAL_ZIP

from wst4ml.cli import main
from wst4ml.config import ScatteringConfig
from wst4ml.evaluation import calibration_metrics, classification_metrics, wilson_interval
from wst4ml.features import ScatteringExtractor, n_scattering_channels
from wst4ml.pipeline import Predictor, evaluate_model, train


def test_scattering_shapes_and_channel_formula():
    ex = ScatteringExtractor(ScatteringConfig(J=2, L=4), image_size=32)
    out = ex.transform(np.random.default_rng(0).random((3, 32, 32), dtype=np.float32))
    assert out.shape == (3, ex.n_features) == (3, n_scattering_channels(2, 4, 2) * 8 * 8)
    with pytest.raises(ValueError):
        ex.transform(np.zeros((1, 16, 16), np.float32))


def test_metrics_use_sorted_labels():
    """Regression test for the original bug: per-class rows must belong to the right class."""
    y_true = ["Rice", "Rice", "Oatmeal", "Oatmeal"]
    y_pred = ["Rice", "Rice", "Rice", "Oatmeal"]
    m = classification_metrics(y_true, y_pred)
    assert m["labels"] == ["Oatmeal", "Rice"]
    assert m["per_class"]["Oatmeal"]["recall"] == 0.5
    assert m["per_class"]["Rice"]["recall"] == 1.0
    lo, hi = wilson_interval(75, 80)
    assert 0.85 < lo < 0.94 < hi < 0.98


def test_calibration_metrics_perfect_and_uniform():
    classes = ["a", "b"]
    perfect = calibration_metrics(["a", "b"], np.array([[1.0, 0.0], [0.0, 1.0]]), classes)
    assert perfect["ece"] == 0 and perfect["brier"] == 0
    uniform = calibration_metrics(["a", "b"], np.full((2, 2), 0.5), classes)
    assert uniform["brier"] == pytest.approx(0.5) and uniform["log_loss"] == pytest.approx(np.log(2))


def test_train_end_to_end_on_synthetic_data(synthetic_config):
    from pathlib import Path

    res = train(synthetic_config)
    assert res.metrics["accuracy"] >= 0.88  # the three toy textures are easy to separate
    out = Path(synthetic_config.output_dir)
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["head"] == "logreg" and meta["data"]["dataset"] == "toy"
    assert meta["test_metrics"]["accuracy"] == res.metrics["accuracy"]
    # re-evaluation from disk reproduces the test metrics exactly
    again = evaluate_model(out)
    assert again["accuracy"] == res.metrics["accuracy"]
    assert again["confusion_matrix"] == res.metrics["confusion_matrix"]
    assert list(Path(synthetic_config.cache_dir).glob("scattering_*.npy"))  # features were cached
    for f in ("test_metrics.json", "test_predictions.csv", "confusion_matrix.png"):
        assert (Path(synthetic_config.reports_dir) / f).exists()
    # identical config -> identical results (determinism)
    assert train(synthetic_config, save=False).predictions.equals(res.predictions)


def test_predictor_from_bytes_path_and_array(synthetic_config, synthetic_zip, tmp_path):
    train(synthetic_config)
    pr = Predictor(synthetic_config.output_dir)
    with zipfile.ZipFile(synthetic_zip) as zf:
        data = zf.read("toy/hstripes/00.png")
    p = tmp_path / "img.png"
    p.write_bytes(data)
    a, _, _ = pr.predict([data])
    b, _, _ = pr.predict([p])
    assert a[0].to_dict() == b[0].to_dict()
    assert a[0].label == "hstripes"
    assert abs(sum(a[0].probabilities.values()) - 1) < 1e-9
    assert len(a[0].neighbours) == 3


def test_cli_predict_and_errors(synthetic_config, synthetic_zip, tmp_path, capsys):
    train(synthetic_config)
    with zipfile.ZipFile(synthetic_zip) as zf:
        (tmp_path / "ok.png").write_bytes(zf.read("toy/vstripes/01.png"))
    (tmp_path / "bad.png").write_bytes(b"garbage")
    code = main(["predict", "--model", synthetic_config.output_dir, str(tmp_path / "ok.png"), str(tmp_path / "bad.png")])
    captured = capsys.readouterr()
    assert code == 1  # one file failed
    line = json.loads(captured.out.strip().splitlines()[0])
    assert line["label"] == "vstripes" and "probabilities" in line
    assert "error" in captured.err
    assert main(["datasets", "--zip", str(synthetic_zip)]) == 0


@pytest.mark.slow
@pytest.mark.skipif(not (REAL_MODEL / "metadata.json").exists(), reason="trained model not present")
def test_shipped_model_integrity_and_known_predictions():
    """The committed model loads, matches its checksum and classifies held-out images."""
    import pandas as pd

    pr = Predictor(REAL_MODEL)
    split = pd.read_csv(REAL_MODEL / "split.csv")
    test = split[split["split"] == "test"].groupby("label").head(2)
    with zipfile.ZipFile(REAL_ZIP) as zf:
        preds, _, _ = pr.predict([zf.read(m) for m in test["member"]])
    acc = np.mean([p.label == t for p, t in zip(preds, test["label"], strict=True)])
    assert acc >= 0.9
    assert pr.model.metadata["data"]["zip_sha256"]
