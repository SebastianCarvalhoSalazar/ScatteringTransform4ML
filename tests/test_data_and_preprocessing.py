import numpy as np
import pytest
from conftest import png_bytes

from wst4ml.config import Config, load_config
from wst4ml.data import build_index, list_datasets, load_images, split_index
from wst4ml.preprocessing import ImageDecodeError, decode_grayscale, load_image, preprocess


def test_preprocess_contract():
    img = (np.arange(50 * 70) % 256).astype(np.uint8).reshape(50, 70)
    out = preprocess(img, 32)
    assert out.shape == (32, 32) and out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_preprocess_scales_by_dtype_not_by_content():
    dark = np.ones((8, 8), np.uint8)  # max value 1 must still be divided by 255
    assert preprocess(dark, 8).max() == pytest.approx(1 / 255)


def test_preprocess_converts_colour():
    bgr = np.zeros((10, 10, 3), np.uint8)
    bgr[..., 2] = 255
    assert preprocess(bgr, 10).shape == (10, 10)


def test_decode_rejects_garbage():
    with pytest.raises(ImageDecodeError):
        decode_grayscale(b"definitely not an image")
    with pytest.raises(ImageDecodeError):
        decode_grayscale(b"")


def test_load_image_from_bytes_and_path(tmp_path):
    img = (np.random.default_rng(0).random((40, 40)) * 255).astype(np.uint8)
    data = png_bytes(img)
    p = tmp_path / "x.png"
    p.write_bytes(data)
    np.testing.assert_array_equal(load_image(data, 20), load_image(p, 20))


def test_index_is_sorted_filtered_and_validated(synthetic_zip):
    df = build_index(synthetic_zip, "toy")
    assert len(df) == 36 and set(df["label"]) == {"blobs", "hstripes", "vstripes"}
    assert df["member"].tolist() == sorted(df["member"].tolist())  # deterministic order
    assert not df["member"].str.endswith(".txt").any()
    assert len(build_index(synthetic_zip, "toy", ["blobs"])) == 12
    with pytest.raises(ValueError, match="not found"):
        build_index(synthetic_zip, "toy", ["blobs", "missing"])
    with pytest.raises(ValueError, match="No images"):
        build_index(synthetic_zip, "nope")
    assert list_datasets(synthetic_zip) == {"other": ["blobs"], "toy": ["blobs", "hstripes", "vstripes"]}


def test_split_is_stratified_reproducible_and_disjoint(synthetic_zip):
    df = build_index(synthetic_zip, "toy")
    a, b = split_index(df, 0.25, seed=1), split_index(df, 0.25, seed=1)
    assert a.equals(b)
    assert not split_index(df, 0.25, seed=2)["split"].equals(a["split"])
    test = a[a["split"] == "test"]
    assert test["label"].value_counts().tolist() == [3, 3, 3]
    assert set(test["member"]).isdisjoint(a.loc[a["split"] == "train", "member"])


def test_load_images_shape(synthetic_zip):
    df = build_index(synthetic_zip, "toy")
    x = load_images(synthetic_zip, df["member"][:4], 16)
    assert x.shape == (4, 16, 16) and x.dtype == np.float32


def test_config_roundtrip_and_validation(tmp_path):
    cfg = load_config("configs/kyberge.toml")
    assert cfg.scattering.J == 6 and cfg.data.classes[0] == "Lentils"
    assert Config.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError, match="Unknown keys"):
        Config.from_dict({"data": {"zip": "x"}})
    with pytest.raises(ValueError, match="image_size"):
        Config.from_dict({"data": {"image_size": 16}, "scattering": {"J": 6}}).validate()
    assert cfg.with_overrides(data={"seed": 7}).data.seed == 7
