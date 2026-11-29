import json

import numpy as np
import pytest
from scipy.spatial.distance import cosine
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from wst4ml.model import METADATA_FILE, MODEL_FILE, WSTClassifier


@pytest.fixture(scope="module")
def blobs():
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 3, size=(3, 40)) + 10.0  # positive, like scattering coefficients
    x = np.concatenate([c + rng.normal(0, 1.0, size=(30, 40)) for c in centres])
    y = np.repeat(["a", "b", "c"], 30)
    perm = rng.permutation(len(y))
    return x[perm], y[perm]


def test_projection_matches_sklearn(blobs):
    x, y = blobs
    m = WSTClassifier(n_components=10).fit(x, y)
    sc = StandardScaler().fit(x)
    ref = PCA(10, svd_solver="full").fit(sc.transform(x)).transform(sc.transform(x))
    np.testing.assert_allclose(np.abs(m.project(x)), np.abs(ref), atol=1e-4)  # PCA signs are arbitrary


def test_knn_head_reproduces_original_loop(blobs):
    """The original app: 1-NN by scipy cosine distance over PCA features, first minimum wins."""
    x, y = blobs
    xtr, ytr, xte = x[:70], y[:70], x[70:]
    m = WSTClassifier(head="knn", n_components=10, k=1).fit(xtr, ytr, references=[f"r{i}" for i in range(70)])
    emb_tr, emb_te = m.project(xtr), m.project(xte)
    for q, pred in zip(emb_te, m.predict_detailed(xte, n_neighbours=1), strict=True):
        dists = [cosine(q, r) for r in emb_tr]
        j = int(np.argmin(dists))
        assert pred.label == ytr[j]
        assert pred.neighbours[0].reference == f"r{j}"
        assert pred.distance == pytest.approx(dists[j], abs=1e-9)


def test_logreg_head_matches_sklearn(blobs):
    x, y = blobs
    m = WSTClassifier(head="logreg", n_components=10, C=0.5).fit(x, y)
    lr = LogisticRegression(C=0.5, max_iter=5000).fit(m.project(x), y)
    np.testing.assert_allclose(m.predict_proba(x), lr.predict_proba(m.project(x)), atol=1e-6)
    assert (m.predict(x) == lr.predict(m.project(x))).all()


def test_logreg_binary_problem_matches_sklearn(blobs):
    x, y = blobs
    keep = y != "c"
    m = WSTClassifier(n_components=8).fit(x[keep], y[keep])
    lr = LogisticRegression(C=1.0, max_iter=5000).fit(m.project(x[keep]), y[keep])
    np.testing.assert_allclose(m.predict_proba(x[keep]), lr.predict_proba(m.project(x[keep])), atol=1e-6)
    assert set(m.predict_detailed(x[keep][:3])[0].probabilities) == {"a", "b"}


def test_knn_vote_and_tie_break():
    x = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]]) + 1
    y = np.array(["a", "a", "b", "b"])
    m = WSTClassifier(head="knn", n_components=2, k=2, calibration_folds=0).fit(x, y)
    p = m.predict_detailed(x[:1], n_neighbours=4)[0]
    assert p.label == "a" and p.probability == 1.0
    m.k = 4  # 2 vs 2 tie -> closest neighbour decides
    assert m.predict(x[:1])[0] == m.predict_detailed(x[:1])[0].neighbours[0].label


def test_ood_threshold_is_out_of_fold_and_flags_far_inputs():
    rng = np.random.default_rng(1)
    centres = rng.normal(0, 3, size=(3, 40)) + 10.0

    def sample(n):
        x = np.concatenate([c + rng.normal(0, 1.0, size=(n, 40)) for c in centres])
        return x, np.repeat(["a", "b", "c"], n)

    x, y = sample(60)
    m = WSTClassifier(n_components=10, ood_quantile=0.9).fit(x, y)
    assert len(m.calibration_scores_) == len(x)
    assert m.ood_threshold_ == pytest.approx(np.quantile(m.calibration_scores_, 0.9))
    fresh, _ = sample(400)  # new in-domain data: flagged rate should be close to 1 - quantile
    rate = np.mean([p.is_out_of_distribution for p in m.predict_detailed(fresh)])
    assert 0.03 < rate < 0.2
    far = x[:3] * 5.0
    assert all(p.is_out_of_distribution for p in m.predict_detailed(far))


def test_augmented_views_are_training_only(blobs):
    x, y = blobs
    views = np.stack([x + 0.01, x - 0.01])
    m = WSTClassifier(n_components=10).fit(x, y, x_augmented=views)
    assert len(m.embeddings_) == len(x)  # references are the originals only


def test_save_load_roundtrip_and_integrity(blobs, tmp_path):
    x, y = blobs
    m = WSTClassifier(n_components=10).fit(x, y, references=[str(i) for i in range(len(y))])
    m.save(tmp_path, extra_metadata={"note": "test"})
    loaded = WSTClassifier.load(tmp_path)
    np.testing.assert_allclose(loaded.predict_proba(x), m.predict_proba(x), atol=1e-12)
    assert [p.to_dict() for p in loaded.predict_detailed(x[:5])] == [p.to_dict() for p in m.predict_detailed(x[:5])]
    assert json.loads((tmp_path / METADATA_FILE).read_text())["note"] == "test"
    np.load(tmp_path / MODEL_FILE, allow_pickle=False)  # no object arrays inside

    with open(tmp_path / MODEL_FILE, "ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        WSTClassifier.load(tmp_path)


def test_input_validation(blobs):
    x, y = blobs
    with pytest.raises(ValueError):
        WSTClassifier(head="svm")
    with pytest.raises(ValueError, match="two classes"):
        WSTClassifier().fit(x, ["a"] * len(x))
    with pytest.raises(RuntimeError, match="not fitted"):
        WSTClassifier().predict(x)
    m = WSTClassifier(n_components=5).fit(x, y)
    with pytest.raises(ValueError, match="scattering features"):
        m.predict(x[:, :10])
