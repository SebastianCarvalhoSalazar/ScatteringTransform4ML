"""Scattering features -> StandardScaler -> PCA embedding -> {classifier head, retrieval, OOD score}.

Three outputs are produced for every image, each by the component that the
experiments in ``reports/experiments`` showed to be fit for that job:

* **label / probabilities** – a multinomial logistic-regression head on the PCA
  embedding (``head="logreg"``, default) or the original 1-NN cosine rule
  (``head="knn"``; numerically identical to the first version of the project);
* **most similar reference images** – cosine nearest neighbours in the PCA
  embedding (the case-based explanation shown by the original app);
* **out-of-distribution flag** – Mahalanobis distance in the PCA embedding,
  thresholded at a quantile of *out-of-fold* in-domain scores. (The cosine NN
  distance is scale-invariant and could not separate an unseen texture dataset:
  AUROC ~0.53, see ``docs/AUDIT.md``.)

Artifacts are NumPy arrays (``.npz`` read with ``allow_pickle=False``) plus a JSON
manifest with a SHA-256 checksum: no pickle, no code execution on load, and no
dependency on the scikit-learn version used for training.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .data import file_sha256

MODEL_FILE = "model.npz"
METADATA_FILE = "metadata.json"
FORMAT_VERSION = 2
HEADS = ("logreg", "knn")


def _l2_normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Neighbour:
    label: str
    reference: str
    distance: float
    index: int


@dataclass
class Prediction:
    label: str
    probability: float  # logreg: softmax probability of ``label``; knn: vote share
    probabilities: dict[str, float]
    distance: float  # cosine distance to the most similar reference (as in the original app)
    ood_score: float  # Mahalanobis distance in the PCA embedding
    is_out_of_distribution: bool
    neighbours: list[Neighbour] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "probability": round(self.probability, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "is_out_of_distribution": self.is_out_of_distribution,
            "ood_score": round(self.ood_score, 4),
            "nearest_distance": round(self.distance, 6),
            "neighbours": [
                {"label": n.label, "reference": n.reference, "distance": round(n.distance, 6)} for n in self.neighbours
            ],
        }


class WSTClassifier:
    """Input to ``fit``/``predict`` is the *scattering feature matrix*
    (see :class:`wst4ml.features.ScatteringExtractor`)."""

    def __init__(
        self,
        head: str = "logreg",
        n_components: int = 200,
        k: int = 1,
        C: float = 1.0,
        ood_quantile: float = 0.95,
        calibration_folds: int = 5,
    ):
        if head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        self.head = head
        self.n_components = n_components
        self.k = k
        self.C = C
        self.ood_quantile = ood_quantile
        self.calibration_folds = calibration_folds
        self.metadata: dict[str, Any] = {}

    # ------------------------------------------------------------------ fitting
    def _fit_projection(self, x: np.ndarray) -> None:
        n = int(min(self.n_components, x.shape[0], x.shape[1]))
        scaler = StandardScaler().fit(x)
        pca = PCA(n_components=n, svd_solver="full").fit(scaler.transform(x))  # exact + deterministic
        self.scaler_mean_ = scaler.mean_.astype(np.float64)
        self.scaler_scale_ = scaler.scale_.astype(np.float64)
        self.pca_mean_ = pca.mean_.astype(np.float64)
        # stored as float32 on disk: round now so in-memory and reloaded models are identical
        self.components_ = pca.components_.astype(np.float32).astype(np.float64)
        self.explained_variance_ = pca.explained_variance_.astype(np.float64)
        self.explained_variance_ratio_ = pca.explained_variance_ratio_.astype(np.float64)

    def _fit_head(self, emb: np.ndarray, labels: np.ndarray) -> None:
        self.classes_ = np.unique(labels)
        if self.head == "logreg":
            lr = LogisticRegression(C=self.C, max_iter=5000).fit(emb, labels)
            if list(lr.classes_) != list(self.classes_):
                raise RuntimeError("Unexpected class order from LogisticRegression")
            self.coef_, self.intercept_ = lr.coef_.astype(np.float64), lr.intercept_.astype(np.float64)

    def fit(
        self,
        x: np.ndarray,
        labels,
        references=None,
        thumbnails: np.ndarray | None = None,
        x_augmented: np.ndarray | None = None,
        seed: int = 0,
    ):
        """Fit on original images ``x`` (N, D). ``x_augmented`` (V, N, D) holds optional extra
        views of the same images (e.g. rotations); they enlarge the projection/head
        training set but are never used as retrieval references."""
        x = np.asarray(x, dtype=np.float64)
        labels = np.asarray(labels).astype(str)
        if len(x) != len(labels):
            raise ValueError("x and labels must have the same length")
        if len(np.unique(labels)) < 2:
            raise ValueError("At least two classes are required")
        x_all, y_all = self._with_augmented(x, labels, x_augmented, np.arange(len(x)))
        self._fit_projection(x_all)
        self._fit_head(self.project(x_all), y_all)
        self.embeddings_ = self.project(x)
        self.labels_ = labels
        self.references_ = np.asarray(references if references is not None else [""] * len(x)).astype(str)
        self.thumbnails_ = thumbnails if thumbnails is not None else np.zeros((len(x), 1, 1), np.uint8)
        self.ood_threshold_ = self._calibrate_ood(x, labels, x_augmented, seed)
        return self

    @staticmethod
    def _with_augmented(x, labels, x_aug, idx):
        if x_aug is None or len(x_aug) == 0:
            return x[idx], labels[idx]
        xa = np.asarray(x_aug, dtype=np.float64)[:, idx].reshape(-1, x.shape[1])
        return np.concatenate([x[idx], xa]), np.concatenate([labels[idx]] * (1 + len(x_aug)))

    def _calibrate_ood(self, x, labels, x_aug, seed) -> float:
        """Quantile of *out-of-fold* OOD scores: every in-domain image is scored by a
        projection that never saw it (nor its augmented views), as in production."""
        min_count = int(np.unique(labels, return_counts=True)[1].min())
        folds = min(self.calibration_folds, min_count)
        if folds < 2:
            self.calibration_scores_ = np.empty(0)
            return float("inf")
        scores = np.empty(len(x))
        for tr, va in StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(x, labels):
            fold = WSTClassifier(head="knn", n_components=self.n_components)
            fold._fit_projection(self._with_augmented(x, labels, x_aug, tr)[0])
            scores[va] = fold.ood_scores(fold.project(x[va]))
        self.calibration_scores_ = scores
        return float(np.quantile(scores, self.ood_quantile))

    # --------------------------------------------------------------- inference
    def _check(self):
        if not hasattr(self, "embeddings_"):
            raise RuntimeError("Model is not fitted; call fit() or WSTClassifier.load().")

    def project(self, x: np.ndarray) -> np.ndarray:
        """Scattering features -> PCA embedding (StandardScaler + PCA, as NumPy maths)."""
        if not hasattr(self, "components_"):
            raise RuntimeError("Model is not fitted; call fit() or WSTClassifier.load().")
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if x.shape[1] != self.scaler_mean_.shape[0]:
            raise ValueError(f"Expected {self.scaler_mean_.shape[0]} scattering features, got {x.shape[1]}")
        return ((x - self.scaler_mean_) / self.scaler_scale_ - self.pca_mean_) @ self.components_.T

    def ood_scores(self, emb: np.ndarray) -> np.ndarray:
        return np.sqrt(((emb**2) / self.explained_variance_).sum(axis=1))

    def cosine_distances(self, emb: np.ndarray) -> np.ndarray:
        return 1.0 - _l2_normalise(emb) @ _l2_normalise(self.embeddings_).T

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self._check()
        emb = self.project(x)
        if self.head == "logreg":
            logits = emb @ self.coef_.T + self.intercept_
            if logits.shape[1] == 1:  # binary problem: sklearn stores one (sigmoid) weight vector
                logits = np.hstack([np.zeros_like(logits), logits])
            return _softmax(logits)
        idx = np.argsort(self.cosine_distances(emb), axis=1, kind="stable")[:, : self.k]
        votes = self.labels_[idx]
        return np.stack([(votes == c).mean(axis=1) for c in self.classes_], axis=1)

    def predict_detailed(self, x: np.ndarray, n_neighbours: int = 3) -> list[Prediction]:
        self._check()
        emb = self.project(x)
        d = self.cosine_distances(emb)
        order = np.argsort(d, axis=1, kind="stable")
        proba = self.predict_proba(x)
        ood = self.ood_scores(emb)
        out = []
        for i in range(len(emb)):
            if self.head == "logreg":
                label = self.classes_[proba[i].argmax()]
            else:  # majority of k neighbours, ties -> closest neighbour (k=1 == original rule)
                votes = self.labels_[order[i, : self.k]]
                best = proba[i].max()
                label = next(v for v in votes if proba[i][np.searchsorted(self.classes_, v)] == best)
            nn = order[i, : max(1, n_neighbours)]
            out.append(
                Prediction(
                    label=str(label),
                    probability=float(proba[i][np.searchsorted(self.classes_, label)]),
                    probabilities={str(c): float(p) for c, p in zip(self.classes_, proba[i], strict=True)},
                    distance=float(d[i, order[i, 0]]),
                    ood_score=float(ood[i]),
                    is_out_of_distribution=bool(ood[i] > self.ood_threshold_),
                    neighbours=[
                        Neighbour(str(self.labels_[j]), str(self.references_[j]), float(d[i, j]), int(j)) for j in nn
                    ],
                )
            )
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.array([p.label for p in self.predict_detailed(x, n_neighbours=1)])

    # ------------------------------------------------------------ persistence
    def save(self, directory: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        self._check()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {
            "scaler_mean": self.scaler_mean_,
            "scaler_scale": self.scaler_scale_,
            "pca_mean": self.pca_mean_,
            "components": self.components_.astype(np.float32),
            "explained_variance": self.explained_variance_,
            "explained_variance_ratio": self.explained_variance_ratio_,
            "embeddings": self.embeddings_,
            "labels": self.labels_,
            "classes": self.classes_,
            "references": self.references_,
            "thumbnails": self.thumbnails_,
            "calibration_scores": self.calibration_scores_,
        }
        if self.head == "logreg":
            arrays |= {"coef": self.coef_, "intercept": self.intercept_}
        np.savez_compressed(directory / MODEL_FILE, **arrays)
        import sklearn

        meta = {
            "format_version": FORMAT_VERSION,
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_sha256": file_sha256(directory / MODEL_FILE),
            "head": self.head,
            "classes": self.classes_.tolist(),
            "n_references": int(len(self.labels_)),
            "n_components": int(self.components_.shape[0]),
            "n_scattering_features": int(self.scaler_mean_.shape[0]),
            "explained_variance": float(self.explained_variance_ratio_.sum()),
            "k": self.k,
            "C": self.C,
            "ood_score": "mahalanobis_pca",
            "ood_quantile": self.ood_quantile,
            "ood_threshold": self.ood_threshold_,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit-learn": sklearn.__version__,
            },
            **(extra_metadata or {}),
        }
        (directory / METADATA_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        self.metadata = meta
        return directory

    @classmethod
    def load(cls, directory: str | Path, verify: bool = True) -> WSTClassifier:
        directory = Path(directory)
        meta = json.loads((directory / METADATA_FILE).read_text())
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported model format {meta.get('format_version')!r} (expected {FORMAT_VERSION})")
        if verify and file_sha256(directory / MODEL_FILE) != meta["model_sha256"]:
            raise ValueError(f"Checksum mismatch for {directory / MODEL_FILE}: artifact corrupted or modified")
        a = np.load(directory / MODEL_FILE, allow_pickle=False)
        m = cls(
            head=meta["head"], n_components=meta["n_components"], k=meta["k"], C=meta["C"], ood_quantile=meta["ood_quantile"]
        )
        m.scaler_mean_, m.scaler_scale_, m.pca_mean_ = a["scaler_mean"], a["scaler_scale"], a["pca_mean"]
        m.components_ = a["components"].astype(np.float64)
        m.explained_variance_, m.explained_variance_ratio_ = a["explained_variance"], a["explained_variance_ratio"]
        m.embeddings_, m.labels_, m.classes_ = a["embeddings"], a["labels"], a["classes"]
        m.references_, m.thumbnails_, m.calibration_scores_ = a["references"], a["thumbnails"], a["calibration_scores"]
        if m.head == "logreg":
            m.coef_, m.intercept_ = a["coef"], a["intercept"]
        m.ood_threshold_ = float(meta["ood_threshold"])
        m.metadata = meta
        return m
