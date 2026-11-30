"""End-to-end orchestration: index -> split -> features -> fit -> evaluate -> save."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .config import Config
from .data import build_index, file_sha256, load_images, split_index
from .evaluation import (
    calibration_metrics,
    classification_metrics,
    plot_confusion_matrix,
    text_report,
    wilson_interval,
)
from .features import ScatteringExtractor, cache_key, cached_features, extract_features
from .model import WSTClassifier
from .preprocessing import dihedral, load_image, normalize, preprocess, thumbnail

log = logging.getLogger(__name__)

SPLIT_FILE = "split.csv"


@dataclass
class TrainResult:
    model: WSTClassifier
    split: pd.DataFrame
    predictions: pd.DataFrame
    metrics: dict[str, Any]


def dataset_features(cfg: Config, index: pd.DataFrame, data_sha: str, progress=None) -> tuple[np.ndarray, np.ndarray]:
    """Images and (cached) scattering features for every row of ``index``."""
    images = load_images(cfg.data.zip_path, index["member"], cfg.data.image_size)
    key = cache_key(data_sha, index["member"].tolist(), cfg.scattering, cfg.data.image_size, tag=_norm_tag(cfg))
    feats = cached_features(
        cfg.cache_dir,
        key,
        lambda: extract_features(
            normalize(images, cfg.data.normalize), cfg.scattering, cfg.data.image_size, n_jobs=cfg.n_jobs, progress=progress
        ),
    )
    return images, feats


def _norm_tag(cfg: Config) -> str:
    return "" if cfg.data.normalize == "none" else f"norm={cfg.data.normalize}"


def augmented_features(cfg: Config, index: pd.DataFrame, data_sha: str, images: np.ndarray) -> np.ndarray | None:
    """Scattering features of the 7 non-identity dihedral views of every image, shape (7, N, D)."""
    if cfg.data.augment == "none":
        return None
    views = []
    for k in range(1, 8):
        key = cache_key(
            data_sha, index["member"].tolist(), cfg.scattering, cfg.data.image_size, tag=f"dihedral{k}{_norm_tag(cfg)}"
        )
        views.append(
            cached_features(
                cfg.cache_dir,
                key,
                lambda k=k: extract_features(
                    normalize(np.stack([dihedral(im, k) for im in images]), cfg.data.normalize),
                    cfg.scattering,
                    cfg.data.image_size,
                    n_jobs=cfg.n_jobs,
                ),
            )
        )
    return np.stack(views)


def build_model(cfg: Config) -> WSTClassifier:
    m = cfg.model
    return WSTClassifier(
        head=m.head,
        n_components=m.n_components,
        k=m.k,
        C=m.C,
        ood_quantile=m.ood_quantile,
        calibration_folds=m.calibration_folds,
    )


def train(cfg: Config, save: bool = True, progress=None) -> TrainResult:
    cfg.validate()
    t0 = time.perf_counter()
    data_sha = file_sha256(cfg.data.zip_path)
    index = split_index(
        build_index(cfg.data.zip_path, cfg.data.dataset, cfg.data.classes), cfg.data.test_size, cfg.data.seed
    )
    log.info("Indexed %d images, %d classes", len(index), index["label"].nunique())
    images, feats = dataset_features(cfg, index, data_sha, progress)
    aug = augmented_features(cfg, index, data_sha, images)
    t_feat = time.perf_counter() - t0

    tr = (index["split"] == "train").to_numpy()
    te = ~tr
    model = build_model(cfg)
    model.fit(
        feats[tr],
        index.loc[tr, "label"],
        references=index.loc[tr, "member"],
        thumbnails=np.stack([thumbnail(im) for im in images[tr]]),
        x_augmented=None if aug is None else aug[:, tr],
        seed=cfg.data.seed,
    )
    t_fit = time.perf_counter() - t0 - t_feat

    preds = model.predict_detailed(feats[te])
    y_true = index.loc[te, "label"].tolist()
    y_pred = [p.label for p in preds]
    metrics = classification_metrics(y_true, y_pred, labels=model.classes_.tolist())
    correct = int(sum(a == b for a, b in zip(y_true, y_pred, strict=True)))
    lo, hi = wilson_interval(correct, len(y_true))
    metrics["accuracy_ci95_wilson"] = [lo, hi]
    metrics["calibration"] = calibration_metrics(y_true, model.predict_proba(feats[te]), model.classes_)
    metrics["test_flagged_ood_rate"] = float(np.mean([p.is_out_of_distribution for p in preds]))
    metrics["timing_seconds"] = {"features": round(t_feat, 2), "fit_and_calibration": round(t_fit, 2)}
    log.info("Test accuracy %.4f (95%% CI %.3f-%.3f)\n%s", metrics["accuracy"], lo, hi, text_report(y_true, y_pred))

    predictions = pd.DataFrame(
        {
            "member": index.loc[te, "member"].to_numpy(),
            "label": y_true,
            "predicted": y_pred,
            "probability": [p.probability for p in preds],
            "nearest_distance": [p.distance for p in preds],
            "ood_score": [p.ood_score for p in preds],
            "is_out_of_distribution": [p.is_out_of_distribution for p in preds],
            "nearest_reference": [p.neighbours[0].reference for p in preds],
        }
    )
    result = TrainResult(model, index, predictions, metrics)
    if save:
        save_training_outputs(cfg, result, data_sha)
    return result


def save_training_outputs(cfg: Config, result: TrainResult, data_sha: str) -> None:
    out = Path(cfg.output_dir)
    result.model.save(
        out,
        extra_metadata={
            "wst4ml_version": __version__,
            "config": cfg.to_dict(),
            "data": {"zip_path": cfg.data.zip_path, "zip_sha256": data_sha, "dataset": cfg.data.dataset},
            "split_file": SPLIT_FILE,
            "test_metrics": {k: result.metrics[k] for k in ("n", "accuracy", "balanced_accuracy", "macro_f1")}
            | {"accuracy_ci95_wilson": result.metrics["accuracy_ci95_wilson"]},
        },
    )
    result.split.to_csv(out / SPLIT_FILE, index=False)
    rep = Path(cfg.reports_dir)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "test_metrics.json").write_text(json.dumps(result.metrics, indent=2) + "\n")
    result.predictions.to_csv(rep / "test_predictions.csv", index=False)
    plot_confusion_matrix(
        result.metrics["confusion_matrix"],
        result.metrics["labels"],
        title=f"Test confusion matrix (n={result.metrics['n']}, acc={result.metrics['accuracy']:.3f})",
        path=rep / "confusion_matrix.png",
    )
    log.info("Saved model to %s and reports to %s", out, rep)


class Predictor:
    """Ready-to-serve wrapper: raw image (path/bytes/array) -> :class:`Prediction`."""

    def __init__(self, model_dir: str | Path):
        self.model = WSTClassifier.load(model_dir)
        cfg = Config.from_dict(self.model.metadata["config"])
        self.config = cfg
        self.image_size = cfg.data.image_size
        self.extractor = ScatteringExtractor(cfg.scattering, cfg.data.image_size)

    def preprocess(self, source) -> np.ndarray:
        if isinstance(source, np.ndarray):
            return preprocess(source, self.image_size)
        return load_image(source, self.image_size)

    def features(self, images: np.ndarray) -> np.ndarray:
        """Preprocessed images (N, H, W) in [0, 1] -> scattering features, with the model's normalisation."""
        return self.extractor.transform(normalize(images, self.config.data.normalize))

    def predict(self, sources, n_neighbours: int = 3):
        images = np.stack([self.preprocess(s) for s in sources])
        feats = self.features(images)
        return self.model.predict_detailed(feats, n_neighbours=n_neighbours), images, feats


def evaluate_model(model_dir: str | Path, zip_path: str | None = None) -> dict[str, Any]:
    """Re-evaluate a saved model on its stored test split (recomputes features from the zip)."""
    model_dir = Path(model_dir)
    predictor = Predictor(model_dir)
    cfg = predictor.config
    zip_path = zip_path or cfg.data.zip_path
    split = pd.read_csv(model_dir / SPLIT_FILE)
    test = split[split["split"] == "test"]
    images = load_images(zip_path, test["member"], cfg.data.image_size)
    preds = predictor.model.predict_detailed(predictor.features(images))
    return classification_metrics(test["label"].tolist(), [p.label for p in preds], predictor.model.classes_.tolist())


def features_cached(cfg: Config, data_sha: str | None = None) -> bool:
    """True if the scattering features needed by ``train(cfg)`` are already in ``cfg.cache_dir``."""
    from pathlib import Path as _P

    data_sha = data_sha or file_sha256(cfg.data.zip_path)
    index = build_index(cfg.data.zip_path, cfg.data.dataset, cfg.data.classes)
    keys = [cache_key(data_sha, index["member"].tolist(), cfg.scattering, cfg.data.image_size, tag=_norm_tag(cfg))]
    if cfg.data.augment != "none":
        keys += [
            cache_key(data_sha, index["member"].tolist(), cfg.scattering, cfg.data.image_size,
                      tag=f"dihedral{k}{_norm_tag(cfg)}")
            for k in range(1, 8)
        ]
    return all((_P(cfg.cache_dir) / f"scattering_{k}.npy").exists() for k in keys)
